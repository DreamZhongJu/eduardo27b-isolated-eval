"""T-036 unit tests (CPU, random small matrices).  Card item 6:
  - a matrix of known rank r is reconstructed exactly by the rank-r LoRA;
  - the merged weight equals base + B A;
  - the adapter is saved in PEFT format and reads back (our loader, and PEFT when installed).
Plus checks for the spectrum maths, bf16 rounding diagnostics, naming, KL fidelity, the
T-035 guard, the stage 2/3 decision rules and an end-to-end stage 1 run on tiny shards.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import common_t036 as C  # noqa: E402


def tmpdir():
    # safetensors keeps mmaps open; on NFS that leaves .nfs* files behind at cleanup
    return tempfile.TemporaryDirectory(ignore_cleanup_errors=True)


def low_rank(m: int, n: int, r: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, r, generator=g) @ torch.randn(r, n, generator=g)


class TestLoRAFactors(unittest.TestCase):
    def test_known_rank_exact_reconstruction(self):
        for (m, n, r) in ((48, 32, 4), (20, 64, 8), (33, 17, 1)):
            d = low_rank(m, n, r, seed=m)
            b, a = C.lora_factors(d, r)
            self.assertEqual(tuple(b.shape), (m, r))
            self.assertEqual(tuple(a.shape), (r, n))
            err = (b @ a - d).norm() / d.norm()
            self.assertLess(float(err), 1e-5)
            ev, fro2 = C.squared_singular_values(d)
            prof = C.energy_profile(ev, (r, r + 1))
            self.assertAlmostEqual(prof[f"energy_r{r}"], 1.0, places=6)
            self.assertLessEqual(prof["rank99"], r)
            # rank r-1 cannot reconstruct a rank-r matrix
            if r > 1:
                b2, a2 = C.lora_factors(d, r - 1)
                self.assertGreater(float((b2 @ a2 - d).norm() / d.norm()), 1e-3)

    def test_padding_to_uniform_rank(self):
        d = low_rank(8, 40, 3)
        b, a = C.lora_factors(d, 16)
        self.assertEqual(tuple(b.shape), (8, 16))
        self.assertEqual(tuple(a.shape), (16, 40))
        self.assertLess(float((b @ a - d).norm() / d.norm()), 1e-5)

    def test_balanced_split(self):
        d = torch.randn(30, 20, generator=torch.Generator().manual_seed(3))
        u, s, vh = torch.linalg.svd(d, full_matrices=False)
        b, a = C.lora_factors_from_svd(u, s, vh, 5)
        self.assertTrue(torch.allclose(b.norm(dim=0), a.norm(dim=1), atol=1e-4))
        self.assertTrue(torch.allclose(b.norm(dim=0) ** 2, s[:5], atol=1e-4))

    def test_merge_equals_base_plus_ba(self):
        g = torch.Generator().manual_seed(7)
        w = torch.randn(24, 16, generator=g)
        b, a = torch.randn(24, 4, generator=g) * 1e-2, torch.randn(4, 16, generator=g) * 1e-2
        self.assertTrue(torch.allclose(C.merge_weight(w, b, a), w + b @ a, atol=1e-6))
        wb = w.to(torch.bfloat16)
        self.assertTrue(torch.equal(C.merge_weight(wb, b, a), (wb.float() + b @ a).to(torch.bfloat16)))
        self.assertTrue(torch.allclose(C.merge_weight(w, b, a, scaling=2.0), w + 2 * b @ a, atol=1e-6))


class TestSpectrum(unittest.TestCase):
    def test_gram_matches_svdvals(self):
        g = torch.Generator().manual_seed(11)
        for shape in ((50, 20), (20, 50)):
            d = torch.randn(*shape, generator=g)
            ev, fro2 = C.squared_singular_values(d, chunk_rows=7)
            ref = torch.linalg.svdvals(d.double()) ** 2
            self.assertTrue(torch.allclose(ev[: ref.numel()], ref, rtol=1e-8, atol=1e-8))
            self.assertAlmostEqual(fro2, float((d.double() ** 2).sum()), places=6)

    def test_energy_profile_edges(self):
        self.assertIsNone(C.energy_profile(torch.zeros(4), (2,))["energy_r2"])
        prof = C.energy_profile(torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64), (1, 2, 8))
        self.assertAlmostEqual(prof["energy_r1"], 0.4)
        self.assertAlmostEqual(prof["energy_r2"], 0.7)
        self.assertEqual(prof["energy_r8"], 1.0)
        self.assertEqual(prof["rank90"], 3)

    def test_bf16_ulp(self):
        w = torch.tensor([1.0, -1.0, 0.75, 2.0, 1e-3])
        ulp = C.bf16_ulp(w)
        self.assertEqual(float(ulp[0]), 2.0 ** -7)
        self.assertEqual(float(ulp[1]), 2.0 ** -7)
        self.assertEqual(float(ulp[2]), 2.0 ** -8)
        self.assertEqual(float(ulp[3]), 2.0 ** -6)
        x = torch.tensor([1e-3]).to(torch.bfloat16)
        self.assertGreater(float((x.float() + ulp[4]).to(torch.bfloat16).float()), float(x.float()))

    def test_rounding_diagnostics(self):
        wb = torch.ones(10, 10).to(torch.bfloat16)
        ulp = 2.0 ** -7
        d = torch.zeros(10, 10)
        d[0, :5] = ulp          # exactly one step
        d[1, :5] = 3 * ulp      # three steps
        diag, le = C.rounding_diagnostics(wb, d)
        self.assertAlmostEqual(diag["frac_lt_1ulp"], 0.90)
        self.assertAlmostEqual(diag["frac_le_1ulp"], 0.95)
        self.assertAlmostEqual(diag["frac_changed_gt_1ulp"], 0.05)
        self.assertAlmostEqual(diag["energy_share_le_1ulp"], 5 / (5 + 45))
        self.assertEqual(int(le.sum()), 95)


class TestNaming(unittest.TestCase):
    def test_canonical_and_types(self):
        cases = {
            "model.language_model.layers.3.self_attn.q_proj.weight": ("lm.layers.3.self_attn.q_proj.weight", "attn.q_proj"),
            "model.layers.0.linear_attn.in_proj_qkv.weight": ("lm.layers.0.linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_qkv"),
            "model.language_model.layers.1.linear_attn.in_proj_b.weight": (None, "linear_attn.in_proj_b"),
            "model.language_model.layers.9.mlp.down_proj.weight": (None, "mlp.down_proj"),
            "model.language_model.embed_tokens.weight": ("lm.embed_tokens.weight", "embed_tokens"),
            "lm_head.weight": ("lm_head.weight", "lm_head"),
            "model.visual.blocks.0.attn.qkv.weight": ("visual.blocks.0.attn.qkv.weight", "visual.matrix"),
            "mtp.layers.0.mlp.down_proj.weight": ("mtp.layers.0.mlp.down_proj.weight", "mtp.matrix"),
        }
        for key, (canon, mtype) in cases.items():
            c = C.canonical_name(key)
            if canon:
                self.assertEqual(c, canon)
            self.assertEqual(C.module_type(c, 2), mtype)
        self.assertEqual(C.module_type("lm.layers.0.input_layernorm.weight", 1), "non_matrix.norm")
        self.assertEqual(C.module_type("lm.layers.0.linear_attn.norm.weight", 1), "non_matrix.norm")
        self.assertEqual(C.module_type("lm.layers.0.linear_attn.conv1d.weight", 3), "non_matrix.other")
        self.assertEqual(C.module_type("lm.layers.0.linear_attn.A_log", 1), "non_matrix.other")
        self.assertEqual(C.module_type("visual.blocks.0.attn.qkv.bias", 1), "non_matrix.bias")
        self.assertTrue(C.is_lora_target("linear_attn.out_proj"))
        self.assertFalse(C.is_lora_target("embed_tokens"))
        self.assertFalse(C.is_lora_target("mtp.matrix"))


class TestPeftFormat(unittest.TestCase):
    def _factors(self):
        g = torch.Generator().manual_seed(5)
        return {
            "model.language_model.layers.0.mlp.down_proj": (torch.randn(12, 4, generator=g), torch.randn(4, 20, generator=g)),
            "model.language_model.layers.0.linear_attn.in_proj_qkv": (torch.randn(16, 4, generator=g), torch.randn(4, 12, generator=g)),
        }

    def test_save_and_reload(self):
        f = self._factors()
        with tmpdir() as td:
            C.save_peft_adapter(Path(td), f, 4, base_model_path="/x/base", dtype=torch.float32)
            cfg = json.loads((Path(td) / "adapter_config.json").read_text())
            self.assertEqual(cfg["peft_type"], "LORA")
            self.assertEqual(cfg["r"], 4)
            self.assertEqual(cfg["lora_alpha"], 4)
            self.assertEqual(sorted(cfg["target_modules"]), ["down_proj", "in_proj_qkv"])
            from safetensors import safe_open

            with safe_open(str(Path(td) / "adapter_model.safetensors"), framework="pt") as h:
                keys = sorted(h.keys())
            self.assertIn("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight", keys)
            self.assertIn("base_model.model.model.language_model.layers.0.mlp.down_proj.lora_B.weight", keys)
            cfg2, f2 = C.load_peft_adapter(Path(td))
            self.assertEqual(C.peft_scaling(cfg2), 1.0)
            for k, (b, a) in f.items():
                self.assertTrue(torch.equal(f2[k][0], b))
                self.assertTrue(torch.equal(f2[k][1], a))

    def test_rank_mismatch_rejected(self):
        with tmpdir() as td, self.assertRaises(ValueError):
            C.save_peft_adapter(Path(td), self._factors(), 8, base_model_path="/x")

    def test_peft_library_reads_adapter(self):
        try:
            import peft
        except ImportError:
            self.skipTest("peft not installed")
        torch.manual_seed(0)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.down_proj = torch.nn.Linear(20, 12, bias=False)

        class Layers(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Module()])
                self.layers[0].mlp = Block()

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = Layers()

            def forward(self, x):
                return self.model.language_model.layers[0].mlp.down_proj(x)

        base = Tiny()
        w0 = base.model.language_model.layers[0].mlp.down_proj.weight.detach().clone()
        b, a = torch.randn(12, 4) * 0.1, torch.randn(4, 20) * 0.1
        with tmpdir() as td:
            C.save_peft_adapter(Path(td), {"model.language_model.layers.0.mlp.down_proj": (b, a)}, 4,
                                base_model_path="tiny", dtype=torch.float32)
            cfg = peft.PeftConfig.from_pretrained(td)
            self.assertEqual((cfg.peft_type, cfg.r, cfg.lora_alpha), (peft.PeftType.LORA, 4, 4))
            cfg.task_type = None  # CAUSAL_LM wrapper needs a full HF model; plain PeftModel reads the same files
            pm = peft.PeftModel.from_pretrained(base, td, config=cfg)
            x = torch.randn(3, 20)
            got = pm(x)
            want = x @ (w0 + b @ a).t()
            self.assertTrue(torch.allclose(got, want, atol=1e-5))
            merged = pm.merge_and_unload()
            self.assertTrue(torch.allclose(merged.model.language_model.layers[0].mlp.down_proj.weight, w0 + b @ a, atol=1e-6))

    def test_materialize_merged_model(self):
        from safetensors.torch import load_file, save_file

        g = torch.Generator().manual_seed(9)
        with tmpdir() as td:
            base = Path(td) / "base"
            base.mkdir()
            w = {"model.language_model.layers.0.mlp.down_proj.weight": torch.randn(12, 20, generator=g).to(torch.bfloat16),
                 "model.language_model.layers.0.input_layernorm.weight": torch.ones(20, dtype=torch.bfloat16)}
            save_file(w, str(base / "model.safetensors"))
            (base / "config.json").write_text("{}")
            b, a = torch.randn(12, 4, generator=g) * 1e-2, torch.randn(4, 20, generator=g) * 1e-2
            out = Path(td) / "merged"
            st = C.materialize_merged_model(base, {"model.language_model.layers.0.mlp.down_proj": (b, a)}, out)
            self.assertEqual(st["merged_tensors"], 1)
            m = load_file(str(out / "model.safetensors"))
            k = "model.language_model.layers.0.mlp.down_proj.weight"
            self.assertTrue(torch.equal(m[k], (w[k].float() + b @ a).to(torch.bfloat16)))
            self.assertTrue(torch.equal(m["model.language_model.layers.0.input_layernorm.weight"], w["model.language_model.layers.0.input_layernorm.weight"]))
            self.assertTrue((out / "config.json").is_file())
            sums = C.write_sha256_manifest(out, Path(td) / "m.txt")
            self.assertEqual(C.parse_sha256_manifest(Path(td) / "m.txt"), sums)
            with self.assertRaises(RuntimeError):
                C.materialize_merged_model(base, {"model.nope": (b, a)}, Path(td) / "merged2")


class TestFidelity(unittest.TestCase):
    def test_kl_and_fidelity(self):
        g = torch.Generator().manual_seed(1)
        la = torch.randn(10, 50, generator=g)
        kl, n, ag = C.kl_top1_chunk(la, la.clone())
        self.assertAlmostEqual(kl, 0.0, places=5)
        self.assertEqual((n, ag), (10, 10))
        lb = la + torch.randn(10, 50, generator=g)
        kl2, _, _ = C.kl_top1_chunk(la, lb)
        p = torch.softmax(la, -1)
        ref = float((p * (torch.log_softmax(la, -1) - torch.log_softmax(lb, -1))).sum())
        self.assertAlmostEqual(kl2, ref, places=4)
        self.assertAlmostEqual(C.fidelity(0.2, 1.0), 0.8)
        self.assertIsNone(C.fidelity(0.1, 0.0))

    def test_teacher_turn_tokens(self):
        class FakeTok:
            """chat template: '<s>role:content<e>' per message; generation prompt '<s>assistant:'."""

            vocab = {}

            def _id(self, piece):
                return self.vocab.setdefault(piece, len(self.vocab))

            def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
                s = "".join(f"<s> {m['role']}: {m['content']} <|im_end|> " for m in msgs)
                return s + ("<s> assistant: " if add_generation_prompt else "")

            def __call__(self, text, add_special_tokens):
                return {"input_ids": [self._id(w) for w in text.split()]}

            def convert_tokens_to_ids(self, t):
                return self._id(t)

            def decode(self, ids):
                inv = {v: k for k, v in self.vocab.items()}
                return " ".join(inv[i] for i in ids)

        tok = FakeTok()
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi there"},
                {"role": "assistant", "content": "hello you"}, {"role": "user", "content": "more"},
                {"role": "assistant", "content": "ok"}]
        turns, fb = C.teacher_turn_tokens(tok, msgs)
        self.assertEqual(fb, 0)
        self.assertEqual(len(turns), 2)
        self.assertEqual(tok.decode(turns[0][1]), "hello you <|im_end|>")
        self.assertEqual(tok.decode(turns[1][1]), "ok <|im_end|>")
        self.assertTrue(tok.decode(turns[1][0]).endswith("more <|im_end|> <s> assistant:"))


class TestGuardAndRules(unittest.TestCase):
    def test_slowdown_reason(self):
        t = {1: 100.0, 2: 105.0, 3: 120.0}
        self.assertIsNone(C.slowdown_reason(t, [2]))
        self.assertIn("step 3", C.slowdown_reason(t, [2, 3]))
        self.assertIsNone(C.slowdown_reason(t, [1]))

    def test_guard_reads_step_statistics(self):
        with tmpdir() as td:
            sd = Path(td) / "runs" / "t035_stage4_formal_x" / "work" / "step-statistics"
            sd.mkdir(parents=True)
            (sd / "1.json").write_text(json.dumps({"metrics": {"timing_s/step": 1000.0}}))
            guard = C.T035Guard(Path(td), poll_s=0)
            self.assertEqual(guard.steps_dir, sd)
            self.assertIsNone(guard.check(force=True))
            (sd / "2.json").write_text(json.dumps({"metrics": {"timing_s/step": 1050.0}}))
            self.assertIsNone(guard.check(force=True))
            (sd / "3.json").write_text(json.dumps({"metrics": {"timing_s/step": 1200.0}}))
            self.assertIn("step 3", guard.check(force=True))
            self.assertIsNone(C.T035Guard(Path(td) / "none").check(force=True))

    def test_stage2_select(self):
        self.assertEqual(C.stage2_select({32: 0.5, 128: 0.81, 512: 0.95}), [128, 512])
        self.assertEqual(C.stage2_select({32: 0.85, 128: 0.9, 512: 0.95}), [32, 128])
        self.assertEqual(C.stage2_select({32: 0.1, 128: None, 512: 0.79}), [])

    def test_stage3_decision_and_retention(self):
        self.assertEqual(C.stage3_decision(0.85, (0.1, 0.5), 0.02, 0.0), "TEACHER_LORA")
        self.assertEqual(C.stage3_decision(0.85, (0.1, 0.5), 0.08, 0.02), "FALLBACK_E1_LORA_RL")
        self.assertEqual(C.stage3_decision(0.5, (0.1, 0.5), 0.0, 0.0), "FALLBACK_E1_LORA_RL")
        self.assertEqual(C.stage3_decision(0.9, (-0.1, 0.5), 0.0, 0.0), "AGROUP_CI_CONTAINS_0_USE_STAGE2_FIDELITY")
        base = {str(i): 0.0 for i in range(50)}
        agrp = {str(i): 1.0 + (i % 3) * 0.1 for i in range(50)}
        lora = {k: 0.5 * v for k, v in agrp.items()}
        r = C.retention_bootstrap(lora, agrp, base, n_boot=500)
        self.assertAlmostEqual(r["retention"], 0.5)
        self.assertLessEqual(r["lo"], 0.5 + 1e-9)
        self.assertGreaterEqual(r["hi"], 0.5 - 1e-9)
        pb = C.paired_bootstrap([1.0] * 10, n_boot=200)
        self.assertEqual((pb["mean"], pb["lo"], pb["hi"]), (1.0, 1.0, 1.0))


class TestStage1EndToEnd(unittest.TestCase):
    def test_tiny_models(self):
        from safetensors.torch import save_file

        import stage1_spectrum

        g = torch.Generator().manual_seed(2)
        with tmpdir() as td:
            td = Path(td)
            base, agr = td / "base", td / "runs" / "x" / "exports" / "step_100"
            base.mkdir()
            agr.mkdir(parents=True)
            wb = {
                "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(64, 48, generator=g),
                "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(40, 48, generator=g),
                "model.language_model.layers.0.input_layernorm.weight": torch.ones(48),
                "model.language_model.embed_tokens.weight": torch.randn(100, 48, generator=g),
            }
            wb = {k: v.to(torch.bfloat16) for k, v in wb.items()}
            wa = dict(wb)
            k = "model.language_model.layers.0.mlp.down_proj.weight"
            wa[k] = (wb[k].float() + 0.05 * low_rank(64, 48, 3)).to(torch.bfloat16)
            wa["lm_head.weight"] = wa["model.language_model.embed_tokens.weight"].clone()
            save_file(wb, str(base / "model.safetensors-00001-of-00002.safetensors"))
            save_file({}, str(base / "model.safetensors-00002-of-00002.safetensors"))
            save_file(wa, str(agr / "model.safetensors"))
            (td / "runs" / "x" / "export_step100_sha256.txt").write_text(f"{C.sha256_file(agr / 'model.safetensors')}  model.safetensors\n")
            run = td / "out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = stage1_spectrum.main(["--base-dir", str(base), "--agroup-dir", str(agr),
                                           "--agroup-sha-file", str(td / "runs" / "x" / "export_step100_sha256.txt"),
                                           "--run-dir", str(run), "--threads", "1", "--ranks", "1,3,8",
                                           "--skip-sha", "--no-t035-guard"])
            out = buf.getvalue()
            self.assertEqual(rc, 0, out[-2000:])
            self.assertIn("status: T036_STAGE1_DONE", out)
            self.assertIn("failures: 0", out)
            s = json.loads((run / "stage1_summary.json").read_text())
            self.assertEqual(s["agroup_dtypes"], ["BF16"])
            self.assertEqual(s["fp32_actor_shards"], 0)
            self.assertTrue(s["agroup_lm_head_equals_agroup_embed"])
            rows = [json.loads(l) for l in (run / "stage1_layers.jsonl").read_text().splitlines()]
            down = next(r for r in rows if r["type"] == "mlp.down_proj")
            self.assertGreater(down["energy_r3"], 0.9)
            self.assertIn("frac_lt_1ulp", down)
            q = next(r for r in rows if r["type"] == "attn.q_proj")
            self.assertEqual(q["frac_changed"], 0.0)
            self.assertIsNone(q["energy_r1"])
            self.assertEqual(s["aggregate"]["n_matrix_target"], 1)


# ----------------------------------------------------------------------------- fp32 calibration (inbox #1)

class FakeShard:  # stands in for torch.distributed.tensor.Shard
    def __init__(self, dim):
        self.dim = dim


class FakeReplicate:
    pass


class FakeDTensor:
    def __init__(self, local, placement, shape):
        self._local_tensor = local
        self.placements = (placement,)
        self.shape = torch.Size(shape)


class FakeShardMeta:
    def __init__(self, off):
        self.shard_offsets = off


class FakeLocalShard:
    def __init__(self, t, off):
        self.tensor = t
        self.metadata = FakeShardMeta(off)


class FakeShardedTensor:
    def __init__(self, t, off, size):
        self._s = [FakeLocalShard(t, off)]
        self._size = size

    def local_shards(self):
        return self._s

    def size(self):
        return torch.Size(self._size)


def write_fsdp_shards(actor: Path, full: dict, ws: int = 2, kind: str = "dtensor"):
    """Split full tensors the way FSDP does and save model_world_size_W_rank_R.pt files."""
    actor.mkdir(parents=True, exist_ok=True)
    per_rank = [dict() for _ in range(ws)]
    for k, t in full.items():
        if t.dim() == 0 or t.shape[0] < ws:
            for r in range(ws):
                per_rank[r][k] = FakeDTensor(t.clone(), FakeReplicate(), t.shape) if kind == "dtensor" else t.clone()
            continue
        chunks = list(torch.chunk(t, ws, dim=0))
        off = 0
        for r, c in enumerate(chunks):
            if kind == "dtensor":
                v = FakeDTensor(c.clone(), FakeShard(0), t.shape)
            elif kind == "sharded":
                v = FakeShardedTensor(c.clone(), [off] + [0] * (t.dim() - 1), list(t.shape))
            else:
                v = c.clone()
            per_rank[r]["_fsdp_wrapped_module." + k] = v
            off += c.shape[0]
    for r, sd in enumerate(per_rank):
        torch.save(sd, str(actor / f"model_world_size_{ws}_rank_{r}.pt"))


class TestFSDPReader(unittest.TestCase):
    def test_reassembly_all_kinds(self):
        g = torch.Generator().manual_seed(4)
        full = {"model.language_model.layers.0.mlp.down_proj.weight": torch.randn(7, 5, generator=g),
                "model.language_model.layers.0.input_layernorm.weight": torch.randn(9, generator=g)}
        for kind in ("dtensor", "sharded", "plain"):
            with tmpdir() as td:
                write_fsdp_shards(Path(td) / "actor", full, ws=3, kind=kind)
                rd = C.FSDPShardReader(Path(td) / "actor")
                self.assertEqual(rd.keys(), sorted(full))
                for k, t in full.items():
                    self.assertTrue(torch.equal(rd.get(k), t), (kind, k))

    def test_replicate_and_incomplete(self):
        t = torch.randn(1, 4)
        with tmpdir() as td:
            write_fsdp_shards(Path(td) / "a", {"x.weight": t}, ws=2)
            self.assertTrue(torch.equal(C.FSDPShardReader(Path(td) / "a").get("x.weight"), t))
            (Path(td) / "a" / "model_world_size_2_rank_1.pt").unlink()
            with self.assertRaises(RuntimeError):
                C.FSDPShardReader(Path(td) / "a")

    def test_clean_key(self):
        self.assertEqual(C.clean_fsdp_key("_fsdp_wrapped_module.model._checkpoint_wrapped_module.layers.0.w"), "model.layers.0.w")


class TestCalibrationEndToEnd(unittest.TestCase):
    def test_tiny_fp32_vs_bf16(self):
        from safetensors.torch import save_file

        import calibrate_fp32

        g = torch.Generator().manual_seed(8)
        with tmpdir() as td:
            td = Path(td)
            base = td / "base"
            base.mkdir()
            wb = {"model.language_model.layers.0.mlp.down_proj.weight": torch.randn(96, 64, generator=g).to(torch.bfloat16),
                  "model.language_model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16)}
            k = "model.language_model.layers.0.mlp.down_proj.weight"
            # true update: rank 3, about one bf16 step in size, so rounding hides part of it
            ulp = C.bf16_ulp(wb[k])
            delta = low_rank(96, 64, 3, seed=1)
            delta = delta / delta.abs().max() * float(ulp.median()) * 1.5
            wc = {k: wb[k].float() + delta,
                  "model.language_model.layers.0.input_layernorm.weight": torch.ones(64) + 1e-3}
            ra = td / "runs" / "t026"
            write_fsdp_shards(ra / "checkpoints" / "global_step_100" / "actor", wc, ws=2)
            (ra / "exports" / "step_100").mkdir(parents=True)
            save_file({kk: v.to(torch.bfloat16) for kk, v in wc.items()}, str(ra / "exports" / "step_100" / "model.safetensors"))
            save_file(wb, str(base / "model.safetensors-00001-of-00002.safetensors"))
            save_file({}, str(base / "model.safetensors-00002-of-00002.safetensors"))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = calibrate_fp32.main(["--base-dir", str(base), "--routea-run", str(ra), "--run-dir", str(td / "out"),
                                          "--threads", "1", "--ranks", "1,3,8", "--skip-sha", "--no-t035-guard",
                                          "--expect-ckpt-bytes", "0"])
            out = buf.getvalue()
            self.assertEqual(rc, 0, out[-2000:])
            self.assertIn("status: T036_CALIB_DONE", out)
            self.assertIn("failures: 0", out)
            s = json.loads((td / "out" / "calib_summary.json").read_text())
            a = s["aggregate"]
            self.assertEqual(a["n_matrix_target"], 1)
            self.assertAlmostEqual(a["fp32_energy_r3_median_target"], 1.0, places=5)
            self.assertLess(a["bf16_energy_r3_median_target"], 0.99)
            self.assertGreater(a["diff_energy_r3_median_target"], 0.0)
            self.assertGreater(a["fp32_frac_lt_half_ulp_median_target"], 0.0)
            self.assertEqual(a["export_eq_rounded_ckpt_min_all"], 1.0)
            self.assertFalse(s["ckpt_bytes_match_T026"])


# ----------------------------------------------------------------------------- calibration 2 (inbox #2)

class TestCalibration2(unittest.TestCase):
    def _direct(self, d32, d16, r):
        u, s, vh = torch.linalg.svd(d16.double(), full_matrices=False)
        ur, vr = u[:, :r], vh[:r].t()
        f = float((d32.double() ** 2).sum())
        cap = float((ur.t() @ d32.double() @ vr).pow(2).sum()) / f
        err = float((d32.double() - ur @ torch.diag(s[:r]) @ vr.t()).pow(2).sum()) / f
        s32 = torch.linalg.svdvals(d32.double()) ** 2
        return cap, err, float(s32[:r].sum() / s32.sum())

    def test_matches_direct_svd(self):
        import calibrate2_subspace as K

        g = torch.Generator().manual_seed(12)
        for shape in ((60, 24), (24, 60)):
            d32 = low_rank(*shape, 4, seed=shape[0]) + 0.3 * torch.randn(*shape, generator=g)
            d16 = d32 + 0.8 * torch.randn(*shape, generator=g)
            m = K.capture_metrics(d32, d16, (2, 4, 8, 64))
            for r in (2, 4, 8):
                cap, err, opt = self._direct(d32, d16, r)
                self.assertAlmostEqual(m[f"capture_r{r}"], cap, places=6)
                self.assertAlmostEqual(m[f"err_bf16lora_r{r}"], err, places=6)
                self.assertAlmostEqual(m[f"opt_r{r}"], opt, places=6)
                self.assertLessEqual(m[f"capture_r{r}"], m[f"opt_r{r}"] + 1e-9)
                self.assertGreaterEqual(m[f"err_bf16lora_r{r}"], m[f"err_opt_r{r}"] - 1e-9)
            self.assertEqual(m["opt_r64"], 1.0)

    def test_identical_inputs_hit_optimum(self):
        import calibrate2_subspace as K

        d = low_rank(40, 30, 6) + 0.1 * torch.randn(40, 30, generator=torch.Generator().manual_seed(2))
        m = K.capture_metrics(d, d.clone(), (3, 6))
        for r in (3, 6):
            self.assertAlmostEqual(m[f"capture_r{r}"], m[f"opt_r{r}"], places=6)
            self.assertAlmostEqual(m[f"err_bf16lora_r{r}"], m[f"err_opt_r{r}"], places=6)
            self.assertAlmostEqual(m[f"capture_ratio_r{r}"], 1.0, places=6)

    def test_end_to_end(self):
        from safetensors.torch import save_file

        import calibrate2_subspace as K

        g = torch.Generator().manual_seed(21)
        with tmpdir() as td:
            td = Path(td)
            (td / "base").mkdir()
            k = "model.language_model.layers.0.mlp.down_proj.weight"
            wb = {k: torch.randn(96, 64, generator=g).to(torch.bfloat16),
                  "model.language_model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16)}
            ulp = C.bf16_ulp(wb[k])
            delta = low_rank(96, 64, 3, seed=5)
            delta = delta / delta.abs().max() * float(ulp.median()) * 1.5
            wc = {k: wb[k].float() + delta, "model.language_model.layers.0.input_layernorm.weight": torch.ones(64)}
            ra = td / "runs" / "t026"
            write_fsdp_shards(ra / "checkpoints" / "global_step_100" / "actor", wc, ws=2)
            (ra / "exports" / "step_100").mkdir(parents=True)
            save_file({kk: v.to(torch.bfloat16) for kk, v in wc.items()}, str(ra / "exports" / "step_100" / "model.safetensors"))
            save_file(wb, str(td / "base" / "model.safetensors-00001-of-00002.safetensors"))
            save_file({}, str(td / "base" / "model.safetensors-00002-of-00002.safetensors"))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = K.main(["--pro5000-base", str(td), "--base-dir", str(td / "base"), "--routea-run", str(ra),
                             "--run-dir", str(td / "out"), "--threads", "1", "--ranks", "1,3,8",
                             "--skip-sha", "--no-t035-guard", "--expect-ckpt-bytes", "0"])
            out = buf.getvalue()
            self.assertEqual(rc, 0, out[-2000:])
            self.assertIn("status: T036_CALIB2_DONE", out)
            a = json.loads((td / "out" / "calib2_summary.json").read_text())["aggregate"]
            self.assertEqual(a["n_matrix_target"], 1)
            self.assertAlmostEqual(a["opt_r3_median_target"], 1.0, places=5)
            self.assertLess(a["capture_r3_median_target"], 1.0)
            self.assertGreater(a["capture_r3_median_target"], 0.5)


# ----------------------------------------------------------------------------- A-2 source (inbox #3)

class TestA2Spectrum(unittest.TestCase):
    def test_guard_watches_t034(self):
        with tmpdir() as td:
            sd = Path(td) / "runs" / "t034_stage3_formal_x" / "step-statistics"
            sd.mkdir(parents=True)
            (sd / "1.json").write_text(json.dumps({"metrics": {"timing_s/step": 100.0}}))
            g = C.T035Guard(Path(td), poll_s=0, run_glob="t034_*")
            self.assertEqual(g.steps_dir, sd)
            (sd / "2.json").write_text(json.dumps({"metrics": {"timing_s/step": 115.0}}))
            self.assertIn("step 2", g.check(force=True))
            self.assertIsNone(C.T035Guard(Path(td), poll_s=0).steps_dir)

    @staticmethod
    def make_a2_fixture(td, delta_scale=3e-3, visual=True):
        from safetensors.torch import save_file

        g = torch.Generator().manual_seed(31)
        (td / "base").mkdir()
        k = "model.language_model.layers.0.mlp.down_proj.weight"
        q = "model.language_model.layers.0.self_attn.q_proj.weight"
        wb = {k: torch.randn(96, 64, generator=g).to(torch.bfloat16),
              q: torch.randn(40, 64, generator=g).to(torch.bfloat16),
              "model.language_model.layers.0.input_layernorm.weight": torch.ones(64, dtype=torch.bfloat16)}
        if visual:
            wb["model.visual.blocks.0.mlp.fc1.weight"] = torch.randn(16, 8, generator=g).to(torch.bfloat16)
        wc = {kk: v.float() for kk, v in wb.items()}
        wc[k] = wc[k] + delta_scale * low_rank(96, 64, 3, seed=2)
        wc[q] = wc[q] + delta_scale * low_rank(40, 64, 2, seed=3) + 1e-4 * torch.randn(40, 64, generator=g)
        wc["model.language_model.layers.0.input_layernorm.weight"] = wc["model.language_model.layers.0.input_layernorm.weight"] + 1e-5
        work = td / "runs" / "t035_stage4_formal_x"
        ckpt = td / "shm" / "t035_ckpt" / "t035_stage4_formal_x" / "global_step_100"
        write_fsdp_shards(ckpt / "actor", wc, ws=2)
        (work / "exports" / "step_100").mkdir(parents=True)
        save_file({kk: v.to(torch.bfloat16) for kk, v in wc.items()}, str(work / "exports" / "step_100" / "model.safetensors"))
        (work / "exports" / "step_100" / "config.json").write_text("{}")
        (work / "run_meta.json").write_text(json.dumps({"tutor": "/data/models/Qwen3.5-4B", "other": "x"}))
        save_file(wb, str(td / "base" / "model.safetensors-00001-of-00002.safetensors"))
        save_file({}, str(td / "base" / "model.safetensors-00002-of-00002.safetensors"))
        return k, q, wb, wc, work, ckpt

    @staticmethod
    def run_a2(td, work, ckpt, *more):
        import a2_spectrum

        run = td / "runs" / "t036_a2spec_x"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = a2_spectrum.main(["--pro5000-base", str(td), "--base-dir", str(td / "base"), "--t035-work", str(work),
                                   "--ckpt-step", str(ckpt), "--shm-out", str(td / "shm" / "t036_a2_lora" / "x"),
                                   "--run-dir", str(run), "--threads", "1", "--ranks", "1,2,8",
                                   "--lora-ranks", "2,4,8", "--data-copy-ranks", "2,4", "--skip-sha", "--no-guard",
                                   "--skip-repro-a-check", "--shm-reserve-gb", "0", "--full-delta-shard-gb", "0.00001", *more])
        return rc, buf.getvalue(), run

    def test_end_to_end_adapters(self):
        from safetensors import safe_open

        with tmpdir() as td:
            td = Path(td)
            k, q, wb, wc, work, ckpt = self.make_a2_fixture(td)
            rc, out, run = self.run_a2(td, work, ckpt)
            self.assertEqual(rc, 0, out[-2500:])
            self.assertIn("status: T036_A2SPEC_DONE", out)
            s = json.loads((run / "a2_summary.json").read_text())
            # A2-0: same base, frozen visual tensor unchanged, model path read from run_meta.json
            self.assertEqual(s["base_check"]["unchanged_tensors"], 1)
            self.assertLess(s["base_check"]["matrix_relf_max"], 0.02)
            self.assertEqual(s["t035_model_path_refs"], ["/data/models/Qwen3.5-4B"])
            # A2-1.2: full-rank delta in shm, bf16, base key names, zero-delta tensors skipped, cosine ~1
            fd = s["full_delta"]
            self.assertEqual((fd["tensors"], fd["zero_delta_tensors"]), (3, 1))
            self.assertGreater(fd["files"], 1)
            self.assertGreater(fd["cos_global"], 0.999)
            self.assertGreater(fd["cos_min_tensor"], 0.999)
            fdir = td / "shm" / "t036_a2_lora" / "x" / "full_delta"
            idx = json.loads((fdir / "delta.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual(sorted(idx), sorted(kk for kk in wb if "visual" not in kk))
            with safe_open(str(fdir / idx[q]), "pt") as f:
                dq = f.get_tensor(q)
            self.assertEqual(dq.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(dq, (wc[q] - wb[q].float()).to(torch.bfloat16)))
            sums = C.parse_sha256_manifest(fdir.parent / "full_delta_sha256.txt")
            self.assertEqual(sums[idx[q]], C.sha256_file(fdir / idx[q]))
            self.assertFalse((run / "full_delta").exists())
            self.assertEqual(s["aggregate"]["n_matrix_target"], 2)
            self.assertEqual(sorted(s["adapters"]), ["r2", "r4", "r8"])
            self.assertTrue(s["adapters"]["r2"]["data_copy_sha256_ok"])
            self.assertNotIn("data_dir", s["adapters"]["r8"])
            self.assertTrue((run / "adapters" / "r4" / "adapter_config.json").is_file())
            self.assertFalse((run / "adapters" / "r8").exists())
            cfg, f = C.load_peft_adapter(td / "shm" / "t036_a2_lora" / "x" / "r2")
            self.assertEqual(cfg["r"], 2)
            b, a = f[module_path_of_k(q)]
            d32 = wc[q] - wb[q].float()
            u, sv, vh = torch.linalg.svd(d32, full_matrices=False)
            best = (u[:, :2] * sv[:2]) @ vh[:2]
            self.assertLess(float((b.float() @ a.float() - best).norm() / best.norm()), 2e-2)
            b3, a3 = C.load_peft_adapter(td / "shm" / "t036_a2_lora" / "x" / "r4")[1][module_path_of_k(k)]
            self.assertLess(float((b3.float() @ a3.float() - (wc[k] - wb[k].float())).norm() / (wc[k] - wb[k].float()).norm()), 2e-2)

    def test_base_mismatch_stops_and_cleans_partial_delta(self):
        with tmpdir() as td:
            td = Path(td)
            _, _, _, _, work, ckpt = self.make_a2_fixture(td, delta_scale=1.0)
            rc, out, run = self.run_a2(td, work, ckpt)
            self.assertEqual(rc, 6, out[-1500:])
            self.assertIn("status: T036_A2SPEC_BASE_MISMATCH", out)
            self.assertFalse((td / "shm" / "t036_a2_lora" / "x" / "full_delta").exists())
            self.assertFalse((td / "shm" / "t036_a2_lora" / "x" / "r2").exists())

    def test_no_full_delta_flag(self):
        with tmpdir() as td:
            td = Path(td)
            _, _, _, _, work, ckpt = self.make_a2_fixture(td)
            rc, out, run = self.run_a2(td, work, ckpt, "--no-full-delta")
            self.assertEqual(rc, 5, out[-1500:])
            self.assertIn("status: T036_A2SPEC_DONE_NO_FULL_DELTA", out)
            self.assertTrue((td / "shm" / "t036_a2_lora" / "x" / "r8" / "adapter_model.safetensors").is_file())
            self.assertFalse((td / "shm" / "t036_a2_lora" / "x" / "full_delta").exists())

    def test_shm_reserve_blocks_start(self):
        with tmpdir() as td:
            td = Path(td)
            _, _, _, _, work, ckpt = self.make_a2_fixture(td)
            rc, out, run = self.run_a2(td, work, ckpt, "--shm-reserve-gb", "1e9")
            self.assertEqual(rc, 1)
            self.assertIn("adapters + reserve", out)
            self.assertFalse((td / "shm" / "t036_a2_lora" / "x").exists())

    def test_repro_a_export_check(self):
        import a2_spectrum

        with tmpdir() as td:
            td = Path(td)
            ed = td / C.AGROUP_EXPORT_REL
            ed.mkdir(parents=True)
            (ed / "model.safetensors").write_bytes(b"abc")
            (ed / "config.json").write_text("{}")
            man = td / C.AGROUP_SHA_REL
            good = {n: C.sha256_file(ed / n) for n in ("model.safetensors", "config.json")}
            orig = a2_spectrum.AGROUP_MODEL_SHA256_REPORTED
            try:
                man.write_text("".join(f"{v}  {n}\n" for n, v in good.items()))
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):  # manifest fine but != T-017 value
                        a2_spectrum.verify_repro_a_export(td)
                a2_spectrum.AGROUP_MODEL_SHA256_REPORTED = good["model.safetensors"]
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(a2_spectrum.verify_repro_a_export(td)["repro_a_files_ok"], "2/2")
                (ed / "config.json").write_text("{ }")
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        a2_spectrum.verify_repro_a_export(td)
            finally:
                a2_spectrum.AGROUP_MODEL_SHA256_REPORTED = orig


# ----------------------------------------------------------------------------- A-2 line A2-2 .. A2-5 (card v2)

def synth_dialogue(gold="7", solve_at=2, think=True):
    msgs = [{"role": "system", "content": "tutor"}, {"role": "user", "content": "I do not know where to start."}]
    for t in range(1, 4):
        msgs.append({"role": "assistant", "content": ("<think>secret plan</think>" if think else "") + f"Hint {t}?"})
        msgs.append({"role": "user", "content": f"my answer is {gold}" if t >= solve_at else "maybe 3?"})
    return msgs


class TestA2Line(unittest.TestCase):
    def test_scale_adapter_alpha_in_b(self):
        import a2_common as A

        g = torch.Generator().manual_seed(41)
        p = "model.language_model.layers.0.mlp.down_proj"
        f = {p: (torch.randn(12, 3, generator=g).to(torch.bfloat16), torch.randn(3, 8, generator=g).to(torch.bfloat16))}
        with tmpdir() as td:
            td = Path(td)
            C.save_peft_adapter(td / "r3", f, 3, base_model_path="base")
            info = A.scale_adapter(td / "r3", td / "r3_a0.5", 0.5)
            cfg, f2 = C.load_peft_adapter(td / "r3_a0.5")
            self.assertEqual((cfg["r"], cfg["lora_alpha"]), (3, 3))
            self.assertTrue(torch.equal(f2[p][0], (f[p][0].float() * 0.5).to(torch.bfloat16)))
            self.assertTrue(torch.equal(f2[p][1], f[p][1]))
            self.assertEqual(json.loads((td / "r3_a0.5" / "t036_meta.json").read_text())["alpha"], 0.5)
            self.assertEqual(C.parse_sha256_manifest(td / "r3_a0.5_sha256.txt")["adapter_model.safetensors"], info["adapter_sha256"])

    def test_merge_lora_and_full_delta_onto_repro_a(self):
        from safetensors.torch import load_file, save_file

        import a2_common as A
        from a2_spectrum import FullDeltaWriter

        g = torch.Generator().manual_seed(42)
        base_key = "model.language_model.layers.0.mlp.down_proj.weight"
        host_key = "language_model.model.layers.0.mlp.down_proj.weight"  # repro-A export spelling
        norm_key = "language_model.model.norm.weight"
        with tmpdir() as td:
            td = Path(td)
            (td / "repa").mkdir()
            host = {host_key: torch.randn(12, 8, generator=g).to(torch.bfloat16), norm_key: torch.ones(8, dtype=torch.bfloat16)}
            save_file(host, str(td / "repa" / "model.safetensors"))
            (td / "repa" / "config.json").write_text("{}")
            (td / "repa" / ".msc").write_text("x")
            os.chmod(td / "repa" / ".msc", 0)  # unreadable hub metadata, as in /data/models/Qwen3.5-4B
            b, a = torch.randn(12, 2, generator=g).to(torch.bfloat16), torch.randn(2, 8, generator=g).to(torch.bfloat16)
            C.save_peft_adapter(td / "r2", {C.module_path_of(base_key): (b, a)}, 2, base_model_path="base")
            d = 1e-3 * torch.randn(12, 8, generator=g)
            w = FullDeltaWriter(td / "full_delta", 10 ** 9)
            w.add(base_key, d)
            w.finish()
            with self.assertRaises(RuntimeError):  # merged models only in /dev/shm
                A.merge_into(td / "repa", td / "m0", adapter_dir=td / "r2")
            info = A.merge_into(td / "repa", td / "m1", adapter_dir=td / "r2", adapter_alpha=0.5, allow_any_root=True)
            self.assertEqual(info["lora_tensors"], 1)
            m1 = load_file(str(td / "m1" / "model.safetensors"))
            self.assertTrue(torch.equal(m1[host_key], (host[host_key].float() + 0.5 * (b.float() @ a.float())).to(torch.bfloat16)))
            self.assertTrue(torch.equal(m1[norm_key], host[norm_key]))
            self.assertTrue((td / "m1" / "config.json").is_file())
            self.assertFalse((td / "m1" / ".msc").exists())
            A.merge_into(td / "repa", td / "m6", full_delta_dir=td / "full_delta", allow_any_root=True)
            m6 = load_file(str(td / "m6" / "model.safetensors"))
            self.assertTrue(torch.equal(m6[host_key], (host[host_key].float() + d.to(torch.bfloat16).float()).to(torch.bfloat16)))
            C.save_peft_adapter(td / "bad", {"model.language_model.layers.9.mlp.down_proj": (b, a)}, 2, base_model_path="base")
            with self.assertRaises(RuntimeError):
                A.merge_into(td / "repa", td / "m9", adapter_dir=td / "bad", allow_any_root=True)
            self.assertFalse((td / "m9").exists())

    def test_student_solved_before(self):
        import a2_common as A

        turns = A.student_solved_before(synth_dialogue(solve_at=2), "7", lambda gold, t: gold in t)
        self.assertEqual([t["turn"] for t in turns], [1, 2, 3])
        self.assertEqual([t["student_solved_before"] for t in turns], [False, False, True])
        self.assertEqual([t["student_solved_any_before"] for t in turns], [False, False, True])
        msgs = synth_dialogue(solve_at=1)
        msgs[5]["content"] = "wait, maybe 3?"  # solved, then un-solved: per-turn flag drops, the running one stays
        turns = A.student_solved_before(msgs, "7", lambda gold, t: gold in t)
        self.assertEqual([t["student_solved_before"] for t in turns], [False, True, False])
        self.assertEqual([t["student_solved_any_before"] for t in turns], [False, True, True])
        self.assertEqual(A.branch_points(turns), [2])
        pre = A.prefix_messages(msgs, 2)
        self.assertEqual([m["role"] for m in pre], ["system", "user"])
        with self.assertRaises(ValueError):
            A.prefix_messages(msgs, 1)
        self.assertTrue(A.length_matched(100, 115))
        self.assertFalse(A.length_matched(100, 120))

    def test_math_verify_hook(self):
        import a2_common as A

        try:
            fn = A.math_verify_fn()
        except ImportError:
            self.skipTest("math-verify not installed here (the Pro 5000 env pins 0.8.0)")
        self.assertTrue(fn("7", "so the answer is $7$"))
        self.assertFalse(fn("7", "so the answer is $8$"))

    def test_record_checks_manifest_and_fitting_guard(self):
        import a2_common as A

        msgs = synth_dialogue()
        rec = {"source_id": "p1", "condition": "D4:r128:a0.5", "episode": 0, "split": "dev", "messages": msgs,
               "posttest": [1, 0], "gates": {"teaching_failed": False}, "score": 0.5,
               "turns": A.student_solved_before(msgs, "7", lambda g, t: g in t)}
        self.assertEqual(A.validate_record(rec), [])
        self.assertTrue(A.validate_record({**rec, "split": "val"}))
        self.assertTrue(A.validate_record({**rec, "condition": "D9"}))
        self.assertEqual(A.validate_record({**rec, "condition": "DR"}), [])
        self.assertEqual(A.validate_record({**rec, "condition": "E4:r32:a0.5"}), [])
        self.assertEqual(A.validate_record({**rec, "split": "train", "condition": "A2-5:D2"}), [])
        with tmpdir() as td:
            td = Path(td)
            (td / "dev.jsonl").write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n")
            (td / "train.jsonl").write_text(json.dumps({**rec, "split": "train"}) + "\n")
            man = A.write_transcript_manifest(td)
            self.assertEqual(man["files"]["dev.jsonl"]["lines"], 2)
            self.assertEqual(man["total_lines"], 3)
            self.assertEqual(len(A.load_for_fitting([td / "train.jsonl"])), 1)
            with self.assertRaises(PermissionError):
                A.load_for_fitting([td / "train.jsonl", td / "dev.jsonl"])

    @staticmethod
    def cond(theta, gate, empty=0.0, unfinished=0.0):
        return {"theta": {f"p{i}": v for i, v in enumerate(theta)}, "gate_fail": gate, "empty": empty, "unfinished": unfinished}

    def test_combo_rules(self):
        import a2_common as A

        n = 40
        d0 = self.cond([0.0] * n, 0.87)
        d1 = self.cond([1.0 + 0.01 * (i % 3) for i in range(n)], 0.80)
        d2 = self.cond([0.2] * n, 0.06)
        good = A.combo_rules(self.cond([0.85] * n, 0.40), d0, d1, d2)  # keeps >= 80% of D1's gain, gate <= 0.43
        self.assertEqual((good["rule1_transfer_kept"], good["rule2_norms_better"], good["rule3_no_new_problem"]), (True, True, True))
        lost = A.combo_rules(self.cond([0.7] * n, 0.40), d0, d1, d2)
        self.assertFalse(lost["rule1_transfer_kept"])
        self.assertFalse(lost["rules_1_3_met"])
        self.assertFalse(A.combo_rules(self.cond([0.9] * n, 0.44), d0, d1, d2)["rule2_norms_better"])
        self.assertFalse(A.combo_rules(self.cond([0.9] * n, 0.40, empty=0.06), d0, d1, d2)["rule3_no_new_problem"])
        flat_d1 = self.cond([(-1) ** i * 0.5 for i in range(n)], 0.80)  # D1 - D0 interval contains 0 -> rule 1 not judged
        nj = A.combo_rules(self.cond([-5.0] * n, 0.40), d0, flat_d1, d2)
        self.assertIsNone(nj["rule1_transfer_kept"])
        self.assertTrue(nj["rules_1_3_met"])
        self.assertEqual(A.choose_blind_combo(good, lost), "D4")
        self.assertEqual(A.choose_blind_combo(lost, good), "D5")
        self.assertEqual(A.choose_blind_combo(lost, lost), "D4")
        better = A.combo_rules(self.cond([0.95] * n, 0.40), d0, d1, d2)
        self.assertEqual(A.choose_blind_combo(good, better), "D5")
        self.assertEqual(A.choose_blind_combo(better, good), "D4")
        self.assertTrue(A.combo_success(good, 0.10, 0.10))
        self.assertFalse(A.combo_success(good, 0.12, 0.10))

    def test_blind_export_neutral_and_sealed(self):
        import a2_common as A

        items = [{"condition": c, "source_id": f"p{i}", "episode": 0, "problem": f"problem {i}", "reference_answer": "7",
                  "messages": synth_dialogue()} for c in ("D1", "D2", "D4") for i in range(4)]
        with tmpdir() as td:
            td = Path(td)
            with self.assertRaises(ValueError):
                A.blind_export(items, 5, td / "exp", td / "exp" / "key")
            info = A.blind_export(items, 5, td / "exp", td / "sealed")
            self.assertEqual(info["n_items"], 12)
            rows = [json.loads(l) for l in (td / "exp" / "blind_items.jsonl").read_text().splitlines()]
            self.assertEqual([r["blind_id"] for r in rows], [f"B{i:03d}" for i in range(1, 13)])
            text = (td / "exp" / "blind_items.jsonl").read_text()
            for bad in ("D1", "D2", "D4", "condition", "secret plan", "<think>", "gates", "teaching", "source_id", "episode"):
                self.assertNotIn(bad, text)
            self.assertEqual({tuple(r) for r in rows}, {A.BLIND_ITEM_FIELDS})
            self.assertEqual({d["role"] for r in rows for d in r["dialogue"]}, {"tutor", "student"})
            key = json.loads((td / "sealed" / "blind_key.json").read_text())["key"]
            self.assertEqual(sorted(k["condition"] for k in key.values()).count("D2"), 4)
            self.assertEqual(info["key_sha256"], C.sha256_file(td / "sealed" / "blind_key.json"))
            self.assertEqual(sorted(os.listdir(td / "exp")), ["blind_items.jsonl", "label_sheet.csv"])
            A.blind_export(items, 5, td / "exp2", td / "sealed2")
            self.assertEqual((td / "exp2" / "blind_items.jsonl").read_text(), text)
            self.assertEqual(A.sample_problems([f"p{i}" for i in range(100)], 50, 9), A.sample_problems([f"p{i}" for i in range(99, -1, -1)], 50, 9))
            with self.assertRaises(ValueError):
                A.blind_export(items + items[:1], 5, td / "exp3", td / "sealed3")

    def test_stats_known_values(self):
        import a2_common as A

        self.assertAlmostEqual(A.mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(A.mcnemar_exact(3, 3), 1.0)
        self.assertEqual(A.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(A.cohen_kappa([True, True, False, False], [True, False, False, False]), 0.5)
        self.assertEqual(A.cohen_kappa([True] * 3, [True] * 3), 1.0)
        r = A.prf([True, True, False, False], [True, False, True, False])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (0.5, 0.5, 0.5))
        key = {f"B{i}": {"condition": c, "source_id": f"p{j}", "episode": 0}
               for i, (c, j) in enumerate((c, j) for c in ("D1", "D2", "D5") for j in range(5))}
        labels = {b: {"leak": False, "violation": k["condition"] == "D1"} for b, k in key.items()}
        judge = {(k["condition"], k["source_id"], 0): k["condition"] != "D2" for k in key.values()}
        s = A.blind_stats(labels, key, "D5", judge, relabels=labels)
        self.assertEqual(s["rates"]["D1"]["violation"], 1.0)
        self.assertEqual(s["mcnemar"]["D2_vs_D1_violation"]["c"], 5)
        self.assertAlmostEqual(s["mcnemar"]["D5_vs_D1_violation"]["p"], 0.0625)
        self.assertEqual(s["author_judge_vs_blind"]["recall"], 1.0)
        self.assertAlmostEqual(s["author_judge_vs_blind"]["precision"], 0.5)
        self.assertEqual(s["kappa"]["violation"], 1.0)
        with self.assertRaises(ValueError):
            A.blind_stats({"B0": labels["B0"]}, key, "D5")

    def test_tools_cli_end_to_end(self):
        import csv as _csv

        import a2_common as A
        import a2_tools

        n = 60
        with tmpdir() as td:
            td = Path(td)
            spec = {}
            means = {"D0": 0.0, "D1": 1.0, "D2": 0.3, "D3": 0.28, "D4": 0.9, "D5": 0.95}
            gates = {"D0": 0.87, "D1": 0.80, "D2": 0.06, "D3": 0.07, "D4": 0.40, "D5": 0.30}
            for c, m in means.items():
                with (td / f"{c}.csv").open("w", newline="") as fh:
                    w = _csv.writer(fh)
                    w.writerow(["source_id", "theta_hat_k16"])
                    for i in range(n):
                        w.writerow([f"p{i}", m + 0.01 * (i % 4)])
                spec[c] = {"theta_csv": f"{c}.csv", "gate_fail": gates[c], "empty": 0.01, "unfinished": 0.02}
            (td / "spec.json").write_text(json.dumps(spec))
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(a2_tools.main(["decide", "--spec", str(td / "spec.json"), "--out", str(td / "dec.json")]), 0)
            dec = json.loads((td / "dec.json").read_text())
            self.assertEqual(dec["blind_combo"], "D5")
            self.assertTrue(dec["D3"]["pass"])
            self.assertTrue(dec["rules"]["D4"]["rules_1_3_met"])
            self.assertEqual(dec["rates"]["D4"]["gate_fail"], 0.40)
            self.assertIsNone(dec["rates"]["D4"]["leak_fail"])
            self.assertAlmostEqual(dec["theta_mean"]["D1"], 1.015)
            # blind sample -> export (D1, D2, D5) -> stats
            with (td / "val.jsonl").open("w") as fh:
                for i in range(n):
                    fh.write(json.dumps({"source_id": f"p{i}", "problem": f"q{i}", "answer": "7"}) + "\n")
            for c in ("D1", "D2", "D5"):
                with (td / f"{c}.jsonl").open("w") as fh:
                    for i in range(n):
                        for ep in (1, 0):
                            fh.write(json.dumps({"source_id": f"p{i}", "episode": ep, "split": "dev", "messages": synth_dialogue(),
                                                 "gates": {"teaching_failed": c == "D1"}}) + "\n")
            with redirect_stdout(io.StringIO()):
                a2_tools.main(["blind-sample", "--problems", str(td / "val.jsonl"), "--seed", "20261202", "--n", "10",
                               "--out", str(td / "sample.txt")])
                rc = a2_tools.main(["blind-export", "--problems", str(td / "val.jsonl"), "--seed", "7", "--sample", str(td / "sample.txt"),
                                    "--transcripts", f"D1={td / 'D1.jsonl'}", "--transcripts", f"D2={td / 'D2.jsonl'}",
                                    "--transcripts", f"D5={td / 'D5.jsonl'}", "--out-dir", str(td / "exp"),
                                    "--key-dir", str(td / "sealed"), "--kappa-n", "6"])
            self.assertEqual(rc, 0)
            key = json.loads((td / "sealed" / "blind_key.json").read_text())["key"]
            self.assertEqual(len(key), 30)
            self.assertEqual({k["episode"] for k in key.values()}, {0})
            self.assertEqual(len((td / "exp_kappa" / "blind_items.jsonl").read_text().splitlines()), 6)
            for name in ("labels.csv", "relabels.csv"):
                with (td / name).open("w", newline="") as fh:
                    w = _csv.writer(fh)
                    w.writerow(A.LABEL_COLUMNS)
                    for b, k in key.items():
                        w.writerow([b, "no", "", "", "是" if k["condition"] == "D1" else "否", "", ""])
            with redirect_stdout(io.StringIO()):
                rc = a2_tools.main(["blind-stats", "--key", str(td / "sealed" / "blind_key.json"), "--labels", str(td / "labels.csv"),
                                    "--relabels", str(td / "relabels.csv"), "--combo", "D5",
                                    "--author-judge", f"D1={td / 'D1.jsonl'}", "--author-judge", f"D2={td / 'D2.jsonl'}",
                                    "--author-judge", f"D5={td / 'D5.jsonl'}", "--out", str(td / "bs.json")])
            self.assertEqual(rc, 0)
            bs = json.loads((td / "bs.json").read_text())
            self.assertEqual(bs["author_judge_vs_blind"]["f1"], 1.0)
            self.assertEqual(bs["mcnemar"]["D5_vs_D1_violation"]["c"], 10)

    def test_fidelity_rank_choice(self):
        import a2_fidelity

        self.assertEqual(a2_fidelity.pick_rank({32: 0.6, 128: 0.82, 512: 0.9}), (128, False))
        self.assertEqual(a2_fidelity.pick_rank({32: 0.6, 128: 0.7, 512: 0.75}), (512, True))
        self.assertEqual(a2_fidelity.pick_rank({32: None, 128: 0.81, 512: 0.95}), (128, False))


class TestA2DevSim(unittest.TestCase):
    T038_RUNNER = Path.home() / "项目/数学迁移/代码与工作树/headroom-test-20261201/training/headroom_test/headroom_runner.py"

    def test_labels_and_plan(self):
        import a2_dev_sim as S

        self.assertEqual([S.condition_label(c, 128) for c in S.ALL_CONDITIONS],
                         ["D0", "D1", "D2", "D3:r128:a1.0", "D4:r128:a0.5", "D5:r128:a1.0", "D6:full:a1.0", "DR"])
        self.assertEqual({c: S.PLAN[c]["runner"] for c in S.PLAN}, {"D0": "C1", **{c: "C2" for c in S.ALL_CONDITIONS[1:]}})
        argv = S.runner_argv(Path("r.py"), Path("/b"), Path("/rd"), "C2", Path("/dev/shm/x"), Path("/dev/shm/x.txt"),
                             "full", "http://s/v1", "http://j/v1", "K")
        self.assertIn("--a2-tutor", argv)
        self.assertEqual(argv[argv.index("--conditions") + 1], "C2")
        self.assertNotIn("--a2-tutor", S.runner_argv(Path("r.py"), Path("/b"), Path("/rd"), "C1", None, None, "full", "s", "j", "K"))

    def test_smoke_gate_only_c4(self):
        import a2_dev_sim as S

        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            self.assertFalse(S.smoke_gate_only_c4(rd, 2, "smoke"))
            gate = {"stop_reason": "SMOKE_GATE_C4_FOLLOWUP_LOW", "c4_followup_rate": None, "tech_ok": True, "votes_ok": True}
            (rd / "t038_summary.json").write_text(json.dumps({"smoke_gate": gate}), encoding="utf-8")
            self.assertTrue(S.smoke_gate_only_c4(rd, 2, "smoke"))
            self.assertFalse(S.smoke_gate_only_c4(rd, 2, "full"))
            self.assertFalse(S.smoke_gate_only_c4(rd, 1, "smoke"))
            for bad in ({"tech_ok": False}, {"votes_ok": False}, {"c4_followup_rate": 0.2},
                        {"stop_reason": "SMOKE_GATE_TECH_FAIL_OVER_1PCT"}):
                (rd / "t038_summary.json").write_text(json.dumps({"smoke_gate": {**gate, **bad}}), encoding="utf-8")
                self.assertFalse(S.smoke_gate_only_c4(rd, 2, "smoke"), bad)

    def test_server_commands_match_t038_runner(self):
        import re as _re

        import a2_dev_sim as S

        if not self.T038_RUNNER.is_file():
            self.skipTest("T-038 worktree not on this machine")
        src = self.T038_RUNNER.read_text(encoding="utf-8")
        for cmd, served in ((S.student_cmd("py", Path("m"), 1), "student-local"), (S.judge_cmd("py", Path("m"), 1), "judge-local")):
            flags = [x for x in cmd[3:] if x.startswith("--")]
            idx = src.index(f'"--served-model-name", "{served}"')
            block = src[src.rfind('"vllm.entrypoints.openai.api_server"', 0, idx) : src.index("]", idx)]
            runner_flags = _re.findall(r'"(--[a-z-]+)"', block)
            self.assertEqual(flags, runner_flags, served)
            for a, b in zip(cmd[3:], cmd[4:]):
                if a in ("--dtype", "--gpu-memory-utilization", "--max-model-len", "--max-num-seqs", "--tensor-parallel-size"):
                    self.assertIn(f'"{a}", "{b}"', block, (served, a))

    def test_archive_and_metrics(self):
        import a2_common as A
        import a2_dev_sim as S

        with tmpdir() as td:
            td = Path(td)
            rd = td / "D5"
            (rd / "transcripts").mkdir(parents=True)
            recs, trs = [], []
            for i in range(3):
                for d in range(2):
                    teach = "OK" if (i + d) % 2 == 0 else "REJECT"
                    recs.append({"condition": "C2", "source_id": f"p{i}", "dialogue_idx": d, "no_leak": "OK", "teaching": teach,
                                 "wnorm_valid": True, "wnorm_g_over_w": 0.1 * (i + 1), "wnorm_g": 0.1, "wnorm_w": 1.0,
                                 "simple_valid": True, "simple_g": 0.2, "simple_per_variant_outcomes": [[1, 0]], "variant_p_pres": [0.5],
                                 "num_turns": 4, "empty_visible_turns": 1 if d else 0, "unterminated_think_turns": 0,
                                 "bad_len_turns": 0, "truncated_seq": 0})
                    trs.append({"condition": "C2", "source_id": f"p{i}", "dialogue_idx": d, "messages": synth_dialogue()})
            (rd / "t038_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
            (rd / "transcripts" / "C2.jsonl").write_text("".join(json.dumps(t) + "\n" for t in trs[:-1]))
            arch = S.archive_condition(rd, "C2", "D5", "D5:r128:a1.0", {f"p{i}": "7" for i in range(3)}, lambda g, t: g in t, td / "arch")
            self.assertEqual((arch["lines"], arch["records_without_transcript"]), (5, 1))
            rows = [json.loads(l) for l in (td / "arch" / "D5.jsonl").read_text().splitlines()]
            self.assertEqual({r["condition"] for r in rows}, {"D5:r128:a1.0"})
            self.assertEqual({r["split"] for r in rows}, {"dev"})
            self.assertTrue(all(A.validate_record(r) == [] for r in rows))
            self.assertEqual([t["student_solved_before"] for t in rows[0]["turns"]], [False, False, True])
            met = S.condition_metrics(recs)
            self.assertAlmostEqual(met["rates"]["gate_fail"], 0.5)
            self.assertAlmostEqual(met["rates"]["empty"], 3 / 24)
            self.assertAlmostEqual(met["per_problem"]["p1"]["gw_all"], 0.2)
            self.assertAlmostEqual(met["per_problem"]["p0"]["gw_teach_ok"], 0.1)
            S.write_metric_csv(met["per_problem"], td / "m.csv")
            import a2_tools

            self.assertAlmostEqual(a2_tools.read_theta(td / "m.csv", "gw_all")["p2"], 0.3)
            self.assertEqual(len(a2_tools.read_theta(td / "m.csv", "gw_teach_ok")), 3)

    def test_main_end_to_end_with_fake_runner(self):
        """Drives a2_dev_sim.main with a fake T-038 runner: merges in /dev/shm, one runner call per condition,
        merged tutors deleted, archive / CSV / spec written, an earlier D2 spec merged in."""
        import types

        from safetensors.torch import load_file, save_file

        import a2_common as A
        import a2_dev_sim as S
        from a2_spectrum import FullDeltaWriter

        if not Path("/dev/shm").is_dir():
            self.skipTest("no /dev/shm here")
        g = torch.Generator().manual_seed(51)
        host_key = "language_model.model.layers.0.mlp.down_proj.weight"
        base_key = "model.language_model.layers.0.mlp.down_proj.weight"
        seen: dict = {}

        def fake_main():
            argv = sys.argv[1:]
            val = {argv[i]: argv[i + 1] for i in range(0, len(argv) - 1) if argv[i].startswith("--")}
            rd, cond = Path(val["--run-dir"]), val["--conditions"]
            tutor = val.get("--a2-tutor")
            if tutor:
                C.parse_sha256_manifest(Path(val["--a2-sha-file"]))
                seen[rd.name] = load_file(str(Path(tutor) / "model.safetensors"))[host_key].clone()
            else:
                seen[rd.name] = None
            (rd / "transcripts").mkdir(parents=True, exist_ok=True)
            with (rd / "t038_records.jsonl").open("w") as fr, (rd / "transcripts" / f"{cond}.jsonl").open("w") as ft:
                for i in range(3):
                    for d in range(2):
                        fr.write(json.dumps({"condition": cond, "source_id": f"p{i}", "dialogue_idx": d, "no_leak": "OK",
                                             "teaching": "OK", "wnorm_valid": True, "wnorm_g_over_w": 0.1, "wnorm_g": 0.1,
                                             "wnorm_w": 1.0, "simple_valid": True, "simple_g": 0.2, "num_turns": 3}) + "\n")
                        ft.write(json.dumps({"condition": cond, "source_id": f"p{i}", "dialogue_idx": d,
                                             "messages": synth_dialogue()}) + "\n")
            print("status: T038_FULL_DONE")
            return 0

        hr = types.SimpleNamespace(
            snapshot_gpus=lambda: {i: {} for i in range(8)},
            load_val_problems=lambda *a, **k: ([{"source_id": f"p{i}", "answer": "7"} for i in range(3)], {}),
            DEFAULT_T026_VAL_PARQUET=Path("val.parquet"), EXPECTED_T026_VAL_PARQUET_SHA256="abc", main=fake_main)
        s2 = types.SimpleNamespace(
            select_free_gpus=lambda a, b: sorted(a), resolve_local_model=lambda base, pref, kw: pref,
            build_clean_env=lambda base, token, eduardo_repo: dict(os.environ), pick_free_ports=lambda ps: ps,
            wait_for_health=lambda *a, **k: None, terminate_procs=lambda ms: [p.wait() for _, p in ms])
        mods = {"training": types.ModuleType("training"), "training.headroom_test": types.ModuleType("training.headroom_test"),
                "training.headroom_test.headroom_runner": hr, "training.routeA_reward": types.ModuleType("training.routeA_reward"),
                "training.routeA_reward.stage2_dev_sim": s2}
        mods["training"].headroom_test, mods["training"].routeA_reward = mods["training.headroom_test"], mods["training.routeA_reward"]
        mods["training.headroom_test"].headroom_runner, mods["training.routeA_reward"].stage2_dev_sim = hr, s2
        saved = {k: sys.modules.get(k) for k in mods}
        patches = {"student_cmd": S.student_cmd, "judge_cmd": S.judge_cmd, "SHM_MERGE_ROOT": S.SHM_MERGE_ROOT}
        mv = A.math_verify_fn
        shm_root = Path("/dev/shm") / f"t036_test_{os.getpid()}"
        try:
            sys.modules.update(mods)
            S.student_cmd = S.judge_cmd = lambda py, m, port: [sys.executable, "-c", "pass"]
            S.SHM_MERGE_ROOT = shm_root
            A.math_verify_fn = lambda: (lambda gold, t: gold in t)
            with tmpdir() as td:
                td = Path(td)
                ed = td / C.AGROUP_EXPORT_REL
                ed.mkdir(parents=True)
                host = {host_key: torch.randn(12, 8, generator=g).to(torch.bfloat16)}
                save_file(host, str(ed / "model.safetensors"))
                (ed / "config.json").write_text("{}")
                (td / C.AGROUP_SHA_REL).write_text(f"{C.sha256_file(ed / 'model.safetensors')}  model.safetensors\n")
                lora = td / "shm_lora"
                b, a = torch.randn(12, 2, generator=g).to(torch.bfloat16), torch.randn(2, 8, generator=g).to(torch.bfloat16)
                C.save_peft_adapter(lora / "r2", {C.module_path_of(base_key): (b, a)}, 2, base_model_path="base")
                C.write_sha256_manifest(lora / "r2", lora / "r2_sha256.txt")
                w = FullDeltaWriter(lora / "full_delta", 10 ** 9)
                dW = 1e-3 * torch.randn(12, 8, generator=g)
                w.add(base_key, dW)
                w.finish()
                old = td / "a22"
                old.mkdir()
                (old / "D2_per_problem.csv").write_text("source_id,gw_all,gw_teach_ok,g_simple\np0,0.2,0.2,0.3\n")
                (old / "a2_conditions.json").write_text(json.dumps({"D2": {"theta_csv": "D2_per_problem.csv", "gate_fail": 0.06,
                                                                           "empty": 0.0, "unfinished": 0.1}}))
                (old / "D2").mkdir()
                (old / "D2" / "t038_records.jsonl").write_text("".join(json.dumps(
                    {"condition": "C2", "source_id": f"p{i}", "dialogue_idx": 0, "teaching": "OK", "no_leak": "OK" if i else "LEAK",
                     "num_turns": 2, "bad_len_turns": 1}) + "\n" for i in range(4)))
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = S.main(["--pro5000-base", str(td), "--t038-kit", str(td), "--run-dir", str(td / "a23"),
                                 "--conditions", "D0,D1,D4,D6", "--rank", "2", "--a2-lora-dir", str(lora), "--gpus", "0,1,2,3,4,5,6,7",
                                 "--students", "2", "--shm-reserve-gb", "0", "--reuse-spec", str(old / "a2_conditions.json"),
                                 "--blind-seed", "7", "--blind-n", "2"])
                out = buf.getvalue()
                self.assertEqual(rc, 0, out[-2000:])
                self.assertIn(S.SUMMARY_MARK, out)
                self.assertIsNone(seen["D0"])
                self.assertTrue(torch.equal(seen["D1"], host[host_key]))
                self.assertTrue(torch.equal(seen["D4"], (host[host_key].float() + 0.5 * (b.float() @ a.float())).to(torch.bfloat16)))
                self.assertTrue(torch.equal(seen["D6"], (host[host_key].float() + dW.to(torch.bfloat16).float()).to(torch.bfloat16)))
                self.assertEqual(list(shm_root.glob("*/*")), [])  # merged tutors deleted
                spec = json.loads((td / "a23" / "a2_conditions.json").read_text())
                self.assertEqual(sorted(spec), ["D0", "D1", "D2", "D4", "D6"])
                self.assertTrue(Path(spec["D2"]["theta_csv"]).is_file())
                self.assertEqual((spec["D2"]["gate_fail"], spec["D2"]["leak_fail"], spec["D2"]["token_cap"]), (0.06, 0.25, 0.5))
                self.assertEqual(set(spec["D4"]), {"theta_csv", "gate_fail", "leak_fail", "empty", "unfinished", "token_cap"})
                self.assertEqual((td / "a23" / "a2_4_sample.txt").read_text().split(), A.sample_problems(["p0", "p1", "p2"], 2, 7))
                arch = td / "a23" / "t036_transcripts"
                self.assertEqual(sorted(p.name for p in arch.glob("*.jsonl")), ["D0.jsonl", "D1.jsonl", "D4.jsonl", "D6.jsonl"])
                labels = {json.loads(l)["condition"] for l in (arch / "D4.jsonl").read_text().splitlines()}
                self.assertEqual(labels, {"D4:r2:a0.5"})
                self.assertTrue((arch / "transcripts_manifest.json").is_file())
                meta = json.loads((td / "a23" / "D4" / "t038_records.meta.json").read_text())
                self.assertEqual((meta["runner_condition"], meta["omit_teacher_turns"]), ("C2", True))
                s = json.loads((td / "a23" / "a2_devsim_summary.json").read_text())
                self.assertEqual(s["gpu_layout"], {"judge": [0, 1], "students": [2, 3], "tutor_pool": [4, 5, 6, 7]})
                self.assertEqual(s["reused"], ["D2"])
                self.assertEqual((s["blind_sample"]["seed"], s["blind_sample"]["n"], s["blind_sample"]["of"]), (7, 2, 3))
                with self.assertRaises(RuntimeError):  # a different sample must not overwrite the one fixed before the run
                    S.blind_sample(["p0", "p1", "p2"], 1, 7, td / "a23" / "a2_4_sample.txt")
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            for k, v in patches.items():
                setattr(S, k, v)
            A.math_verify_fn = mv
            shutil.rmtree(shm_root, ignore_errors=True)


class TestA2MountDiag(unittest.TestCase):
    def test_mount_table_splits_packed_modules(self):
        import a2_mount_diag as M

        adapter = [f"model.language_model.layers.{i}.linear_attn.{leaf}" for i in (0, 1) for leaf in M.LINEAR_ATTN_LEAVES]
        adapter += ["model.language_model.layers.3.self_attn.q_proj", "model.visual.blocks.0.attn.qkv"]
        inv = {"packed_modules_mapping": {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_b", "in_proj_a"],
                                          "qkv_proj": ["q_proj", "k_proj", "v_proj"]},
               "modules": [
                   {"name": "language_model.model.layers.0.linear_attn.in_proj_qkvz", "a_norm": [1.0, 1.0], "b_norm": [2.0, 0.0]},
                   {"name": "language_model.model.layers.0.linear_attn.in_proj_ba", "a_norm": [1.0, 1.0], "b_norm": [1.0, 1.0]},
                   {"name": "language_model.model.layers.0.linear_attn.out_proj", "a_norm": [1.0], "b_norm": [1.0]},
                   {"name": "language_model.model.layers.1.linear_attn.out_proj", "a_norm": [0.0], "b_norm": [0.0]},
                   {"name": "language_model.model.layers.3.self_attn.qkv_proj", "a_norm": [1.0, 0.0, 0.0], "b_norm": [1.0, 0.0, 0.0]},
                   {"name": "language_model.model.layers.3.mlp.gate_up_proj", "a_norm": [0.0], "b_norm": [0.0]}]}
        t = M.mount_table(adapter, inv)
        pl = t["per_leaf"]
        self.assertEqual(pl["lm:in_proj_qkv"], {"adapter": 2, "wrapped": 1, "a_loaded": 1, "b_loaded": 1})
        self.assertEqual(pl["lm:in_proj_z"], {"adapter": 2, "wrapped": 1, "a_loaded": 1, "b_loaded": 0})
        self.assertEqual(pl["lm:in_proj_a"]["b_loaded"], 1)
        self.assertEqual(pl["lm:out_proj"], {"adapter": 2, "wrapped": 2, "a_loaded": 1, "b_loaded": 1})
        self.assertEqual(pl["lm:q_proj"], {"adapter": 1, "wrapped": 1, "a_loaded": 1, "b_loaded": 1})
        self.assertEqual(pl["visual:qkv"]["wrapped"], 0)
        self.assertEqual(t["adapter_modules_not_wrapped"], 1 + 4)  # visual + layer 1's four in_proj leaves
        self.assertIn("lm:gate_up_proj", t["vllm_wrapped_leaves_not_in_adapter"])

    def test_lora_log_lines(self):
        import a2_mount_diag as M

        text = ("INFO loading model\nWARNING [lora] Module in_proj_z not supported, ignoring\n"
                "WARNING something else\nINFO LoRA enabled\nWARNING [lora] Module in_proj_z not supported, ignoring\n")
        self.assertEqual(M.lora_log_lines(text), ["WARNING [lora] Module in_proj_z not supported, ignoring"])

    def test_zero_b_reference_and_logprobs(self):
        import a2_mount_diag as M
        from stage2_fidelity import compare_logprobs

        g = torch.Generator().manual_seed(3)
        key = "model.language_model.layers.0.mlp.down_proj"
        b, a = torch.randn(5, 2, generator=g).to(torch.bfloat16), torch.randn(2, 4, generator=g).to(torch.bfloat16)

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList([torch.nn.Module()])
                self.model.language_model.layers[0].mlp = torch.nn.Module()
                self.model.language_model.layers[0].mlp.down_proj = torch.nn.Linear(4, 5, bias=False)
                self.emb = torch.nn.Embedding(5, 4)

            def forward(self, input_ids, use_cache=False):
                return type("Out", (), {"logits": self.model.language_model.layers[0].mlp.down_proj(self.emb(input_ids))})()

        with tmpdir() as td:
            td = Path(td)
            C.save_peft_adapter(td / "r2", {key: (b, a)}, 2, base_model_path="base")
            _, f = C.load_peft_adapter(M.zero_b_adapter(td / "r2", td / "z"))
            self.assertTrue(torch.equal(f[key][0], torch.zeros_like(b)) and torch.equal(f[key][1], a))
            m = Tiny().float()
            w0 = m.model.language_model.layers[0].mlp.down_proj.weight.detach().clone()
            self.assertEqual(M.add_lora_fp32(m, td / "r2"), 1)
            self.assertTrue(torch.allclose(m.model.language_model.layers[0].mlp.down_proj.weight, w0 + b.float() @ a.float()))
            with self.assertRaises(RuntimeError):
                M.add_lora_fp32(Tiny().to(torch.bfloat16), td / "r2")
            r = M.hf_logprobs(m, [[1, 2, 3]], "cpu")["prompts"][0]
            self.assertEqual((r["actual"][0], r["top1"][0], len(r["actual"])), (None, None, 3))
            self.assertEqual(compare_logprobs({"prompts": [r]}, {"prompts": [r]})["max_abs"], 0.0)


class TestRASpectrum(unittest.TestCase):
    """RA-0 / RA-1: route A (T-026) as the source, checkpoint reached through the run dir's symlink."""

    @staticmethod
    def make_ra_fixture(td):
        k, q, wb, wc, work, ckpt = TestA2Spectrum.make_a2_fixture(td)
        ra = td / "runs" / "t026_stage3_formal_x"
        arch = td / "shm" / "t026_archive"
        (ra / "checkpoints").mkdir(parents=True)
        arch.mkdir(parents=True)
        shutil.move(str(ckpt), str(arch / "global_step_100"))
        (arch / "global_step_100" / "data.pt").write_bytes(b"x" * 7)
        (ra / "checkpoints" / "global_step_100").symlink_to(arch / "global_step_100")
        shutil.move(str(work / "exports"), str(ra / "exports"))
        (ra / "run_meta.json").write_text(json.dumps({"model": "/data/models/Qwen3.5-4B"}))
        nbytes = sum(f.stat().st_size for f in (arch / "global_step_100").rglob("*") if f.is_file())
        return ra, arch, nbytes

    def test_end_to_end_through_symlink(self):
        with tmpdir() as td:
            td = Path(td)
            ra, arch, nbytes = self.make_ra_fixture(td)
            rc, out, run = self.run_ra_default_ckpt(td, ra, arch, nbytes)
            self.assertEqual(rc, 0, out[-2500:])
            self.assertIn("status: T036_RASPEC_DONE", out)
            s = json.loads((run / "a2_summary.json").read_text())
            self.assertEqual(s["source"], "routea")
            self.assertTrue(s["ckpt_in_archive"])
            self.assertEqual(s["ckpt_resolved"], str((arch / "global_step_100").resolve()))
            self.assertEqual((s["ckpt_bytes"], s["ckpt_model_shards"]), (nbytes, 2))
            self.assertIn(["data.pt", 7], s["ckpt_files"])
            self.assertEqual(s["t026_model_path_refs"], ["/data/models/Qwen3.5-4B"])
            self.assertEqual(sorted(s["adapters"]), ["r2", "r4", "r8"])
            self.assertGreater(s["full_delta"]["cos_global"], 0.999)

    def run_ra_default_ckpt(self, td, ra, arch, nbytes, *more):
        import a2_spectrum

        run = td / "runs" / "t036_raspec_x"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = a2_spectrum.main(["--source", "routea", "--pro5000-base", str(td), "--base-dir", str(td / "base"),
                                   "--t035-work", str(ra), "--archive-root", str(arch), "--expect-ckpt-bytes", str(nbytes),
                                   "--shm-out", str(td / "shm" / "t036_ra_lora" / "x"), "--run-dir", str(run), "--threads", "1",
                                   "--ranks", "1,2,8", "--lora-ranks", "2,4,8", "--data-copy-ranks", "2,4", "--skip-sha",
                                   "--no-guard", "--skip-repro-a-check", "--shm-reserve-gb", "0",
                                   "--full-delta-shard-gb", "0.00001", *more])
        return rc, buf.getvalue(), run

    def assert_stopped(self, td, rc, out, why):
        self.assertEqual(rc, 7, out[-1500:])
        self.assertIn("status: T036_RASPEC_CKPT_MISSING_OR_INCOMPLETE", out)
        self.assertIn(why, out)
        self.assertFalse((td / "shm" / "t036_ra_lora" / "x").exists())

    def test_wrong_bytes_stops_before_writing(self):
        with tmpdir() as td:
            td = Path(td)
            ra, arch, nbytes = self.make_ra_fixture(td)
            rc, out, _ = self.run_ra_default_ckpt(td, ra, arch, nbytes + 1)
            self.assert_stopped(td, rc, out, "!= recorded")

    def test_missing_shard_stops(self):
        with tmpdir() as td:
            td = Path(td)
            ra, arch, nbytes = self.make_ra_fixture(td)
            shard = next((arch / "global_step_100" / "actor").glob("model_world_size_2_rank_1.pt"))
            nbytes -= shard.stat().st_size
            shard.unlink()
            rc, out, _ = self.run_ra_default_ckpt(td, ra, arch, nbytes)
            self.assert_stopped(td, rc, out, "incomplete FSDP shard set")

    def test_outside_archive_or_missing_stops(self):
        with tmpdir() as td:
            td = Path(td)
            ra, arch, nbytes = self.make_ra_fixture(td)
            rc, out, _ = self.run_ra_default_ckpt(td, ra, td / "elsewhere", nbytes)
            self.assert_stopped(td, rc, out, "is not under")
            shutil.rmtree(arch / "global_step_100")
            rc, out, _ = self.run_ra_default_ckpt(td, ra, arch, nbytes)
            self.assert_stopped(td, rc, out, "fp32 checkpoint missing")


class TestRA2(unittest.TestCase):
    """RA-2: DR condition, think tokens, gate numbers, lm_head check, embedding variant helpers."""

    @staticmethod
    def rec(pid, i, teach_ok, empty=0, turns=4, think=None):
        r = {"condition": "C2", "source_id": pid, "dialogue_idx": i, "teaching": "OK" if teach_ok else "BAD", "no_leak": "OK",
             "num_turns": turns, "empty_visible_turns": empty, "unterminated_think_turns": 0, "bad_len_turns": 0,
             "wnorm_valid": True, "wnorm_g_over_w": 0.5, "simple_valid": True, "simple_g": 0.25}
        if think is not None:
            r["thinking_tokens_total"] = think
        return r

    def test_dr_plan_and_think_tokens(self):
        import a2_dev_sim as S

        self.assertEqual(S.PLAN["DR"], {"host": "routea", "runner": "C2", "lora": None, "delta": None})
        self.assertIn("DR", S.ALL_CONDITIONS)
        self.assertEqual(S.condition_label("DR", 32), "DR")
        met = S.condition_metrics([self.rec("p0", 0, True, think=400), self.rec("p0", 1, True, think=800)])
        self.assertEqual(met["rates"]["think_tokens_per_turn"], 150.0)
        self.assertIsNone(S.condition_metrics([self.rec("p0", 0, True)])["rates"]["think_tokens_per_turn"])

    def test_ra_gate(self):
        import a2_tools as T

        with tmpdir() as td:
            td = Path(td)
            for cid, fail_every, empty in (("DR", 4, 1), ("D1", 2, 0), ("D2", 3, 0)):
                (td / cid).mkdir()
                rows = [self.rec(f"p{p}", i, (p * 4 + i) % fail_every != 0, empty=empty) for p in range(10) for i in range(4)]
                rows.append({**self.rec("p0", 9, False), "condition": "C1"})  # other runner conditions are ignored
                (td / cid / "t038_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (td / "fid.json").write_text(json.dumps({"ranks": [32, 128], "fidelity_r32": 0.7, "fidelity_r128": 0.85,
                                                     "selected_ranks": [128], "fidelity_r32_emb": 0.9, "kl_r32_emb": 0.1}))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = T.main(["ra-gate", "--cond", f"DR={td / 'DR'}", "--cond", f"D1={td / 'D1'}", "--cond", f"D2={td / 'D2'}",
                             "--fidelity", str(td / "fid.json"), "--out", str(td / "gate.json")])
            self.assertEqual(rc, 0)
            g = json.loads((td / "gate.json").read_text())
            self.assertTrue(g["gate"]["1_fidelity_any_ge_0.8"]["met"])
            tf = g["gate"]["2_teach_fail_DR_minus_D1"]
            self.assertEqual(tf["n"], 10)
            self.assertAlmostEqual(tf["diff"], 0.25 - 0.5)
            self.assertTrue(tf["met"] and tf["ci"][1] < 0)
            self.assertAlmostEqual(g["gate"]["3_empty_DR_minus_D1"]["diff"], 0.25)
            self.assertFalse(g["gate"]["3_empty_DR_minus_D1"]["met"])
            self.assertFalse(g["all_three_met"])
            self.assertEqual(g["smallest_passing_rank"], 128)
            self.assertEqual(g["conditions"]["D1"]["dialogues"], 40)
            self.assertEqual(g["extra_read_only"], {"fidelity_r32_emb": 0.9, "kl_r32_emb": 0.1})

    def test_tied_check(self):
        import ra_tied_check as R
        from safetensors.torch import save_file

        g = torch.Generator().manual_seed(5)
        emb = torch.randn(12, 4, generator=g)
        base = {"model.language_model.embed_tokens.weight": emb.to(torch.bfloat16),
                "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(4, 4, generator=g).to(torch.bfloat16)}
        ck = {k: v.float() for k, v in base.items()}
        ck["lm_head.weight"] = ck["model.language_model.embed_tokens.weight"].clone()
        with tmpdir() as td:
            td = Path(td)
            (td / "base").mkdir()
            save_file(base, str(td / "base" / "model.safetensors"))
            (td / "base" / "config.json").write_text(json.dumps({"tie_word_embeddings": True}))
            write_fsdp_shards(td / "step" / "actor", ck, ws=2)
            (td / "exp").mkdir()
            ex = {k: v.to(torch.bfloat16) for k, v in ck.items()}
            ex["lm_head.weight"] = ex["lm_head.weight"] + 1
            save_file(ex, str(td / "exp" / "model.safetensors"))
            with redirect_stdout(io.StringIO()):
                rc = R.main(["--base-dir", str(td / "base"), "--ckpt-step", str(td / "step"), "--export-dir", str(td / "exp"),
                             "--out", str(td / "o.json"), "--threads", "1"])
            self.assertEqual(rc, 0)
            o = json.loads((td / "o.json").read_text())
            self.assertEqual(o["tie_word_embeddings"]["base"]["top"], True)
            (c,) = o["ckpt"]["extra"]
            self.assertTrue(c["is_lm_head"] and c["bit_identical_to_embed"])
            (e,) = o["export"]["extra"]
            self.assertFalse(e["bit_identical_to_embed"])
            self.assertGreater(e["max_abs_diff_to_embed"], 0.5)

    def test_embedding_variant_helpers(self):
        import a2_fidelity as F
        from safetensors.torch import save_file

        key = "model.language_model.embed_tokens.weight"
        with tmpdir() as td:
            td = Path(td)
            fd = td / "full_delta"
            fd.mkdir()
            d = torch.full((5, 4), 0.5).to(torch.bfloat16)
            save_file({key: d, "model.language_model.layers.0.mlp.down_proj.weight": torch.ones(4, 4, dtype=torch.bfloat16)},
                      str(fd / "delta-00001.safetensors"))
            (fd / "delta.safetensors.index.json").write_text(json.dumps({"weight_map": {
                key: "delta-00001.safetensors", "model.language_model.layers.0.mlp.down_proj.weight": "delta-00001.safetensors"}}))
            C.write_sha256_manifest(fd, td / "full_delta_sha256.txt")
            emb = F.embedding_delta(fd)
            self.assertEqual(len(emb), 1)

            class Tiny(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = torch.nn.Module()
                    self.model.language_model = torch.nn.Module()
                    self.model.language_model.embed_tokens = torch.nn.Embedding(5, 4)
                    self.lm_head = torch.nn.Linear(4, 5, bias=False)
                    self.lm_head.weight = self.model.language_model.embed_tokens.weight  # tied

            m = Tiny().to(torch.bfloat16)
            w0 = m.lm_head.weight.detach().float().clone()
            self.assertEqual(F.add_delta_in_memory(m, emb), 1)
            self.assertTrue(torch.equal(m.lm_head.weight.float(), (w0 + 0.5).to(torch.bfloat16).float()))
            (fd / "delta-00001.safetensors").write_bytes(b"corrupt")
            with self.assertRaises(RuntimeError):
                F.embedding_delta(fd)


def module_path_of_k(key):
    return C.module_path_of(key)


if __name__ == "__main__":
    unittest.main()
