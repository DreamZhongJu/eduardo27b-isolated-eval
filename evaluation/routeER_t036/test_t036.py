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


def module_path_of_k(key):
    return C.module_path_of(key)


if __name__ == "__main__":
    unittest.main()
