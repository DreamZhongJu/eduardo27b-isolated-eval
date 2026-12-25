"""T-081 kit v10 (Inbox #16 / Stage 1 Review Condition 1) unit tests.

Verifies ONLY the two Condition 1 engineering fixes:
  1. Formal mode (and smoke mode) per-step loss persistent JSONL + history recording.
  2. Pre-launch existing-artifact protection in run_stage2_train.sh (smoke: 8 paths;
     full: 10 paths including both merged dirs) and defense-in-depth in train_r2_27b.py
     (run_r2_sft & run_r2_merge), while preserving both explicit exceptions:
       - Exception 1: shared stage2_sft_data/ is NOT blocked.
       - Exception 2: in-run best-adapter replacement across epochs still works.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock

from training.t081_rft_r2 import train_r2_27b

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


class _FakeTensor:
    def __init__(self, val: Any) -> None:
        self._val = val

    def item(self) -> Any:
        if isinstance(self._val, list):
            return self._val[0]
        return self._val

    def __getitem__(self, idx: int) -> "_FakeTensor":
        return _FakeTensor(self._val[idx])

    def __mul__(self, other: float) -> "_FakeTensor":
        return _FakeTensor(float(self._val) * float(other))

    def backward(self) -> None:
        return None

    def to(self, _dtype: Any) -> "_FakeTensor":
        return self


class _FakeParam:
    def __init__(self, n: int = 4) -> None:
        self.data = _FakeTensor(0.0)
        self.requires_grad = True
        self._n = n

    def numel(self) -> int:
        return self._n


class _FakeModel:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(use_cache=True)
        self._params = [("lora_A.weight", _FakeParam(8)), ("base.weight", _FakeParam(16))]
        self.training = True

    def parameters(self):
        return [p for _, p in self._params]

    def named_parameters(self):
        return list(self._params)

    def eval(self) -> None:
        self.training = False

    def train(self) -> None:
        self.training = True

    def clip_grad_norm_(self, _max_norm: float) -> _FakeTensor:
        return _FakeTensor(0.42)


class _FakeOptimizer:
    def __init__(self, params, lr=2e-5, **_kwargs) -> None:
        self.param_groups = [{"params": list(params), "lr": lr}]
        self.steps = 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        return None

    def step(self) -> None:
        self.steps += 1


class _FakeNoGrad:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False


def _install_fake_ml_modules() -> dict[str, types.ModuleType]:
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float32 = "fp32"
    fake_torch.float64 = "fp64"
    fake_torch.device = lambda s: s
    fake_torch.manual_seed = lambda _seed: None
    fake_torch.no_grad = lambda: _FakeNoGrad()
    fake_torch.tensor = lambda v, **_kw: _FakeTensor(v)
    fake_torch.cuda = types.SimpleNamespace(
        set_device=lambda _r: None,
        reset_peak_memory_stats=lambda _d: None,
        max_memory_allocated=lambda: 1024,
        max_memory_reserved=lambda: 2048,
    )
    fake_torch.backends = types.SimpleNamespace(
        cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
        cudnn=types.SimpleNamespace(allow_tf32=True),
    )
    fake_torch.optim = types.SimpleNamespace(AdamW=_FakeOptimizer)

    fake_dist = types.ModuleType("torch.distributed")
    fake_dist._inited = False
    fake_dist.ReduceOp = types.SimpleNamespace(SUM="SUM", MAX="MAX")
    fake_dist.is_initialized = lambda: fake_dist._inited
    fake_dist.init_process_group = lambda **_kw: setattr(fake_dist, "_inited", True)
    fake_dist.destroy_process_group = lambda: setattr(fake_dist, "_inited", False)
    fake_dist.get_rank = lambda: 0
    fake_dist.get_world_size = lambda: 1
    fake_dist.all_reduce = lambda _buf, op=None: None
    fake_dist.barrier = lambda: None

    fake_fsdp = types.ModuleType("torch.distributed.fsdp")
    fake_fsdp.FullyShardedDataParallel = lambda model, **_kw: model
    fake_fsdp.MixedPrecision = lambda **_kw: object()
    fake_fsdp.ShardingStrategy = types.SimpleNamespace(FULL_SHARD="FULL_SHARD")

    fake_torch.distributed = fake_dist
    fake_dist.fsdp = fake_fsdp

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **_kw: types.SimpleNamespace(**_kw)
    fake_peft.get_peft_model = lambda model, _cfg: model

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 1

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *_a, **_kw: _FakeTokenizer()
    )

    return {
        "torch": fake_torch,
        "torch.distributed": fake_dist,
        "torch.distributed.fsdp": fake_fsdp,
        "peft": fake_peft,
        "transformers": fake_tf,
    }


def _make_train_args(
    *,
    arm: str,
    train_jsonl: Path,
    val_jsonl: Path,
    best_adapter_dir: Path,
    history_json: Path,
    step_log_jsonl: Path,
    smoke: bool,
    epochs: int = 3,
    per_epoch_step_caps: str = "",
) -> argparse.Namespace:
    return argparse.Namespace(
        arm=arm,
        base_model="/fake/a7_merged",
        train_jsonl=str(train_jsonl),
        val_jsonl=str(val_jsonl),
        best_adapter_dir=str(best_adapter_dir),
        history_json=str(history_json),
        step_log_jsonl=str(step_log_jsonl),
        work_root="/dev/shm/zhujie_a_group/t081_work",
        step_plan_length_key="n_total_tokens",
        per_epoch_step_caps=per_epoch_step_caps,
        smoke=smoke,
        epochs=epochs,
        lr=2e-5,
        weight_decay=0.0,
        warmup_ratio=0.10,
        global_batch_size=2,
        max_tokens_per_micro=9216,
        max_micro_bs=2,
        max_seq_len=14080,
        lora_r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        failfast_max_loss=10.0,
        failfast_max_grad_norm=100.0,
        seed=42,
    )


class TestKitV10Condition1(unittest.TestCase):
    def test_step_log_helpers_and_smoke_isolation(self) -> None:
        self.assertEqual(
            train_r2_27b.default_step_log_path(Path("/x/r2_sel_train_history.json")),
            Path("/x/r2_sel_train_steps.jsonl"),
        )
        self.assertEqual(
            train_r2_27b.default_step_log_path(Path("/x/r2_rand_smoke_history.json")),
            Path("/x/r2_rand_smoke_steps.jsonl"),
        )
        self.assertEqual(
            train_r2_27b.default_step_log_path(Path("/x/custom.json")),
            Path("/x/custom_steps.jsonl"),
        )
        with self.assertRaises(ValueError):
            train_r2_27b.assert_smoke_output_isolated(
                Path("/tmp/stage2_smoke/r2_sel_smoke_adapter"),
                Path("/tmp/stage2_smoke/r2_sel_smoke_history.json"),
                Path("/tmp/stage2_train/r2_sel_train_steps.jsonl"),
            )
        train_r2_27b.assert_smoke_output_isolated(
            Path("/tmp/stage2_smoke/r2_sel_smoke_adapter"),
            Path("/tmp/stage2_smoke/r2_sel_smoke_history.json"),
            Path("/tmp/stage2_smoke/r2_sel_smoke_steps.jsonl"),
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sub" / "steps.jsonl"
            train_r2_27b.append_step_log_jsonl(p, {"step": 1, "loss": 1.25})
            train_r2_27b.append_step_log_jsonl(p, {"step": 2, "loss": 1.10})
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(rows, [{"loss": 1.25, "step": 1}, {"loss": 1.1, "step": 2}])
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)

    def test_formal_run_r2_sft_persists_every_step_and_allows_in_run_best_update(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_p = root / "r2_sel_train.jsonl"
            va_p = root / "r2_sel_val.jsonl"
            rows = [
                {
                    "prompt_text": f"p{i}",
                    "completion_text": f"c{i}",
                    "n_total_tokens": 200,
                    "n_prompt_tokens": 100,
                    "n_supervised_tokens": 100,
                }
                for i in range(8)
            ]
            tr_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            va_p.write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n", encoding="utf-8")

            ad_dir = root / "stage2_train" / "r2_sel_best_adapter"
            hist_p = root / "stage2_train" / "r2_sel_train_history.json"
            step_p = root / "stage2_train" / "r2_sel_train_steps.jsonl"
            args = _make_train_args(
                arm="R2-sel",
                train_jsonl=tr_p,
                val_jsonl=va_p,
                best_adapter_dir=ad_dir,
                history_json=hist_p,
                step_log_jsonl=step_p,
                smoke=False,
                epochs=3,
                per_epoch_step_caps="4,4,4",
            )

            # Sequence of CE sums:
            # val0: 2.0/1.0 -> 2.00; ep1 train 4 steps; ep1 val: 1.50 (BEST #1);
            # ep2 train 4 steps; ep2 val: 1.10 (BEST #2 -> updates best_adapter_dir in-run!);
            # ep3 train 4 steps; ep3 val: 1.30 (worse -> keeps ep2 adapter).
            val_losses = iter([2.0, 1.5, 1.1, 1.3])
            train_step_idx = {"n": 0}
            save_versions: list[int] = []

            def _fake_ce(model, _inp, _lbl, _msk, real_mask=None):
                if not model.training:
                    v = next(val_losses)
                    return _FakeTensor(v * 10.0), 10
                train_step_idx["n"] += 1
                loss_val = 2.0 - 0.05 * train_step_idx["n"]
                return _FakeTensor(loss_val * 10.0), 10

            def _fake_save(_model, *, adapter_dir: Path, rank: int) -> int:
                # Mirrors T-053 _save_fsdp_lora_adapter atomic replace via .saving_tmp
                ver = len(save_versions) + 1
                save_versions.append(ver)
                tmp_dir = train_r2_27b.adapter_saving_tmp_dir(adapter_dir)
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir)
                tmp_dir.mkdir(parents=True, exist_ok=True)
                (tmp_dir / "adapter_model.safetensors").write_text(f"ver={ver}\n", encoding="utf-8")
                if adapter_dir.exists():
                    shutil.rmtree(adapter_dir)
                tmp_dir.rename(adapter_dir)
                return 2048 + ver

            fake_mods = _install_fake_ml_modules()
            with mock.patch.dict(sys.modules, fake_mods), \
                mock.patch.object(train_r2_27b, "build_input_and_labels", side_effect=lambda _t, _p, _c: ([1, 2, 3, 4], [-100, -100, 3, 4])), \
                mock.patch.object(train_r2_27b, "verify_supervision_masks", return_value={"n_prompt_leak": 0, "n_target_masked": 0}), \
                mock.patch.object(train_r2_27b, "_load_27b_model", return_value=_FakeModel()), \
                mock.patch.object(train_r2_27b, "select_lm_lora_target_modules", return_value=["q_proj"]), \
                mock.patch.object(train_r2_27b, "_decoder_layer_classes", return_value=set()), \
                mock.patch.object(train_r2_27b, "_make_fsdp_lora_wrap_policy", return_value=None), \
                mock.patch.object(train_r2_27b, "_collate_padded", return_value=(None, None, None)), \
                mock.patch.object(train_r2_27b, "_compute_batch_fp32_ce_sum_and_count", side_effect=_fake_ce), \
                mock.patch.object(train_r2_27b, "_save_fsdp_lora_adapter", side_effect=_fake_save):
                rc = train_r2_27b.run_r2_sft(args)
                self.assertEqual(rc, 0)

                # 1) Every single formal step (1..12) persisted in step_log_jsonl AND history["step_losses"]
                self.assertTrue(step_p.is_file())
                step_rows = [json.loads(ln) for ln in step_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(step_rows), 12)
                self.assertEqual([r["step"] for r in step_rows], list(range(1, 13)))
                self.assertEqual([r["epoch"] for r in step_rows], [1] * 4 + [2] * 4 + [3] * 4)
                self.assertEqual([r["epoch_step"] for r in step_rows], [1, 2, 3, 4] * 3)
                for r in step_rows:
                    for key in ("epoch", "epoch_step", "step", "total_opt_steps", "loss", "grad_norm", "lr", "supervised_tokens", "step_seconds"):
                        self.assertIn(key, r)

                hist = json.loads(hist_p.read_text(encoding="utf-8"))
                self.assertEqual(hist["step_log_jsonl"], str(step_p))
                self.assertEqual(hist["step_losses"], step_rows)
                self.assertEqual(hist["smoke_steps"], [])
                self.assertEqual(hist["best_epoch"], 2)

                # 2) Exception 2: in-run best-adapter replacement happened on epoch 2 and stayed on epoch 3
                self.assertEqual(save_versions, [1, 2])
                self.assertEqual((ad_dir / "adapter_model.safetensors").read_text(encoding="utf-8"), "ver=2\n")
                self.assertFalse(train_r2_27b.adapter_saving_tmp_dir(ad_dir).exists())

                # 3) Re-running run_r2_sft directly refuses overwrite and leaves all artifacts intact
                step_before = step_p.read_bytes()
                hist_before = hist_p.read_bytes()
                with self.assertRaises(FileExistsError) as ctx:
                    train_r2_27b.run_r2_sft(args)
                self.assertIn("EXISTING_ARTIFACT_REFUSED_OVERWRITE", str(ctx.exception))
                self.assertEqual(step_p.read_bytes(), step_before)
                self.assertEqual(hist_p.read_bytes(), hist_before)
                self.assertEqual((ad_dir / "adapter_model.safetensors").read_text(encoding="utf-8"), "ver=2\n")

    def test_smoke_run_r2_sft_persists_steps_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tr_p = root / "r2_sel_train.jsonl"
            va_p = root / "r2_sel_val.jsonl"
            rows = [
                {
                    "prompt_text": f"p{i}",
                    "completion_text": f"c{i}",
                    "n_total_tokens": 200,
                    "n_prompt_tokens": 100,
                    "n_supervised_tokens": 100,
                }
                for i in range(6)
            ]
            tr_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            va_p.write_text("\n".join(json.dumps(r) for r in rows[:2]) + "\n", encoding="utf-8")

            ad_dir = root / "stage2_smoke" / "r2_sel_smoke_adapter"
            hist_p = root / "stage2_smoke" / "r2_sel_smoke_history.json"
            step_p = root / "stage2_smoke" / "r2_sel_smoke_steps.jsonl"
            args = _make_train_args(
                arm="R2-sel",
                train_jsonl=tr_p,
                val_jsonl=va_p,
                best_adapter_dir=ad_dir,
                history_json=hist_p,
                step_log_jsonl=step_p,
                smoke=True,
                epochs=3,
                per_epoch_step_caps="3,3,3",
            )

            def _fake_save(_model, *, adapter_dir: Path, rank: int) -> int:
                adapter_dir.mkdir(parents=True, exist_ok=True)
                (adapter_dir / "adapter_model.safetensors").write_text("smoke\n", encoding="utf-8")
                return 1024

            fake_mods = _install_fake_ml_modules()
            with mock.patch.dict(sys.modules, fake_mods), \
                mock.patch.object(train_r2_27b, "build_input_and_labels", side_effect=lambda _t, _p, _c: ([1, 2, 3, 4], [-100, -100, 3, 4])), \
                mock.patch.object(train_r2_27b, "verify_supervision_masks", return_value={"n_prompt_leak": 0, "n_target_masked": 0}), \
                mock.patch.object(train_r2_27b, "_load_27b_model", return_value=_FakeModel()), \
                mock.patch.object(train_r2_27b, "select_lm_lora_target_modules", return_value=["q_proj"]), \
                mock.patch.object(train_r2_27b, "_decoder_layer_classes", return_value=set()), \
                mock.patch.object(train_r2_27b, "_make_fsdp_lora_wrap_policy", return_value=None), \
                mock.patch.object(train_r2_27b, "_collate_padded", return_value=(None, None, None)), \
                mock.patch.object(train_r2_27b, "_compute_batch_fp32_ce_sum_and_count", return_value=(_FakeTensor(12.0), 10)), \
                mock.patch.object(train_r2_27b, "_save_fsdp_lora_adapter", side_effect=_fake_save):
                rc = train_r2_27b.run_r2_sft(args)
                self.assertEqual(rc, 0)
                step_rows = [json.loads(ln) for ln in step_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(step_rows), 2)
                hist = json.loads(hist_p.read_text(encoding="utf-8"))
                self.assertEqual(len(hist["smoke_steps"]), 2)
                self.assertEqual(hist["step_losses"], step_rows)
                self.assertTrue((ad_dir / "SMOKE_ONLY_DO_NOT_USE").is_file())
                with self.assertRaises(FileExistsError):
                    train_r2_27b.run_r2_sft(args)

    def test_run_r2_merge_has_no_rmtree_and_refuses_existing_merged_dir(self) -> None:
        src = inspect.getsource(train_r2_27b)
        self.assertNotIn("rmtree", src)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "shutil")

        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td) / "t081_work"
            work_root.mkdir(parents=True)
            ad_dir = work_root / "run_v1" / "stage2_train" / "r2_sel_best_adapter"
            ad_dir.mkdir(parents=True)
            merged_dir = work_root / "r2_sel_27b_merged"
            merged_dir.mkdir(parents=True)
            sentinel = merged_dir / "existing_sentinel.txt"
            sentinel.write_text("do_not_delete\n", encoding="utf-8")

            args = argparse.Namespace(
                base_model="/fake/a7_merged",
                adapter_dir=str(ad_dir),
                merged_dir=str(merged_dir),
                work_root=str(work_root),
                expected_missing_mtp=0,
                out_json="",
            )
            fake_mods = _install_fake_ml_modules()
            fake_mods["peft"].PeftModel = types.SimpleNamespace(from_pretrained=mock.Mock())
            with mock.patch.dict(sys.modules, fake_mods), \
                mock.patch.object(train_r2_27b, "_load_27b_model") as load_mock:
                with self.assertRaises(FileExistsError) as ctx:
                    train_r2_27b.run_r2_merge(args)
                self.assertIn("EXISTING_ARTIFACT_REFUSED_OVERWRITE", str(ctx.exception))
                load_mock.assert_not_called()
                self.assertTrue(sentinel.is_file())
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "do_not_delete\n")

    def test_stage2_protected_paths_and_run_stage2_train_sh_blocks_every_path(self) -> None:
        script_path = HERE / "run_stage2_train.sh"
        script_text = script_path.read_text(encoding="utf-8")
        # Verify check-clean runs BEFORE [1/5] and BEFORE both torchrun loops, and --step-log-jsonl is passed
        idx_check = script_text.index("train_r2_27b check-clean")
        idx_step1 = script_text.index("=== [1/5]")
        idx_step4 = script_text.index("=== [4/5]")
        self.assertLess(idx_check, idx_step1)
        self.assertLess(idx_step1, idx_step4)
        self.assertIn('--step-log-jsonl "${OUT_DIR}/${TAG}_smoke_steps.jsonl"', script_text)
        self.assertIn('--step-log-jsonl "${OUT_DIR}/${TAG}_train_steps.jsonl"', script_text)

        # Verify exact path counts and Exception 1 (stage2_sft_data excluded, cross-mode isolated)
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "t081_work"
            run_dir = work / "run_v1"
            smoke_paths = train_r2_27b.stage2_protected_paths("smoke", run_dir=run_dir, work_root=work)
            full_paths = train_r2_27b.stage2_protected_paths("full", run_dir=run_dir, work_root=work)
            self.assertEqual(len(smoke_paths), 8)
            self.assertEqual(len(full_paths), 10)
            for p in smoke_paths + full_paths:
                self.assertNotIn("stage2_sft_data", str(p))

            # Exception 1: existing stage2_sft_data + all smoke artifacts must NOT block full check-clean
            sft_dir = run_dir / "stage2_sft_data"
            sft_dir.mkdir(parents=True)
            (sft_dir / "r2_sel_train.jsonl").write_text("{}\n", encoding="utf-8")
            for p in smoke_paths:
                p.parent.mkdir(parents=True, exist_ok=True)
                if p.suffix in (".json", ".jsonl"):
                    p.write_text("keep\n", encoding="utf-8")
                else:
                    p.mkdir(parents=True, exist_ok=True)
            self.assertEqual(
                train_r2_27b.main(["check-clean", "--mode", "full", "--run-dir", str(run_dir), "--work-root", str(work)]),
                0,
            )

            # Broken symlink on a protected path MUST still be detected and blocked
            broken_tmp = run_dir / "stage2_train" / "r2_rand_best_adapter.saving_tmp"
            broken_tmp.parent.mkdir(parents=True, exist_ok=True)
            os.symlink("/nonexistent/target_path_v10", broken_tmp)
            self.assertEqual(
                train_r2_27b.main(["check-clean", "--mode", "full", "--run-dir", str(run_dir), "--work-root", str(work)]),
                2,
            )

        # Real bash execution of run_stage2_train.sh for EVERY SINGLE protected path in both modes
        env_base = dict(os.environ)
        env_base["PRO5000_PY"] = sys.executable
        env_base["PYTHONPATH"] = str(REPO_ROOT)

        for mode, expected_count in (("smoke", 8), ("full", 10)):
            with tempfile.TemporaryDirectory() as td:
                work = Path(td) / "t081_work"
                run_dir = work / "run_v1"
                paths = train_r2_27b.stage2_protected_paths(mode, run_dir=run_dir, work_root=work)
                self.assertEqual(len(paths), expected_count)

            for idx in range(expected_count):
                with tempfile.TemporaryDirectory() as td:
                    work = Path(td) / "t081_work"
                    run_dir = work / "run_v1"
                    target = train_r2_27b.stage2_protected_paths(mode, run_dir=run_dir, work_root=work)[idx]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    is_file = target.suffix in (".json", ".jsonl")
                    if is_file:
                        target.write_text("sentinel_keep\n", encoding="utf-8")
                    else:
                        target.mkdir(parents=True, exist_ok=True)
                        (target / "keep.txt").write_text("sentinel_keep\n", encoding="utf-8")

                    env = dict(env_base)
                    env["T081_SHM_ROOT"] = td
                    env["T081_WORK_ROOT"] = str(work)
                    res = subprocess.run(
                        ["bash", str(script_path), "--mode", mode, "--run-dir", str(run_dir)],
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    self.assertEqual(
                        res.returncode,
                        2,
                        f"Expected rc=2 for mode={mode} target={target}, got rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
                    )
                    self.assertIn("T081_STAGE2_EXISTING_ARTIFACTS_BLOCKED", res.stdout)
                    self.assertIn(str(target), res.stdout)
                    self.assertNotIn("=== [1/5]", res.stdout)
                    # Verify existing artifact was NOT deleted or overwritten
                    if is_file:
                        self.assertEqual(target.read_text(encoding="utf-8"), "sentinel_keep\n")
                    else:
                        self.assertEqual((target / "keep.txt").read_text(encoding="utf-8"), "sentinel_keep\n")


if __name__ == "__main__":
    unittest.main()
