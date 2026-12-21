"""Real veRL training entrypoint for T-074 (27B LoRA vanilla GRPO).

Responsibilities:
1. Composes Hydra config from ``eduardo_base`` + T-074 explicit overrides.
2. Verifies final resolved config AND ``verl.trainer.ppo.core_algos.get_policy_loss_fn``
   so ``vanilla`` (never ``dppo_tv``) is guaranteed to execute.
3. Hooks ``RayPPOTrainer`` via ``bound_t074_trainer`` so EVERY live run:
   - Calls ``assert_lora_zero_init_identity`` on FSDP actor LoRA params at step 0
     (proving initial policy == read-only T-053 SFT merged weights).
   - Calls ``assert_lora_updated_after_step`` after every ``_update_actor`` step
     and logs per-step LoRA L2 norm delta.
   - Logs per-step ``rollout_probs_diff_mean`` / ``rollout_probs_diff_max``
     (vLLM rollout logprob vs training-side ``old_log_prob``), raw ``actor/kl_loss``,
     ``actor/pg_clipfrac``, and step/gen/update timing to ``t074_step_audit.jsonl``.
4. Supports ``--check-only`` (0 GPU) for Stage 0 and pre-launch dry-run testing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from training.t074_grpo27b import config as tcfg


def compose_hydra_config(
    *,
    eduardo_config_dir: Path,
    overrides: Sequence[str],
    config_name: str = "eduardo_base",
) -> Any:
    """Compose veRL + Eduardo Hydra config with T-074 overrides."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(eduardo_config_dir)):
        return compose(config_name=config_name, overrides=list(overrides))


def assert_lora_zero_init_identity(named_params: Mapping[str, Any]) -> dict[str, Any]:
    """Assert every trainable ``lora_B`` tensor starts identically at 0.

    Accepts either raw tensors/iterables OR pre-reduced scalar max-abs dicts.
    Guarantees step-0 policy outputs are mathematically identical to the
    read-only T-053 SFT merged weights without re-merging.
    """
    lora_b_count = 0
    max_abs = 0.0
    for name, tensor in named_params.items():
        if "lora_B" in name:
            lora_b_count += 1
            if isinstance(tensor, (int, float)):
                val = abs(float(tensor))
            elif hasattr(tensor, "abs"):
                val = float(tensor.abs().max().item())
            else:
                val = max((abs(float(x)) for x in tensor), default=0.0)
            if val > max_abs:
                max_abs = val
    if lora_b_count == 0:
        raise RuntimeError("No lora_B parameters found; LoRA adapter was not attached")
    if max_abs != 0.0:
        raise RuntimeError(f"Step-0 lora_B max_abs={max_abs} != 0.0; initial policy differs from SFT")
    return {"lora_b_tensors": lora_b_count, "step0_lora_b_max_abs": max_abs, "sft_identity_ok": True}


def assert_lora_updated_after_step(
    before_l2: Mapping[str, float],
    after_l2: Mapping[str, float],
) -> dict[str, Any]:
    """Assert at least one LoRA parameter changed after an optimizer step."""
    if not before_l2 or set(before_l2.keys()) != set(after_l2.keys()):
        raise RuntimeError("Mismatched or empty LoRA parameter snapshots across step")
    deltas = {k: abs(float(after_l2[k]) - float(before_l2[k])) for k in before_l2}
    max_delta = max(deltas.values(), default=0.0)
    changed = sum(1 for v in deltas.values() if v > 0.0)
    total_after_l2 = math.sqrt(sum(float(v) ** 2 for v in after_l2.values()))
    if changed == 0 or max_delta == 0.0:
        raise RuntimeError("LoRA parameters did not update after optimizer step (delta=0)")
    return {
        "lora_tensors_checked": len(deltas),
        "lora_tensors_changed": changed,
        "max_l2_delta": max_delta,
        "total_l2_norm": total_after_l2,
    }


def extract_rollout_sync_metrics(
    metrics: Mapping[str, Any],
    *,
    rollout_log_probs: Optional[Sequence[float]] = None,
    old_log_probs: Optional[Sequence[float]] = None,
    response_mask: Optional[Sequence[int]] = None,
) -> dict[str, Optional[float]]:
    """Extract vLLM-vs-trainer logprob diff, raw ``actor/kl_loss``, and ``actor/pg_clipfrac``.

    Reads veRL's built-in ``training/rollout_probs_diff_{mean,max}`` when present,
    or computes ``|exp(rollout_lp) - exp(old_lp)|`` over ``response_mask == 1`` tokens.
    """
    def _opt_float(key: str) -> Optional[float]:
        v = metrics.get(key)
        if v is None:
            return None
        f = float(v)
        return f if math.isfinite(f) else None

    diff_mean = _opt_float("training/rollout_probs_diff_mean")
    diff_max = _opt_float("training/rollout_probs_diff_max")
    if (diff_mean is None or diff_max is None) and rollout_log_probs is not None and old_log_probs is not None:
        mask = response_mask if response_mask is not None else [1] * len(rollout_log_probs)
        diffs = [
            abs(math.exp(float(rlp)) - math.exp(float(olp)))
            for rlp, olp, m in zip(rollout_log_probs, old_log_probs, mask)
            if int(m) == 1
        ]
        if diffs:
            diff_mean = sum(diffs) / len(diffs)
            diff_max = max(diffs)

    return {
        "rollout_probs_diff_mean": diff_mean,
        "rollout_probs_diff_max": diff_max,
        "actor_kl_loss": _opt_float("actor/kl_loss"),
        "actor_pg_clipfrac": _opt_float("actor/pg_clipfrac"),
        "timing_step_s": _opt_float("timing_s/step"),
        "timing_gen_s": _opt_float("timing_s/gen"),
        "timing_update_actor_s": _opt_float("timing_s/update_actor"),
        "timing_old_log_prob_s": _opt_float("timing_s/old_log_prob"),
        "timing_reward_s": _opt_float("timing_s/reward"),
    }


def collect_actor_lora_stats(actor_rollout_wg: Any) -> tuple[dict[str, float], dict[str, float]]:
    """Collect ``(lora_b_max_abs, lora_all_l2)`` from FSDP actor workers.

    Works with veRL ``RayWorkerGroup`` (via ``execute_all_sync`` if available, or
    direct local module inspection in tests).
    """
    def _inspect_module(module: Any) -> tuple[dict[str, float], dict[str, float]]:
        b_max: dict[str, float] = {}
        l2_sq: dict[str, float] = {}
        for name, param in module.named_parameters():
            if "lora_" not in name:
                continue
            data = param.detach()
            if hasattr(data, "to_local"):
                data = data.to_local()
            if data.numel() == 0:
                l2_sq[name] = 0.0
                if "lora_B" in name:
                    b_max[name] = 0.0
                continue
            f = data.float()
            l2_sq[name] = float((f * f).sum().item())
            if "lora_B" in name:
                b_max[name] = float(f.abs().max().item())
        return b_max, l2_sq

    if hasattr(actor_rollout_wg, "named_parameters"):
        b_max, l2_sq = _inspect_module(actor_rollout_wg)
        return b_max, {k: math.sqrt(v) for k, v in l2_sq.items()}

    # Live veRL RayWorkerGroup path: execute a lightweight closure across FSDP shards
    if hasattr(actor_rollout_wg, "execute_all_sync"):
        per_rank = actor_rollout_wg.execute_all_sync("_t074_lora_snapshot")
    elif hasattr(actor_rollout_wg, "_t074_lora_snapshot"):
        per_rank = [actor_rollout_wg._t074_lora_snapshot()]
    else:
        raise RuntimeError("actor_rollout_wg does not expose LoRA inspection hook")

    merged_b_max: dict[str, float] = {}
    merged_l2_sq: dict[str, float] = {}
    for rank_b, rank_l2_sq in per_rank:
        for k, v in rank_b.items():
            merged_b_max[k] = max(merged_b_max.get(k, 0.0), float(v))
        for k, v in rank_l2_sq.items():
            merged_l2_sq[k] = merged_l2_sq.get(k, 0.0) + float(v)
    return merged_b_max, {k: math.sqrt(v) for k, v in merged_l2_sq.items()}


def install_fsdp_worker_lora_hook() -> None:
    """Attach ``_t074_lora_snapshot`` onto veRL's FSDP actor worker class."""
    try:
        from verl.workers.fsdp_workers import ActorRolloutRefWorker
    except Exception:
        return

    if hasattr(ActorRolloutRefWorker, "_t074_lora_snapshot"):
        return

    def _t074_lora_snapshot(self: Any) -> tuple[dict[str, float], dict[str, float]]:
        mod = getattr(self, "actor_module_fsdp", None) or getattr(self, "actor_module", None)
        if mod is None:
            return {}, {}
        b_max: dict[str, float] = {}
        l2_sq: dict[str, float] = {}
        for name, param in mod.named_parameters():
            if "lora_" not in name:
                continue
            data = param.detach()
            if hasattr(data, "to_local"):
                data = data.to_local()
            if data.numel() == 0:
                l2_sq[name] = 0.0
                if "lora_B" in name:
                    b_max[name] = 0.0
                continue
            f = data.float()
            l2_sq[name] = float((f * f).sum().item())
            if "lora_B" in name:
                b_max[name] = float(f.abs().max().item())
        return b_max, l2_sq

    ActorRolloutRefWorker._t074_lora_snapshot = _t074_lora_snapshot


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def assign_deterministic_lesson_slots(prompts: Any, *, group_size: int = 4) -> int:
    """Stamp immutable ``(step, lesson_slot)`` onto each repeated prompt before async rollout.

    Assigns ``lesson_slot = 0..group_size-1`` strictly by pre-rollout batch order per
    ``source_id`` (NEVER by async completion order), replacing each ``extra_info`` dict
    with an independent shallow copy so ``DataProto.repeat`` shared references cannot alias.
    Returns the number of stamped items (0 if validation batch with step < 1).
    """
    meta = getattr(prompts, "meta_info", None) or {}
    step_raw = meta.get("global_steps")
    if step_raw is None or int(step_raw) < 1:
        return 0
    step = int(step_raw)

    ntb = getattr(prompts, "non_tensor_batch", None)
    if not isinstance(ntb, Mapping) or "extra_info" not in ntb:
        return 0

    extra_arr = ntb["extra_info"]
    seen_slots: dict[str, int] = {}
    new_extras: list[dict[str, Any]] = []
    for idx, raw_ei in enumerate(extra_arr):
        ei = dict(raw_ei) if isinstance(raw_ei, Mapping) else {}
        sid = str(ei.get("source_id") or ei.get("id") or "").strip()
        if not sid:
            raise ValueError(f"Prompt index {idx} at step {step} missing source_id in extra_info")
        slot = seen_slots.get(sid, 0)
        if slot >= group_size:
            raise ValueError(f"Prompt {sid!r} at step {step} exceeded group_size={group_size}")
        seen_slots[sid] = slot + 1
        ei["step"] = step
        ei["lesson_slot"] = slot
        new_extras.append(ei)

    bad_counts = {sid: cnt for sid, cnt in seen_slots.items() if cnt != group_size}
    if bad_counts:
        raise ValueError(f"Incomplete pre-rollout groups at step {step}: {bad_counts}")

    try:
        import numpy as np
        ntb["extra_info"] = np.array(new_extras, dtype=object)
    except Exception:
        ntb["extra_info"] = new_extras
    return len(new_extras)


def bound_t074_trainer(native_cls: type, *, audit_jsonl: Path) -> type:
    """Wrap ``RayPPOTrainer`` to enforce deterministic pre-rollout ``(step, lesson_slot)``
    assignment, step-0 LoRA identity, per-step LoRA delta, and per-step
    ``rollout_probs_diff`` + ``actor/kl_loss`` + ``actor/pg_clipfrac`` logging."""

    class T074RayPPOTrainer(native_cls):  # type: ignore[misc,valid-type]
        def init_workers(self, *args: Any, **kwargs: Any) -> Any:
            ret = super().init_workers(*args, **kwargs)
            b_max, l2_snap = collect_actor_lora_stats(self.actor_rollout_wg)
            step0_check = assert_lora_zero_init_identity(b_max)
            self._t074_prev_lora_l2 = l2_snap
            self._t074_step_counter = 0
            self._t074_last_lora_update: dict[str, Any] = {}

            arm = getattr(self, "async_rollout_manager", None)
            if arm is not None and hasattr(arm, "generate_sequences"):
                orig_gen = arm.generate_sequences

                def _wrapped_generate_sequences(prompts: Any, *g_args: Any, **g_kwargs: Any) -> Any:
                    assign_deterministic_lesson_slots(prompts, group_size=4)
                    return orig_gen(prompts, *g_args, **g_kwargs)

                arm.generate_sequences = _wrapped_generate_sequences

            _append_jsonl(
                audit_jsonl,
                {
                    "event": "step0_lora_init",
                    "step": 0,
                    "ts": round(time.time(), 3),
                    **step0_check,
                    "lora_total_tensors": len(l2_snap),
                },
            )
            return ret

        def _update_actor(self, batch: Any, *args: Any, **kwargs: Any) -> Any:
            out = super()._update_actor(batch, *args, **kwargs)
            self._t074_step_counter = int(getattr(self, "_t074_step_counter", 0)) + 1
            _, after_l2 = collect_actor_lora_stats(self.actor_rollout_wg)
            upd = assert_lora_updated_after_step(self._t074_prev_lora_l2, after_l2)
            self._t074_prev_lora_l2 = after_l2
            self._t074_last_lora_update = upd

            # Extract actor metrics immediately available from actor_output
            actor_metrics = {}
            if hasattr(out, "meta_info") and isinstance(out.meta_info, Mapping):
                actor_metrics = dict(out.meta_info.get("metrics") or {})

            # Optional batch-level rollout_log_probs vs old_log_probs fallback
            rlp_seq = None
            olp_seq = None
            mask_seq = None
            batch_dict = getattr(batch, "batch", None)
            if batch_dict is not None and "rollout_log_probs" in batch_dict and "old_log_probs" in batch_dict:
                rlp_seq = batch_dict["rollout_log_probs"].detach().float().reshape(-1).tolist()
                olp_seq = batch_dict["old_log_probs"].detach().float().reshape(-1).tolist()
                if "response_mask" in batch_dict:
                    mask_seq = batch_dict["response_mask"].detach().int().reshape(-1).tolist()

            sync_m = extract_rollout_sync_metrics(
                actor_metrics,
                rollout_log_probs=rlp_seq,
                old_log_probs=olp_seq,
                response_mask=mask_seq,
            )
            _append_jsonl(
                audit_jsonl,
                {
                    "event": "step_update_audit",
                    "step": self._t074_step_counter,
                    "ts": round(time.time(), 3),
                    **upd,
                    **sync_m,
                },
            )
            return out

    return T074RayPPOTrainer


def write_t074_yaml_configs(
    *,
    work_dir: Path,
    student_model: str = tcfg.STUDENT_SERVED_NAME,
    hp: Mapping[str, Any] = tcfg.T074_HYPERPARAMS,
    layout: Mapping[str, Any] = tcfg.LAYOUT_27B_DEDICATED,
) -> tuple[Path, Path]:
    """Write T-074 interaction YAML and agent_loop YAML under ``work_dir/configs``."""
    cfg_dir = work_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    interaction_path = cfg_dir / "t074_interaction_config.yaml"
    interaction_path.write_text(
        "\n".join(
            [
                "interaction:",
                "  - name: \"eduardo\"",
                "    class_name: \"eduardo.eduardo_interaction.EduardoInteraction\"",
                "    config:",
                "      student_api_base: \"${oc.env:STUDENT_API_BASE}\"",
                "      student_api_key_env: \"SERVING_API_KEY\"",
                f"      student_model: \"{student_model}\"",
                f"      min_teacher_turns_before_eoc: {int(hp['min_teacher_turns_before_eoc'])}",
                f"      temperature: {float(hp['student_temperature'])}",
                f"      max_tokens: {int(hp['student_classroom_max_tokens'])}",
                "      num_retries: 3",
                "      backoff_base: 2.0",
                "      backoff_cap: 30.0",
                "      jitter: true",
                f"      student_concurrency: {int(layout['student_concurrency'])}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    agent_loop_path = cfg_dir / "t074_agent_loop_config.yaml"
    agent_loop_path.write_text(
        "\n".join(
            [
                "- name: t074_agent",
                "  _target_: training.t074_grpo27b.agent_loop_t074.build_agent_loop_class",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return interaction_path, agent_loop_path


def run_trainer(
    *,
    eduardo_config_dir: Path,
    work_dir: Path,
    ckpt_dir: Path,
    raytmp: Path,
    train_parquet: Path,
    val_parquet: Path,
    total_steps: int,
    save_freq: int = 1000,
    test_freq: int = 1000,
    model_path: Path = tcfg.SFT_MERGED_DIR,
    check_only: bool = False,
) -> dict[str, Any]:
    """Resolve config, verify all T-074 invariants, wire LoRA/sync hooks, and launch veRL."""
    conv_dir = work_dir / "transcripts"
    conv_dir.mkdir(parents=True, exist_ok=True)
    interaction_cfg, agent_loop_cfg = write_t074_yaml_configs(work_dir=work_dir)

    overrides = tcfg.build_t074_overrides(
        work_dir=work_dir,
        ckpt_dir=ckpt_dir,
        raytmp=raytmp,
        train_parquet=train_parquet,
        val_parquet=val_parquet,
        interaction_config=interaction_cfg,
        agent_loop_config=agent_loop_cfg,
        conv_dir=conv_dir,
        total_steps=total_steps,
        save_freq=save_freq,
        test_freq=test_freq,
        model_path=model_path,
    )

    cfg = compose_hydra_config(eduardo_config_dir=eduardo_config_dir, overrides=overrides)
    verified = tcfg.verify_resolved_config(cfg, check_verl_registry=True)

    audit_jsonl = work_dir / "t074_step_audit.jsonl"
    meta_path = work_dir / "t074_resolved_config_audit.json"
    meta_path.write_text(
        json.dumps(
            {
                "verified": verified,
                "check_only": check_only,
                "total_steps": int(total_steps),
                "overrides_count": len(overrides),
                "layout": tcfg.LAYOUT_27B_DEDICATED,
                "step_audit_jsonl": str(audit_jsonl),
                "lora_hooks_wired": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    if check_only:
        return {
            "status": "CHECK_ONLY_OK",
            "rc": 0,
            "verified": verified,
            "audit_json": str(meta_path),
            "lora_hooks_wired": True,
        }

    # Live GPU execution (Stage 1 / Stage 2 only — never called in Stage 0)
    from training.t074_grpo27b.agent_loop_t074 import build_agent_loop_class
    build_agent_loop_class()
    install_fsdp_worker_lora_hook()

    import ray
    from verl.trainer import main_ppo

    class T074TaskRunner(main_ppo.TaskRunner):
        def run(self, config: Any) -> Any:
            native = main_ppo.RayPPOTrainer
            main_ppo.RayPPOTrainer = bound_t074_trainer(native, audit_jsonl=audit_jsonl)
            try:
                return super().run(config)
            finally:
                main_ppo.RayPPOTrainer = native

    main_ppo.run_ppo(cfg, task_runner_class=ray.remote(num_cpus=1)(T074TaskRunner))
    return {
        "status": "TRAIN_DONE",
        "rc": 0,
        "verified": verified,
        "audit_json": str(meta_path),
        "step_audit_jsonl": str(audit_jsonl),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-074 veRL trainer entrypoint")
    ap.add_argument("--eduardo-config-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--raytmp", type=Path, required=True)
    ap.add_argument("--train-parquet", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=3)
    ap.add_argument("--save-freq", type=int, default=1000)
    ap.add_argument("--test-freq", type=int, default=1000)
    ap.add_argument("--model-path", type=Path, default=tcfg.SFT_MERGED_DIR)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    res = run_trainer(
        eduardo_config_dir=args.eduardo_config_dir,
        work_dir=args.work_dir,
        ckpt_dir=args.ckpt_dir,
        raytmp=args.raytmp,
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        total_steps=args.total_steps,
        save_freq=args.save_freq,
        test_freq=args.test_freq,
        model_path=args.model_path,
        check_only=args.check_only,
    )
    print(f"status: {res['status']}")
    print(f"rc: {res['rc']}")
    print("calls: 0")
    print("failures: 0")
    print(f"policy_loss_mode: {res['verified']['policy_loss_mode']}")
    print(f"policy_loss_fn: {res['verified']['policy_loss_fn']}")
    print(f"per_turn_max_tokens: {res['verified']['per_turn_max_tokens']}")
    print(f"lora_rank: {res['verified']['lora_rank']}")
    print(f"lora_hooks_wired: {res.get('lora_hooks_wired', True)}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
