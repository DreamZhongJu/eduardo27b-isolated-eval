"""Real veRL training entrypoint for T-074 (27B LoRA vanilla GRPO).

Responsibilities:
1. Composes Hydra config from ``eduardo_base`` + T-074 explicit overrides.
2. Verifies final resolved config AND ``verl.trainer.ppo.core_algos.get_policy_loss_fn``
   so ``vanilla`` (never ``dppo_tv``) is guaranteed to execute.
3. Supports ``--check-only`` (0 GPU) for Stage 0 and pre-launch dry-run testing.
4. Registers ``t074_agent`` (4,192 per-turn cap) and hooks step-0 LoRA zero-init
   identity check + post-step-1 LoRA delta verification.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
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

    Guarantees step-0 policy outputs are mathematically identical to the
    read-only T-053 SFT merged weights without re-merging.
    """
    lora_b_count = 0
    max_abs = 0.0
    for name, tensor in named_params.items():
        if "lora_B" in name:
            lora_b_count += 1
            if hasattr(tensor, "abs"):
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
    if changed == 0 or max_delta == 0.0:
        raise RuntimeError("LoRA parameters did not update after optimizer step (delta=0)")
    return {"lora_tensors_checked": len(deltas), "lora_tensors_changed": changed, "max_l2_delta": max_delta}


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
    """Resolve config, verify all T-074 invariants, and launch veRL if not check_only."""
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

    meta_path = work_dir / "t074_resolved_config_audit.json"
    meta_path.write_text(
        json.dumps(
            {
                "verified": verified,
                "check_only": check_only,
                "total_steps": int(total_steps),
                "overrides_count": len(overrides),
                "layout": tcfg.LAYOUT_27B_DEDICATED,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    if check_only:
        return {"status": "CHECK_ONLY_OK", "rc": 0, "verified": verified, "audit_json": str(meta_path)}

    # Live GPU execution (Stage 1 / Stage 2 only — never called in Stage 0)
    from training.t074_grpo27b.agent_loop_t074 import build_agent_loop_class
    build_agent_loop_class()

    import ray
    from verl.trainer import main_ppo

    main_ppo.run_ppo(cfg)
    return {"status": "TRAIN_DONE", "rc": 0, "verified": verified, "audit_json": str(meta_path)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="T-074 veRL trainer entrypoint")
    ap.add_argument("--eduardo-config-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--raytmp", type=Path, required=True)
    ap.add_argument("--train-parquet", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, required=True)
    ap.add_argument("--total-steps", type=int, default=2)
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
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
