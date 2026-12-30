"""Offline CLI for J-002 Step 5 single-turn veRL GRPO preparation (zero live training yet)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from t093_error_explanation.isolation import assert_not_test_set_path
from t093_error_explanation.manifest import load_manifest
from .grpo_reward import compute_grpo_group_rewards_and_advantages, has_all_grpo_tiers, select_second_homework_tier
from .verl_config import assert_step5_prereqs, build_verl_single_turn_overrides


def _read_json(path: Path) -> dict[str, Any]:
    assert_not_test_set_path(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json_excl_0600(path: Path, obj: Any) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _write_jsonl_excl_0600(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    p = Path(path)
    assert_not_test_set_path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")


def _cmd_prepare(args: argparse.Namespace) -> int:
    s3 = _read_json(args.step3_summary)
    s4 = _read_json(args.step4_dev_summary)
    oc_obj = None
    for cand_oc in (args.step3_summary.parent / "outcome_check.json", args.step3_summary.parent.parent / "outcome_check" / "outcome_check.json"):
        if cand_oc.is_file():
            oc_obj = _read_json(cand_oc)
            break
    assert_step5_prereqs(step3_summary=s3, step4_dev_summary=s4, step4_adapter_dir=args.init_adapter_dir, outcome_check=oc_obj)
    dev_rows = load_manifest(args.dev_manifest, expected_split="dev")
    dev_ids = {str(r["source_id"]) for r in dev_rows}
    tr_rows = load_manifest(args.train_manifest, expected_split="train", forbidden_source_ids=dev_ids)

    eligible = [r for r in tr_rows if has_all_grpo_tiers(r["homeworks"])]
    excluded = len(tr_rows) - len(eligible)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"out_dir must be fresh/empty: {args.out_dir}")
    out_train = args.out_dir / "grpo_eligible_train.jsonl"
    overrides = build_verl_single_turn_overrides(
        base_model=args.base_model,
        init_adapter_dir=args.init_adapter_dir,
        train_data_path=str(out_train),
        val_data_path=str(args.dev_manifest),
        shm_ckpt_dir=args.shm_ckpt_dir,
        reward_fn_path=args.reward_fn_path,
        student_url=args.student_url,
        judge_url=args.judge_url,
    )
    _write_jsonl_excl_0600(out_train, eligible)
    _write_json_excl_0600(args.out_dir / "step5_verl_plan.json", {
        "status": "STEP5_PREPARE_OK",
        "eligible_problems": len(eligible),
        "excluded_missing_tier": excluded,
        "verl_version_pin": "0.7.1",
        "single_turn": True,
        "norm_adv_by_std_in_grpo": False,
        "overrides": overrides,
    })
    print(f"status: STEP5_PREPARE_OK\nrc: 0\neligible_problems: {len(eligible)}\nexcluded_missing_tier: {excluded}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="J-002 Step 5 offline single-turn veRL GRPO CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--step3-summary", type=Path, required=True)
    p1.add_argument("--step4-dev-summary", type=Path, required=True)
    p1.add_argument("--train-manifest", type=Path, required=True)
    p1.add_argument("--dev-manifest", type=Path, required=True)
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--base-model", type=str, required=True)
    p1.add_argument("--init-adapter-dir", type=str, required=True)
    p1.add_argument("--shm-ckpt-dir", type=str, required=True)
    p1.add_argument("--reward-fn-path", type=str, required=True)
    p1.add_argument("--student-url", type=str, required=True)
    p1.add_argument("--judge-url", type=str, required=True)
    args = ap.parse_args(argv)
    return _cmd_prepare(args)


if __name__ == "__main__":
    raise SystemExit(main())
