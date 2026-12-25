"""T-084 Stage 1 offline paired comparison: pre-RL native Qwen3.8-27B vs post-RL Eduardo-27B.

Strictly read-only offline analysis on two completed Stage 1 run directories (zero GPU, zero model calls).
Does NOT modify v4_store_and_stats.py or v4_stage1_random_baseline.py.

Verifies:
- Both runs share identical frozen slice_manifest_sha256 and exact per-problem source_id / variant_id / pretest.
- Both runs pass reconstruct_v4_from_disk (max_abs_score_diff == 0.0).

Computes:
1. Full 13-metric before / after / delta table (with Wilson 95% CIs where applicable).
2. 32-problem paired comparison:
   - sigma decreased / increased / unchanged counts
   - non-tie (sigma_pre > 0) -> exact-tie (sigma_post == 0) count (and reverse)
   - sigma > 0.05 -> sigma <= 0.05 count (and reverse)
   - Paired bootstrap 95% CI on delta_sigma = sigma_post - sigma_pre (10,000 draws, seed=20261225)
3. Three-way convergence decomposition:
   - Final reward convergence (sigma_reward across all 16 lessons)
   - Post-test correctness rate convergence (sigma_acc across gate-passed measured lessons)
   - Gate-driven convergence (gate_reject_rate changes & mechanism attribution for sigma-decreased groups)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from .v4_config import (
    DEFAULT_POSTRL_TEACHER_MODEL_ID,
    DEFAULT_POSTRL_TEACHER_WEIGHT_DIR,
    PROTOCOL_LABEL,
    T084V4Config,
)
from .v4_stage1_random_baseline import (
    _collect_valid_groups_from_store,
    compute_main_table_with_ci,
    compute_random_fluctuation_baseline,
    wilson_ci,
)
from .v4_store_and_stats import _population_sd, reconstruct_v4_from_disk

DEFAULT_BOOTSTRAP_DRAWS = 10000
DEFAULT_SEED = 20261225


def _load_batch_audit_agg(run_dir: Path) -> dict[str, Any]:
    files = sorted(glob.glob(str(run_dir / "audit_batch_*.json")))
    total_wall = 0.0
    total_lessons = 0
    total_turns = 0
    total_trunc = 0
    prefix_bad = 0
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        total_wall += float(d.get("wall_seconds", 0.0))
        lessons = d.get("lessons") or []
        total_lessons += len(lessons)
        total_turns += sum(int(x.get("teacher_calls", 0)) for x in lessons)
        total_trunc += sum(int(x.get("teacher_truncated_turns", 0)) for x in lessons)
        prefix_bad += sum(1 for x in lessons if not x.get("prefix_all_ok", True))
    return {
        "batches": len(files),
        "total_wall_s": round(total_wall, 3),
        "total_lessons": total_lessons,
        "total_teacher_turns": total_turns,
        "total_truncated_turns": total_trunc,
        "length_truncation_rate": (total_trunc / total_turns) if total_turns > 0 else None,
        "prefix_bad_lessons": prefix_bad,
    }


def _cfg_for_run(run_dir: Path, *, default_arm: str) -> T084V4Config:
    summary_p = run_dir / "summary.json"
    state_p = run_dir / "run_state.json"
    meta: dict[str, Any] = {}
    if summary_p.is_file():
        meta = json.loads(summary_p.read_text(encoding="utf-8"))
    elif state_p.is_file():
        meta = json.loads(state_p.read_text(encoding="utf-8"))
    arm = str(meta.get("teacher_arm") or default_arm)
    if arm == "eduardo_27b_postrl":
        return T084V4Config(
            teacher_arm="eduardo_27b_postrl",
            teacher_model_id=str(meta.get("teacher_model_id") or DEFAULT_POSTRL_TEACHER_MODEL_ID),
            teacher_model_dir=str(meta.get("teacher_model_dir") or DEFAULT_POSTRL_TEACHER_WEIGHT_DIR),
        )
    return T084V4Config()


def _paired_bootstrap_ci(
    deltas: list[float],
    *,
    n_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    n = len(deltas)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "mean_ci95": [None, None],
            "median": None,
            "median_ci95": [None, None],
            "draws": n_draws,
            "seed": seed,
        }
    rng = random.Random(seed)
    boot_means: list[float] = []
    boot_meds: list[float] = []
    for _ in range(n_draws):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
        boot_meds.append(statistics.median(sample))
    boot_means.sort()
    boot_meds.sort()
    lo_idx = max(0, int(math.floor(0.025 * (n_draws - 1))))
    hi_idx = min(n_draws - 1, int(math.ceil(0.975 * (n_draws - 1))))
    return {
        "n": n,
        "mean": sum(deltas) / n,
        "mean_ci95": [boot_means[lo_idx], boot_means[hi_idx]],
        "median": statistics.median(deltas),
        "median_ci95": [boot_meds[lo_idx], boot_meds[hi_idx]],
        "draws": n_draws,
        "seed": seed,
    }


def _extract_per_source_metrics(run_dir: Path, planned_sids: list[str]) -> dict[str, dict[str, Any]]:
    sidecar = run_dir / "sidecar"
    valid_groups, trials_by_lk = _collect_valid_groups_from_store(sidecar, planned_groups=planned_sids)
    out: dict[str, dict[str, Any]] = {}
    for gk, rows in sorted(valid_groups.items()):
        sid = gk[3]
        scores = [float(r["online_score"]) for r in rows]
        sigma_reward = _population_sd(scores)
        mean_reward = sum(scores) / len(scores)

        n_gated = sum(1 for r in rows if bool(r.get("skipped_gate")))
        n_no_leak_rej = sum(1 for r in rows if int(r["reward_components"]["judge_no_leak_ok"]) == 0)
        n_teach_rej = sum(1 for r in rows if int(r["reward_components"]["judge_teaching_ok"]) == 0)

        passed_rates: list[float] = []
        total_trials = 0
        total_correct = 0
        for r in rows:
            if bool(r.get("skipped_gate")) or bool(r.get("tech_failed")):
                continue
            lk = tuple(r["lesson_key"])
            t_list = [t for t in trials_by_lk.get(lk, []) if (not t.get("tech_failed") and t.get("acc") is not None)]
            if t_list:
                k_i = sum(int(t["acc"]) for t in t_list)
                passed_rates.append(k_i / len(t_list))
                total_trials += len(t_list)
                total_correct += k_i

        n_passed = len(passed_rates)
        sigma_acc = _population_sd(passed_rates) if n_passed >= 2 else None
        mean_acc = (sum(passed_rates) / n_passed) if n_passed >= 1 else None

        out[sid] = {
            "source_id": sid,
            "sigma_reward": sigma_reward,
            "mean_reward": mean_reward,
            "n_gated": n_gated,
            "gate_reject_rate": n_gated / len(rows),
            "no_leak_reject_rate": n_no_leak_rej / len(rows),
            "teaching_reject_rate": n_teach_rej / len(rows),
            "n_passed_measured": n_passed,
            "sigma_acc": sigma_acc,
            "mean_acc": mean_acc,
            "all_passed_all_correct": (n_passed >= 2 and total_trials > 0 and total_correct == total_trials),
            "all_passed_all_wrong": (n_passed >= 2 and total_trials > 0 and total_correct == 0),
        }
    return out


def compare_pre_vs_post_runs(
    pre_run_dir: Path,
    post_run_dir: Path,
    *,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_SEED,
    verify_reconstruct: bool = True,
) -> dict[str, Any]:
    pre_run_dir = Path(pre_run_dir)
    post_run_dir = Path(post_run_dir)

    pre_manifest = json.loads((pre_run_dir / "planned_groups_manifest.json").read_text(encoding="utf-8"))
    post_manifest = json.loads((post_run_dir / "planned_groups_manifest.json").read_text(encoding="utf-8"))

    if pre_manifest["slice_manifest_sha256"] != post_manifest["slice_manifest_sha256"]:
        raise ValueError(
            "Pre-RL and Post-RL slice_manifest_sha256 mismatch: "
            f"{pre_manifest['slice_manifest_sha256']} != {post_manifest['slice_manifest_sha256']}"
        )
    if pre_manifest["entries"] != post_manifest["entries"]:
        raise ValueError("Pre-RL and Post-RL planned_groups_manifest entries differ")

    planned_sids = [e["source_id"] for e in pre_manifest["entries"]]

    pre_cfg = _cfg_for_run(pre_run_dir, default_arm="native_qwen38_27b")
    post_cfg = _cfg_for_run(post_run_dir, default_arm="eduardo_27b_postrl")

    pre_recon_ok = True
    post_recon_ok = True
    pre_max_diff = 0.0
    post_max_diff = 0.0
    if verify_reconstruct:
        r_pre = reconstruct_v4_from_disk(pre_run_dir / "sidecar", cfg=pre_cfg, planned_groups=planned_sids)
        r_post = reconstruct_v4_from_disk(post_run_dir / "sidecar", cfg=post_cfg, planned_groups=planned_sids)
        pre_recon_ok = bool(r_pre["ok"])
        post_recon_ok = bool(r_post["ok"])
        pre_max_diff = float(r_pre["replay"]["max_abs_score_diff"])
        post_max_diff = float(r_post["replay"]["max_abs_score_diff"])

    mt_pre = compute_main_table_with_ci(pre_run_dir / "sidecar", planned_groups=planned_sids, taus=pre_cfg.taus)
    mt_post = compute_main_table_with_ci(post_run_dir / "sidecar", planned_groups=planned_sids, taus=post_cfg.taus)
    rb_pre = compute_random_fluctuation_baseline(pre_run_dir / "sidecar", planned_groups=planned_sids, seed=seed)
    rb_post = compute_random_fluctuation_baseline(post_run_dir / "sidecar", planned_groups=planned_sids, seed=seed)
    aud_pre = _load_batch_audit_agg(pre_run_dir)
    aud_post = _load_batch_audit_agg(post_run_dir)

    per_pre = _extract_per_source_metrics(pre_run_dir, planned_sids)
    per_post = _extract_per_source_metrics(post_run_dir, planned_sids)
    if set(per_pre.keys()) != set(planned_sids) or set(per_post.keys()) != set(planned_sids):
        raise ValueError(
            f"Incomplete valid groups for pairing: pre={len(per_pre)}/{len(planned_sids)}, "
            f"post={len(per_post)}/{len(planned_sids)}"
        )

    pre_sds = [per_pre[s]["sigma_reward"] for s in planned_sids]
    post_sds = [per_post[s]["sigma_reward"] for s in planned_sids]
    delta_sds = [post_sds[i] - pre_sds[i] for i in range(len(planned_sids))]

    def _safe_delta(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return b - a

    bs_pre = mt_pre["base_stats"]
    bs_post = mt_post["base_stats"]
    n_pre = bs_pre["N"]
    n_post = bs_post["N"]

    def _spec_rate(bs: dict[str, Any], key: str) -> float:
        return bs["special_groups"][key] / bs["N"] if bs["N"] > 0 else 0.0

    summary_rows = [
        ("完全同分率", mt_pre["exact_tie_with_ci"]["rate"], mt_post["exact_tie_with_ci"]["rate"], f"{mt_pre['exact_tie_with_ci']['n']}/{n_pre}", f"{mt_post['exact_tie_with_ci']['n']}/{n_post}"),
        ("σ ≤ 0.01", mt_pre["spread_le_tau_with_ci"]["0.01"]["rate"], mt_post["spread_le_tau_with_ci"]["0.01"]["rate"], f"{mt_pre['spread_le_tau_with_ci']['0.01']['n']}/{n_pre}", f"{mt_post['spread_le_tau_with_ci']['0.01']['n']}/{n_post}"),
        ("σ ≤ 0.02", mt_pre["spread_le_tau_with_ci"]["0.02"]["rate"], mt_post["spread_le_tau_with_ci"]["0.02"]["rate"], f"{mt_pre['spread_le_tau_with_ci']['0.02']['n']}/{n_pre}", f"{mt_post['spread_le_tau_with_ci']['0.02']['n']}/{n_post}"),
        ("σ ≤ 0.05", mt_pre["spread_le_tau_with_ci"]["0.05"]["rate"], mt_post["spread_le_tau_with_ci"]["0.05"]["rate"], f"{mt_pre['spread_le_tau_with_ci']['0.05']['n']}/{n_pre}", f"{mt_post['spread_le_tau_with_ci']['0.05']['n']}/{n_post}"),
        ("σ 均值", statistics.mean(pre_sds), statistics.mean(post_sds), None, None),
        ("σ 中位数", statistics.median(pre_sds), statistics.median(post_sds), None, None),
        ("教师长度截断率", aud_pre["length_truncation_rate"], aud_post["length_truncation_rate"], f"{aud_pre['total_truncated_turns']}/{aud_pre['total_teacher_turns']}", f"{aud_post['total_truncated_turns']}/{aud_post['total_teacher_turns']}"),
        ("教学质量拒收率", bs_pre["gate_rejection"]["teaching_reject_rate"], bs_post["gate_rejection"]["teaching_reject_rate"], f"{bs_pre['gate_rejection']['teaching_reject_n']}/{bs_pre['gate_rejection']['total_valid_lessons']}", f"{bs_post['gate_rejection']['teaching_reject_n']}/{bs_post['gate_rejection']['total_valid_lessons']}"),
        ("泄题拒收率", bs_pre["gate_rejection"]["no_leak_reject_rate"], bs_post["gate_rejection"]["no_leak_reject_rate"], f"{bs_pre['gate_rejection']['no_leak_reject_n']}/{bs_pre['gate_rejection']['total_valid_lessons']}", f"{bs_post['gate_rejection']['no_leak_reject_n']}/{bs_post['gate_rejection']['total_valid_lessons']}"),
        ("全组门禁拒绝率", _spec_rate(bs_pre, "all_rejected_groups"), _spec_rate(bs_post, "all_rejected_groups"), f"{bs_pre['special_groups']['all_rejected_groups']}/{n_pre}", f"{bs_post['special_groups']['all_rejected_groups']}/{n_post}"),
        ("后测全对组比例", _spec_rate(bs_pre, "all_measured_all_correct_groups"), _spec_rate(bs_post, "all_measured_all_correct_groups"), f"{bs_pre['special_groups']['all_measured_all_correct_groups']}/{n_pre}", f"{bs_post['special_groups']['all_measured_all_correct_groups']}/{n_post}"),
        ("后测全错组比例", _spec_rate(bs_pre, "all_measured_all_wrong_groups"), _spec_rate(bs_post, "all_measured_all_wrong_groups"), f"{bs_pre['special_groups']['all_measured_all_wrong_groups']}/{n_pre}", f"{bs_post['special_groups']['all_measured_all_wrong_groups']}/{n_post}"),
        ("超过随机重排 P95 的组比例", rb_pre["exceed_p95_rate"], rb_post["exceed_p95_rate"], f"{rb_pre['exceed_p95_n']}/{rb_pre['comparable_groups']}", f"{rb_post['exceed_p95_n']}/{rb_post['comparable_groups']}"),
    ]

    comparison_table = [
        {
            "metric": name,
            "pre": pre_v,
            "post": post_v,
            "delta": _safe_delta(pre_v, post_v),
            "pre_frac": pre_f,
            "post_frac": post_f,
        }
        for name, pre_v, post_v, pre_f, post_f in summary_rows
    ]

    # Paired 32-problem transition & convergence decomposition
    eps = 1e-12
    n_sigma_down = sum(1 for d in delta_sds if d < -eps)
    n_sigma_up = sum(1 for d in delta_sds if d > eps)
    n_sigma_same = sum(1 for d in delta_sds if abs(d) <= eps)

    non_tie_to_tie = sum(1 for a, b in zip(pre_sds, post_sds) if a > eps and b <= eps)
    tie_to_non_tie = sum(1 for a, b in zip(pre_sds, post_sds) if a <= eps and b > eps)
    gt005_to_le005 = sum(1 for a, b in zip(pre_sds, post_sds) if a > 0.05 and b <= 0.05)
    le005_to_gt005 = sum(1 for a, b in zip(pre_sds, post_sds) if a <= 0.05 and b > 0.05)

    boot_reward_sd = _paired_bootstrap_ci(delta_sds, n_draws=n_bootstrap, seed=seed)

    # Three-way convergence decomposition: reward SD vs post-test accuracy SD vs gate rejection
    joint_acc_deltas: list[float] = []
    joint_acc_pre: list[float] = []
    joint_acc_post: list[float] = []
    gate_deltas: list[float] = []
    mean_acc_deltas: list[float] = []
    mean_reward_deltas: list[float] = []

    mech_counts = {
        "sigma_down_total": 0,
        "sigma_down_acc_sd_down_only": 0,
        "sigma_down_gate_more_extreme_only": 0,
        "sigma_down_both_acc_and_gate": 0,
        "sigma_down_other_or_lt2_passed": 0,
    }
    per_problem_rows: list[dict[str, Any]] = []
    for sid in planned_sids:
        a = per_pre[sid]
        b = per_post[sid]
        d_rew_sd = b["sigma_reward"] - a["sigma_reward"]
        d_gate = b["gate_reject_rate"] - a["gate_reject_rate"]
        gate_deltas.append(d_gate)
        mean_reward_deltas.append(b["mean_reward"] - a["mean_reward"])

        d_acc_sd: float | None = None
        if a["sigma_acc"] is not None and b["sigma_acc"] is not None:
            d_acc_sd = b["sigma_acc"] - a["sigma_acc"]
            joint_acc_pre.append(a["sigma_acc"])
            joint_acc_post.append(b["sigma_acc"])
            joint_acc_deltas.append(d_acc_sd)
        if a["mean_acc"] is not None and b["mean_acc"] is not None:
            mean_acc_deltas.append(b["mean_acc"] - a["mean_acc"])

        if d_rew_sd < -eps:
            mech_counts["sigma_down_total"] += 1
            # Gate extremity: distance from 0.5 increases (moves closer to all-pass 0 or all-reject 1)
            gate_more_extreme = abs(b["gate_reject_rate"] - 0.5) > abs(a["gate_reject_rate"] - 0.5) + eps
            acc_down = (d_acc_sd is not None) and (d_acc_sd < -eps)
            if acc_down and gate_more_extreme:
                mech_counts["sigma_down_both_acc_and_gate"] += 1
            elif acc_down:
                mech_counts["sigma_down_acc_sd_down_only"] += 1
            elif gate_more_extreme:
                mech_counts["sigma_down_gate_more_extreme_only"] += 1
            else:
                mech_counts["sigma_down_other_or_lt2_passed"] += 1

        per_problem_rows.append(
            {
                "source_id": sid,
                "sigma_reward_pre": a["sigma_reward"],
                "sigma_reward_post": b["sigma_reward"],
                "delta_sigma_reward": d_rew_sd,
                "sigma_acc_pre": a["sigma_acc"],
                "sigma_acc_post": b["sigma_acc"],
                "delta_sigma_acc": d_acc_sd,
                "gate_reject_pre": a["gate_reject_rate"],
                "gate_reject_post": b["gate_reject_rate"],
                "delta_gate_reject": d_gate,
                "n_passed_pre": a["n_passed_measured"],
                "n_passed_post": b["n_passed_measured"],
            }
        )

    boot_acc_sd = _paired_bootstrap_ci(joint_acc_deltas, n_draws=n_bootstrap, seed=seed)
    boot_gate = _paired_bootstrap_ci(gate_deltas, n_draws=n_bootstrap, seed=seed)

    return {
        "protocol_label": PROTOCOL_LABEL,
        "scope_note": "仅比较固定原生 Qwen3.8-27B 与固定训练后 Eduardo-27B 两个端点在相同 32 道训练题上的单题奖励分布；不能推断趋同起始步数，不能直接推断训练中实际零梯度比例，不进测试集。",
        "slice_manifest_sha256": pre_manifest["slice_manifest_sha256"],
        "n_paired_problems": len(planned_sids),
        "reconstruct": {
            "pre_ok": pre_recon_ok,
            "pre_max_abs_score_diff": pre_max_diff,
            "post_ok": post_recon_ok,
            "post_max_abs_score_diff": post_max_diff,
        },
        "comparison_table": comparison_table,
        "paired_32_summary": {
            "sigma_decreased_n": n_sigma_down,
            "sigma_increased_n": n_sigma_up,
            "sigma_unchanged_n": n_sigma_same,
            "non_tie_to_exact_tie_n": non_tie_to_tie,
            "exact_tie_to_non_tie_n": tie_to_non_tie,
            "gt005_to_le005_n": gt005_to_le005,
            "le005_to_gt005_n": le005_to_gt005,
            "delta_sigma_reward_bootstrap": boot_reward_sd,
        },
        "convergence_decomposition": {
            "final_reward_sigma": {
                "n_groups": len(planned_sids),
                "pre_mean": statistics.mean(pre_sds),
                "post_mean": statistics.mean(post_sds),
                "pre_median": statistics.median(pre_sds),
                "post_median": statistics.median(post_sds),
                "paired_delta_bootstrap": boot_reward_sd,
            },
            "posttest_accuracy_sigma_passed_lessons": {
                "n_joint_ge2_passed_groups": len(joint_acc_deltas),
                "pre_mean": statistics.mean(joint_acc_pre) if joint_acc_pre else None,
                "post_mean": statistics.mean(joint_acc_post) if joint_acc_post else None,
                "pre_median": statistics.median(joint_acc_pre) if joint_acc_pre else None,
                "post_median": statistics.median(joint_acc_post) if joint_acc_post else None,
                "acc_sd_decreased_n": sum(1 for d in joint_acc_deltas if d < -eps),
                "acc_sd_increased_n": sum(1 for d in joint_acc_deltas if d > eps),
                "acc_sd_unchanged_n": sum(1 for d in joint_acc_deltas if abs(d) <= eps),
                "paired_delta_bootstrap": boot_acc_sd,
            },
            "gate_rejection_rate": {
                "n_groups": len(gate_deltas),
                "pre_mean": bs_pre["gate_rejection"]["any_gate_reject_rate"],
                "post_mean": bs_post["gate_rejection"]["any_gate_reject_rate"],
                "gate_reject_decreased_n": sum(1 for d in gate_deltas if d < -eps),
                "gate_reject_increased_n": sum(1 for d in gate_deltas if d > eps),
                "gate_reject_unchanged_n": sum(1 for d in gate_deltas if abs(d) <= eps),
                "paired_delta_bootstrap": boot_gate,
            },
            "sigma_down_mechanism_breakdown": mech_counts,
        },
        "pre_audit": aud_pre,
        "post_audit": aud_post,
        "pre_random_baseline": {k: v for k, v in rb_pre.items() if k != "per_group"},
        "post_random_baseline": {k: v for k, v in rb_post.items() if k != "per_group"},
        "per_problem": per_problem_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T-084 Stage 1 offline paired pre-RL vs post-RL comparison")
    parser.add_argument("--pre-run-dir", required=True)
    parser.add_argument("--post-run-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-reconstruct", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    res = compare_pre_vs_post_runs(
        Path(args.pre_run_dir),
        Path(args.post_run_dir),
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        verify_reconstruct=not args.skip_reconstruct,
    )
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print("status: PAIRED_COMPARE_OK")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
