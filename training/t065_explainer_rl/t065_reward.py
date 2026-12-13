"""T-065 reward computation and RFT dataset selection (RFT-best vs RFT-random)."""
from __future__ import annotations

import random
from typing import Any, Mapping, Optional, Sequence

from training.t065_explainer_rl.t065_core import (
    DEFAULT_SEED,
    MIN_VALID_SLOTS_RFT,
    TEACHER_SAMPLES_RFT,
)


def compute_explanation_reward(
    *,
    is_valid: bool,
    self_outcomes: Sequence[Sequence[Optional[int]]],
    author_outcomes: Optional[Sequence[Optional[int]]] = None,
) -> Optional[float]:
    """Reward r = mean accuracy across all homework variants (0.0 if invalid)."""
    if not is_valid:
        return 0.0
    variant_accs: list[float] = []
    for outs in self_outcomes:
        vals = [int(x) for x in outs if x is not None]
        if not vals:
            return None
        variant_accs.append(sum(vals) / len(vals))
    if author_outcomes is not None:
        a_vals = [int(x) for x in author_outcomes if x is not None]
        if not a_vals:
            return None
        variant_accs.append(sum(a_vals) / len(a_vals))
    if not variant_accs:
        return None
    return sum(variant_accs) / len(variant_accs)


def _all_rewards_equal(rewards: Sequence[float], tol: float = 1e-12) -> bool:
    if len(rewards) <= 1:
        return True
    first = float(rewards[0])
    return all(abs(float(r) - first) <= tol for r in rewards[1:])


def select_rft_datasets(
    problem_records: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    min_valid_slots: int = MIN_VALID_SLOTS_RFT,
    expected_total_slots: int = TEACHER_SAMPLES_RFT,
) -> dict[str, Any]:
    """Build RFT-best and RFT-random datasets on the exact same kept problems."""
    rng = random.Random(int(seed))
    best_rows: list[dict[str, Any]] = []
    random_rows: list[dict[str, Any]] = []
    dropped_too_few_valid = 0
    dropped_all_equal = 0

    for rec in sorted(problem_records, key=lambda r: str(r["source_id"])):
        sid = str(rec["source_id"])
        slots = list(rec.get("slots") or [])[:expected_total_slots]
        valid_slots = [s for s in slots if bool(s.get("is_valid")) and s.get("reward") is not None]
        if len(valid_slots) < int(min_valid_slots):
            dropped_too_few_valid += 1
            continue
        all_rewards = [
            float(s["reward"]) if (bool(s.get("is_valid")) and s.get("reward") is not None) else 0.0
            for s in slots
        ]
        if _all_rewards_equal(all_rewards):
            dropped_all_equal += 1
            continue

        # Best valid slot (ties -> lowest slot_idx).
        best_slot = max(
            valid_slots,
            key=lambda s: (float(s["reward"]), -int(s["slot_idx"])),
        )
        # Random valid slot (seed=42, deterministic over sorted source_ids).
        rand_slot = rng.choice(sorted(valid_slots, key=lambda s: int(s["slot_idx"])))

        base_meta = {
            "source_id": sid,
            "problem": str(rec["problem"]),
            "ref_solution": str(rec["ref_solution"]),
        }
        best_rows.append({
            **base_meta,
            "slot_idx": int(best_slot["slot_idx"]),
            "reward": float(best_slot["reward"]),
            "full_output": str(best_slot["full_output"]),
            "thinking": str(best_slot.get("thinking") or ""),
            "visible": str(best_slot.get("visible") or ""),
            "visible_tokens": int(best_slot.get("visible_tokens") or 0),
            "think_tokens": int(best_slot.get("think_tokens") or 0),
        })
        random_rows.append({
            **base_meta,
            "slot_idx": int(rand_slot["slot_idx"]),
            "reward": float(rand_slot["reward"]),
            "full_output": str(rand_slot["full_output"]),
            "thinking": str(rand_slot.get("thinking") or ""),
            "visible": str(rand_slot.get("visible") or ""),
            "visible_tokens": int(rand_slot.get("visible_tokens") or 0),
            "think_tokens": int(rand_slot.get("think_tokens") or 0),
        })

    assert_rft_arms_match_except_data(best_rows, random_rows)
    return {
        "best_rows": best_rows,
        "random_rows": random_rows,
        "counts": {
            "input_problems": len(problem_records),
            "kept_problems": len(best_rows),
            "dropped_too_few_valid": dropped_too_few_valid,
            "dropped_all_equal_reward": dropped_all_equal,
            "mean_reward_best": (sum(r["reward"] for r in best_rows) / len(best_rows)) if best_rows else None,
            "mean_reward_random": (sum(r["reward"] for r in random_rows) / len(random_rows)) if random_rows else None,
        },
    }


def assert_rft_arms_match_except_data(
    best_rows: Sequence[Mapping[str, Any]],
    random_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Assert RFT-best and RFT-random use the exact same problem set and order."""
    best_ids = [str(r["source_id"]) for r in best_rows]
    rand_ids = [str(r["source_id"]) for r in random_rows]
    if best_ids != rand_ids:
        raise AssertionError("RFT-best and RFT-random problem lists differ")
