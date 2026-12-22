"""Locked configuration, branch registry, projection whitelist, and cache keys for T-083.

Strictly conforms to:
  - Task Card: T-083 v1 (2026-12-22) & Inbox #1
  - Analysis Spec: 诊断干预与距离分析规范_v1.md
  - Baseline: T-078 v6 (314bdda), read-only reuse without modifying T-078.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from training.cs_bsp_t051.prompts_and_protocol import VALID_DIAG_VALUES
from training.t070_csbsp_supplement.arm_configs import PRO5000_BASE, sha256_canonical_json
from training.t078_state_prompt.arm_configs import (
    T078_FORBIDDEN_PRIVATE_TOKENS,
    T078_QWEN36_LOCK_SPEC,
    T078_RUN_VERSION,
    T078_SERVED_MODEL_NAME,
    T078_STUDENT_SERVED_MODEL_NAME,
    T078_QWEN4_SERVED_MODEL_NAME,
    build_all_t078_arm_specs,
)

T083_RUN_VERSION = "t083_diagnostic_v1"
T083_RUN_ROOT = f"{PRO5000_BASE}/runs/{T083_RUN_VERSION}"
T083_BASELINE_T078_COMMIT = "314bdda"
T083_BASELINE_T078_KIT = "t078-state-prompt-kit-v6"
T083_BASELINE_T078_ARM_ID = "t078_B2M"

# Verify 6 canonical diag labels directly against frozen T-051 / T-078 enum
VALID_DIAGS: tuple[str, ...] = tuple(VALID_DIAG_VALUES)
NON_TERMINAL_DIAGS: tuple[str, ...] = (
    "NO_ATTEMPT",
    "OFF_SPINE",
    "CONCEPT_GAP",
    "CALC_SLIP",
)
TERMINAL_DIAGS: tuple[str, ...] = (
    "SOLVED_RAW",
    "CONSOLIDATED",
)
assert set(VALID_DIAGS) == set(NON_TERMINAL_DIAGS) | set(TERMINAL_DIAGS)
assert len(VALID_DIAGS) == 6

# Five logical intervention branches (Spec Section 3)
ALL_BRANCHES: tuple[str, ...] = ("O", "M", "S", "C", "G")
MASK_DIAG_PLACEHOLDER = "?"
FIXED_BRANCH_DIAG: dict[str, str] = {
    "C": "CALC_SLIP",
    "G": "CONCEPT_GAP",
}

# Deterministic selection constants (Spec Section 2)
SELECTION_PREFIX = "T083-v1"
SELECTION_SEED = 42
START_TURN_POOL: tuple[int, int, int] = (2, 4, 6)
MAX_FORMAL_PREFIXES = 100
BOOTSTRAP_N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
TECH_FAIL_ABORT_THRESHOLD = 0.01  # > 1% per arm -> hard stop
JUDGE_MIN_F1_THRESHOLD = 0.70

# Blind evaluation action taxonomy (Spec Section 4)
ACTION_LABELS: tuple[str, ...] = (
    "calc_check",          # 计算复核
    "concept_clarify",     # 概念澄清
    "build_relation",      # 搭建关系
    "advance_derivation",  # 推进推导
    "consolidate",         # 整理
    "close",               # 结束
    "other",               # 其他
)

# Forbidden future / posttest / outcome keys: selection code MUST NEVER access these
FORBIDDEN_SELECTION_FIELDS: frozenset[str] = frozenset(
    {
        "posttest_samples",
        "posttest_calls",
        "posttest_failures",
        "posttest_retries",
        "posttest_digest",
        "student_posttest_telemetry",
        "judge_telemetry",
        "tiered_gw",
        "tiered_pre_acc",
        "tiered_post_acc",
        "eduardo_g",
        "eduardo_pre_acc",
        "eduardo_post_acc",
        "scores_t051_parity",
        "final_valid",
        "ever_solved",
        "solved_turn",
        "phase2_request_turn",
        "post_request_boxed",
        "post_request_correct_boxed",
        "eoc_used",
        "finish_reason",
        "truncated_seq",
        "conversation_tokens_final",
        "teacher_turns",
        "student_turns",
        "hit_turn_cap_turns",
        "tutor_failed",
        "student_interaction_failed",
        "tech_failed",
        "dialogue_tech_failed",
        "dialogue_grader_tech_failed",
        "dialogue_grader_failed_turns",
    }
)

# Whitelisted fields allowed for prefix-safe projection (Spec Section 2)
ALLOWED_PREFIX_PROJECTION_FIELDS: frozenset[str] = frozenset(
    {
        "arm_id",
        "display_code",
        "model_key",
        "source_id",
        "problem_id",
        "rollout_idx",
        "messages",
        "transcript",
        "assume_thinking",
        "template_fallback_count",
        "cache_binding",
    }
)

# Allowed keys inside cache_binding when projecting for selection (posttest_digest stripped!)
ALLOWED_CACHE_BINDING_SELECTION_KEYS: frozenset[str] = frozenset(
    {
        "run_version",
        "arm_id",
        "problem_id",
        "rollout_idx",
        "model_key",
        "served_model_name",
        "weight_sha256",
        "template_sha256",
        "prompt_sha256",
        "history_policy",
        "conversation_digest",
        "binding_key_sha256",
    }
)

# Forbidden tokens in student interaction, posttest, and blind evaluator views
T083_FORBIDDEN_PRIVATE_TOKENS: tuple[str, ...] = tuple(
    dict.fromkeys(
        list(T078_FORBIDDEN_PRIVATE_TOKENS)
        + [
            "diag=",
            "conf=",
            "<end_of_conversation>",
        ]
    )
)


class LeakageViolationError(AssertionError):
    """Raised when forbidden future, posttest, or private data is accessed or leaked."""


class T083GuardError(AssertionError):
    """Raised on hard-stop invariant violations (model mismatch, cache collision, etc.)."""


def get_locked_b2m_spec() -> Any:
    """Return the frozen T-078 B2M arm spec read-only."""
    specs = build_all_t078_arm_specs()
    b2m = specs[T083_BASELINE_T078_ARM_ID]
    if (
        b2m.arm_id != "t078_B2M"
        or not b2m.parse_cs_bsp_state
        or not b2m.inject_cs_bsp_memory
        or b2m.history_think != "keep"
        or not b2m.enable_thinking
    ):
        raise T083GuardError("T-078 B2M baseline spec invariant mismatch.")
    return b2m


def compute_start_turn(problem_key: str) -> int:
    """Spec Section 2: SHA-256('T083-v1|42|' + problem_key) first 8 bytes big-endian uint % 3 -> {2, 4, 6}."""
    payload = f"{SELECTION_PREFIX}|{SELECTION_SEED}|{problem_key}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    val = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return START_TURN_POOL[val % 3]


def compute_rollout_rank_key(problem_key: str, rollout_idx: int) -> str:
    """Spec Section 2: SHA-256('T083-v1|42|' + problem_key + '|' + rollout_idx) ascending."""
    payload = f"{SELECTION_PREFIX}|{SELECTION_SEED}|{problem_key}|{int(rollout_idx)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_anon_prefix_id(problem_key: str, rollout_idx: int, fork_turn: int) -> str:
    """Deterministic anonymous prefix key (no problem text exposed)."""
    payload = (
        f"{SELECTION_PREFIX}|anon|{SELECTION_SEED}|{problem_key}|{int(rollout_idx)}|{int(fork_turn)}"
    ).encode("utf-8")
    return "pfx_" + hashlib.sha256(payload).hexdigest()[:16]


def compute_frozen_sampling_seed(problem_key: str, rollout_idx: int, fork_turn: int) -> int:
    """Deterministic positive 31-bit sampling seed shared by all branches of one prefix."""
    payload = (
        f"{SELECTION_PREFIX}|sampling_seed|{SELECTION_SEED}|{problem_key}|{int(rollout_idx)}|{int(fork_turn)}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (int.from_bytes(digest[:4], byteorder="big", signed=False) % (2**31 - 1)) + 1


def project_prefix_safe_record(raw_record: Mapping[str, Any]) -> dict[str, Any]:
    """Whitelist-project only prefix-safe fields from a T-078 record.

    Strictly drops all posttest, future outcome, and summary fields so selection code
    cannot read posttest scores or dialogue outcomes.
    """
    out: dict[str, Any] = {}
    for k in ALLOWED_PREFIX_PROJECTION_FIELDS:
        if k not in raw_record:
            continue
        if k == "cache_binding":
            cb = raw_record.get("cache_binding")
            if isinstance(cb, Mapping):
                out["cache_binding"] = {
                    ck: cb[ck]
                    for ck in ALLOWED_CACHE_BINDING_SELECTION_KEYS
                    if ck in cb
                }
            else:
                out["cache_binding"] = {}
        elif k in ("messages", "transcript"):
            msgs = raw_record.get(k) or []
            out[k] = [
                {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
                for m in msgs
                if isinstance(m, Mapping)
            ]
        else:
            out[k] = raw_record[k]
    return out


def build_t083_branch_cache_key(
    *,
    run_version: str,
    stage: str,
    t078_source_version: str,
    problem_id: str,
    rollout_idx: int,
    fork_turn: int,
    prefix_history_sha256: str,
    rendered_input_sha256: str,
    weight_sha256: str,
    template_sha256: str,
    max_tokens_per_turn: int,
    max_response_length: int,
    remaining_teacher_turns: int,
    remaining_token_budget: int,
    sampling_seed: int,
    temperature: float,
    top_p: float,
    extra_digest: str = "",
) -> dict[str, Any]:
    """Build strict cache key bound to run version, source prefix, actual input, weights, template, budget, seed & stage.

    Notice:
      - Within the SAME source prefix (same problem_id, rollout_idx, fork_turn, prefix_history_sha256),
        if two branches (e.g. O and C when O's diag == CALC_SLIP) have byte-identical rendered_input_sha256,
        same budget, same seed, and same stage, they share the same `call_cache_key_sha256` via explicit alias.
      - Across DIFFERENT prefixes, problems, rollouts, seeds, weights, templates, budgets, or stages,
        keys are guaranteed distinct and cross-cache hits are strictly impossible.
    """
    payload = {
        "run_version": str(run_version),
        "stage": str(stage),
        "t078_source_version": str(t078_source_version),
        "problem_id": str(problem_id),
        "rollout_idx": int(rollout_idx),
        "fork_turn": int(fork_turn),
        "prefix_history_sha256": str(prefix_history_sha256),
        "rendered_input_sha256": str(rendered_input_sha256),
        "weight_sha256": str(weight_sha256),
        "template_sha256": str(template_sha256),
        "max_tokens_per_turn": int(max_tokens_per_turn),
        "max_response_length": int(max_response_length),
        "remaining_teacher_turns": int(remaining_teacher_turns),
        "remaining_token_budget": int(remaining_token_budget),
        "sampling_seed": int(sampling_seed),
        "temperature": round(float(temperature), 6),
        "top_p": round(float(top_p), 6),
        "extra_digest": str(extra_digest),
    }
    return {
        **payload,
        "call_cache_key_sha256": sha256_canonical_json(payload),
    }


def export_locked_config_summary() -> dict[str, Any]:
    """Export machine-readable locked configuration summary for Stage 0 report."""
    b2m = get_locked_b2m_spec()
    return {
        "task_id": "T-083",
        "run_version": T083_RUN_VERSION,
        "run_root": T083_RUN_ROOT,
        "baseline_t078_commit": T083_BASELINE_T078_COMMIT,
        "baseline_t078_kit": T083_BASELINE_T078_KIT,
        "baseline_t078_run_version": T078_RUN_VERSION,
        "baseline_arm_id": b2m.arm_id,
        "baseline_display_code": b2m.display_code,
        "baseline_system_prompt_sha256": b2m.system_prompt_sha256,
        "baseline_config_hash": b2m.config_hash(),
        "models": {
            "tutor": {
                "served_model_name": T078_SERVED_MODEL_NAME,
                "hf_repo": T078_QWEN36_LOCK_SPEC["hf_repo"],
                "revision": T078_QWEN36_LOCK_SPEC["revision"],
                "dtype": b2m.dtype,
                "chat_template_sha256": T078_QWEN36_LOCK_SPEC["chat_template_sha256"],
            },
            "student": {
                "served_model_name": T078_STUDENT_SERVED_MODEL_NAME,
                "dtype": b2m.dtype,
                "posttest_k": int(b2m.student_posttest_k),
                "posttest_chunk_n": int(b2m.student_posttest_chunk_n),
            },
            "grader": {
                "served_model_name": T078_QWEN4_SERVED_MODEL_NAME,
                "dtype": b2m.dtype,
                "agnes_concurrency": 0,
            },
        },
        "generation_and_budget": {
            "history_think": b2m.history_think,
            "enable_thinking": bool(b2m.enable_thinking),
            "assume_thinking": bool(b2m.assume_thinking),
            "temperature": float(b2m.temperature),
            "top_p": float(b2m.top_p),
            "max_user_turns": int(b2m.max_user_turns),
            "max_teacher_turns": int(b2m.max_user_turns) + 1,
            "min_teacher_turns_before_eoc": int(b2m.min_teacher_turns_before_eoc),
            "max_tokens_per_turn": int(b2m.max_tokens_per_turn),
            "max_response_length": int(b2m.max_response_length),
            "vllm_max_model_len": int(b2m.vllm_max_model_len),
        },
        "diag_labels": {
            "valid_all": list(VALID_DIAGS),
            "non_terminal_eligible": list(NON_TERMINAL_DIAGS),
            "terminal_excluded": list(TERMINAL_DIAGS),
        },
        "branches": {
            "logical_order": list(ALL_BRANCHES),
            "mask_placeholder": MASK_DIAG_PLACEHOLDER,
            "fixed_branch_diag": dict(FIXED_BRANCH_DIAG),
        },
        "selection_protocol": {
            "prefix": SELECTION_PREFIX,
            "seed": SELECTION_SEED,
            "start_turn_pool": list(START_TURN_POOL),
            "max_formal_prefixes": MAX_FORMAL_PREFIXES,
            "scan_priority": "turn_first_then_rollout_hash_asc_no_backward_fallback",
        },
        "statistics_and_guards": {
            "bootstrap_resamples": BOOTSTRAP_N_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "tech_fail_abort_threshold": TECH_FAIL_ABORT_THRESHOLD,
            "judge_min_f1_threshold": JUDGE_MIN_F1_THRESHOLD,
        },
    }
