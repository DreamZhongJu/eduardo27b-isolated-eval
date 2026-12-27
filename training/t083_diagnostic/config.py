"""Locked configuration, branch registry, projection whitelist, and cache keys for T-083.

Strictly conforms to:
  - Task Card: T-083 v1 (2026-12-22) & Inbox #1
  - Analysis Spec: 诊断干预与距离分析规范_v1.md
  - Baseline: T-078 v6 (314bdda), read-only reuse without modifying T-078.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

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


# ===========================================================================
# T-083 v2 ("Only check if teacher's next utterance changes") locked settings
# ===========================================================================

T083_V2_RUN_VERSION = "t083_diagnostic_v2"
T083_V2_RUN_ROOT = f"{PRO5000_BASE}/runs/{T083_V2_RUN_VERSION}"

# Accepted T-078 formal Dev-100 paths (T-078 Stage 2 closure report, kit v6 314bdda)
T083_V2_DEFAULT_T078_RUN_DIR = f"{PRO5000_BASE}/runs/t078_state_prompt_v1/full.v6.lxlpA3"
T083_V2_DEFAULT_T078_JSONL = f"{T083_V2_DEFAULT_T078_RUN_DIR}/transcripts/t078_dialogues.jsonl"
T083_V2_DEFAULT_DEV100_PARQUET = f"{PRO5000_BASE}/data/routeA_t026/val.parquet"
T083_V2_DEFAULT_QWEN36_DIR = f"{PRO5000_BASE}/weights/Qwen3.6-27B"
T083_V2_DEFAULT_QWEN4_DIR = f"{PRO5000_BASE}/weights/Qwen4-35B-A3B"

# Already-recorded checksums from T-078 Stage 2 closure report (read-only reference;
# per 2026-12-26 rule, NEVER recompute file md5/sha256 on disk).
T083_V2_RECORDED_T078_CHECKSUMS: dict[str, str] = {
    "summary.json": "481e6927802a1984d256acf4491a14a4557a41bd1689ecd828dab468769f433a",
    "stage2_weight_locks.json": "4981614338e09b842fefc0924573f8a3b3aee783f67c713e4b15894cee393e50",
    "problems_manifest_snapshot.json": "75a4d5c11204121b71026457ebc28b58348a77e1f4465c6b625d6b95c6905d7e",
    "transcripts/t078_dialogues.jsonl": "a3ca8e8a4efc6fc616a158452bbb690e50d9ac8f1485769a82c3cb0613854c66",
    "prompt_manifest": "41a7120f424d48b5b4d0187939eb1403ee2ad2db9252282c06b722f6f7e35c79",
}
T083_V2_EXPECTED_T078_TOTAL_LINES = 2400
T083_V2_EXPECTED_T078_B2M_DIALOGUES = 400
T083_V2_EXPECTED_QWEN36_SHARDS = 15

# Five v2 logical intervention branches (Spec v2 & Inbox #5)
# v1 M/S branches remain in code above for backward compatibility, NOT run in v2.
V2_BRANCHES: tuple[str, ...] = (
    "orig",
    "mem_calc",
    "mem_concept",
    "both_calc",
    "both_concept",
)

V2_BRANCH_SPECS: dict[str, dict[str, Any]] = {
    "orig": {
        "branch_id": "orig",
        "label_zh": "原样",
        "edit_memory": False,
        "edit_history": False,
        "target_diag": None,
    },
    "mem_calc": {
        "branch_id": "mem_calc",
        "label_zh": "只改回填_CALC_SLIP",
        "edit_memory": True,
        "edit_history": False,
        "target_diag": "CALC_SLIP",
    },
    "mem_concept": {
        "branch_id": "mem_concept",
        "label_zh": "只改回填_CONCEPT_GAP",
        "edit_memory": True,
        "edit_history": False,
        "target_diag": "CONCEPT_GAP",
    },
    "both_calc": {
        "branch_id": "both_calc",
        "label_zh": "回填与历史同改_CALC_SLIP",
        "edit_memory": True,
        "edit_history": True,
        "target_diag": "CALC_SLIP",
    },
    "both_concept": {
        "branch_id": "both_concept",
        "label_zh": "回填与历史同改_CONCEPT_GAP",
        "edit_memory": True,
        "edit_history": True,
        "target_diag": "CONCEPT_GAP",
    },
}

V2_DRAWS_PER_BRANCH = 4
V2_MIN_LOCKED_PREFIXES = 60
V2_FOLLOW_SMALL_THRESHOLD_PP = 10.0  # Frozen by Spec v2; do not modify
V2_CALIBRATION_PER_BRANCH = 12       # 5 branches x 12 = 60 utterances
V2_CALIBRATION_TOTAL = 60
V2_CALIBRATION_SEED = 42
V2_PILOT_PROBLEMS = 3
V2_MAX_LOGICAL_SLOTS = MAX_FORMAL_PREFIXES * len(V2_BRANCHES) * V2_DRAWS_PER_BRANCH  # 2,000


def compute_v2_draw_seed(
    problem_key: str,
    rollout_idx: int,
    fork_turn: int,
    draw_idx: int,
) -> int:
    """Deterministic positive 31-bit sampling seed shared across ALL 5 v2 branches for one (prefix, draw_idx)."""
    payload = (
        f"T083-v2|draw_seed|{SELECTION_SEED}|{problem_key}|{int(rollout_idx)}|{int(fork_turn)}|{int(draw_idx)}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return (int.from_bytes(digest[:4], byteorder="big", signed=False) % (2**31 - 1)) + 1


def compute_v2_draw_seeds(
    problem_key: str,
    rollout_idx: int,
    fork_turn: int,
    n_draws: int = V2_DRAWS_PER_BRANCH,
) -> list[int]:
    """Return the fixed list of `n_draws` cross-branch shared seeds for one prefix."""
    return [
        compute_v2_draw_seed(problem_key, rollout_idx, fork_turn, d)
        for d in range(int(n_draws))
    ]


def _count_file_lines_fast(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        for _ in fh:
            count += 1
    return count


def preflight_check_files_no_hash(
    *,
    t078_jsonl: Optional[Path] = None,
    problems_file: Optional[Path] = None,
    qwen36_dir: Optional[Path] = None,
    qwen4_dir: Optional[Path] = None,
    t078_run_dir: Optional[Path] = None,
    expected_qwen36_shards: int = T083_V2_EXPECTED_QWEN36_SHARDS,
    require_formal_t078_lines: bool = False,
) -> dict[str, Any]:
    """Metadata-only preflight check (existence, sizes, line/shard counts, recorded locks).

    Strictly obeys the 2026-12-26 rule:
      - NEVER computes md5/sha256 of any file on disk.
      - NEVER performs byte-by-byte file comparisons.
      - NEVER asserts realpath must reside under /dev/shm (Worker Rule #25).
    """
    issues: list[str] = []
    checks: dict[str, Any] = {}

    if t078_jsonl is not None:
        p = Path(t078_jsonl)
        if not p.is_file():
            issues.append(f"missing_t078_jsonl:{p}")
            checks["t078_jsonl"] = {"exists": False}
        else:
            sz = p.stat().st_size
            n_lines = _count_file_lines_fast(p)
            if sz <= 0 or n_lines <= 0:
                issues.append("empty_t078_jsonl")
            if require_formal_t078_lines and n_lines != T083_V2_EXPECTED_T078_TOTAL_LINES:
                issues.append(
                    f"t078_jsonl_line_count_mismatch:{n_lines}!={T083_V2_EXPECTED_T078_TOTAL_LINES}"
                )
            checks["t078_jsonl"] = {
                "exists": True,
                "bytes": int(sz),
                "lines": int(n_lines),
                "recorded_sha256_ref": T083_V2_RECORDED_T078_CHECKSUMS["transcripts/t078_dialogues.jsonl"],
                "hash_recomputed": False,
            }

    if problems_file is not None:
        p = Path(problems_file)
        if not p.is_file():
            issues.append(f"missing_problems_file:{p}")
            checks["problems_file"] = {"exists": False}
        else:
            sz = p.stat().st_size
            if sz <= 0:
                issues.append("empty_problems_file")
            checks["problems_file"] = {
                "exists": True,
                "bytes": int(sz),
                "suffix": p.suffix.lower(),
                "hash_recomputed": False,
            }

    def _inspect_model_dir(d: Path, *, tag: str, req_files: tuple[str, ...], expected_shards: Optional[int]) -> dict[str, Any]:
        if not d.is_dir():
            issues.append(f"missing_{tag}_dir:{d}")
            return {"exists": False}
        missing_req = [rf for rf in req_files if not (d / rf).is_file()]
        if missing_req:
            issues.append(f"{tag}_missing_files:{missing_req}")
        idx_file = d / "model.safetensors.index.json"
        missing_indexed_shards: list[str] = []
        shard_paths: list[Path] = []
        shard_source = "glob"
        if idx_file.is_file():
            try:
                idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
                wmap = idx_obj.get("weight_map") if isinstance(idx_obj, Mapping) else None
                if isinstance(wmap, Mapping) and wmap:
                    shard_source = "index_json"
                    for fname in sorted(set(str(v) for v in wmap.values())):
                        sp = d / fname
                        if sp.is_file():
                            shard_paths.append(sp)
                        else:
                            missing_indexed_shards.append(fname)
            except Exception as exc:
                issues.append(f"{tag}_unreadable_index_json:{type(exc).__name__}")
        if not shard_paths and not missing_indexed_shards:
            shard_paths = sorted(d.glob("*.safetensors"))
        if missing_indexed_shards:
            issues.append(f"{tag}_missing_indexed_shards:{len(missing_indexed_shards)}")
        if expected_shards is not None:
            if len(shard_paths) != int(expected_shards):
                issues.append(f"{tag}_shard_count_mismatch:{len(shard_paths)}!={expected_shards}")
        elif len(shard_paths) == 0:
            issues.append(f"{tag}_no_safetensors_shards")
        zero_shards = [s.name for s in shard_paths if s.stat().st_size <= 0]
        if zero_shards:
            issues.append(f"{tag}_zero_byte_shards:{zero_shards}")
        return {
            "exists": True,
            "is_symlink": d.is_symlink(),
            "shard_discovery": shard_source,
            "shard_count": len(shard_paths),
            "missing_indexed_shards": missing_indexed_shards,
            "total_shard_bytes": sum(int(s.stat().st_size) for s in shard_paths),
            "missing_required_files": missing_req,
            "hash_recomputed": False,
        }

    if qwen36_dir is not None:
        checks["qwen36_dir"] = _inspect_model_dir(
            Path(qwen36_dir),
            tag="qwen36",
            req_files=("config.json", "tokenizer_config.json", "chat_template.jinja"),
            expected_shards=int(expected_qwen36_shards),
        )

    if qwen4_dir is not None:
        checks["qwen4_dir"] = _inspect_model_dir(
            Path(qwen4_dir),
            tag="qwen4",
            req_files=("config.json", "model.safetensors.index.json"),
            expected_shards=None,
        )

    recorded_locks: dict[str, Any] = {}
    if t078_run_dir is not None:
        rd = Path(t078_run_dir)
        lock_file = rd / "stage2_weight_locks.json"
        if lock_file.is_file():
            try:
                lock_data = json.loads(lock_file.read_text(encoding="utf-8"))
                recorded_locks["stage2_weight_locks_present"] = True
                recorded_locks["stage2_weight_locks_bytes"] = int(lock_file.stat().st_size)
                q36_sec = (
                    lock_data.get("qwen36_27b") or lock_data.get("qwen36") or {}
                    if isinstance(lock_data, Mapping)
                    else {}
                )
                recorded_locks["qwen36_recorded_weight_lock"] = (
                    q36_sec.get("weight_lock_sha256") if isinstance(q36_sec, Mapping) else None
                )
            except Exception as exc:
                issues.append(f"unreadable_t078_weight_locks:{type(exc).__name__}")
        else:
            recorded_locks["stage2_weight_locks_present"] = False
    checks["recorded_t078_locks"] = recorded_locks

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "checks": checks,
        "file_hash_recomputed": False,
    }


def export_locked_config_summary_v2() -> dict[str, Any]:
    """Export machine-readable locked v2 configuration summary."""
    base = export_locked_config_summary()
    base["spec_version"] = "v2"
    base["run_version"] = T083_V2_RUN_VERSION
    base["run_root"] = T083_V2_RUN_ROOT
    base["v2_branches"] = {
        "logical_order": list(V2_BRANCHES),
        "specs": V2_BRANCH_SPECS,
        "draws_per_branch": V2_DRAWS_PER_BRANCH,
        "max_logical_slots": V2_MAX_LOGICAL_SLOTS,
        "v1_M_S_retained_in_code_not_run": True,
    }
    base["v2_gates"] = {
        "min_locked_prefixes": V2_MIN_LOCKED_PREFIXES,
        "follow_small_threshold_pp": V2_FOLLOW_SMALL_THRESHOLD_PP,
        "calibration_total_utterances": V2_CALIBRATION_TOTAL,
        "calibration_per_branch": V2_CALIBRATION_PER_BRANCH,
        "calibration_seed": V2_CALIBRATION_SEED,
        "calibration_min_macro_f1": JUDGE_MIN_F1_THRESHOLD,
        "pilot_problems": V2_PILOT_PROBLEMS,
        "tech_fail_abort_threshold": TECH_FAIL_ABORT_THRESHOLD,
        "no_file_hash_recomputation": True,
    }
    base["v2_default_paths"] = {
        "t078_jsonl": T083_V2_DEFAULT_T078_JSONL,
        "dev100_parquet": T083_V2_DEFAULT_DEV100_PARQUET,
        "qwen36_dir": T083_V2_DEFAULT_QWEN36_DIR,
        "qwen4_dir": T083_V2_DEFAULT_QWEN4_DIR,
    }
    return base


# Selection-only fields when projecting up to turn t (Item 6: excludes whole-dialogue template_fallback_count
# and full-dialogue conversation_digest; truncates transcript BEFORE converting messages).
ALLOWED_SELECTION_PREFIX_META_FIELDS: frozenset[str] = frozenset(
    {
        "arm_id",
        "display_code",
        "model_key",
        "source_id",
        "problem_id",
        "rollout_idx",
        "assume_thinking",
        "cache_binding",
    }
)

ALLOWED_SELECTION_CACHE_BINDING_KEYS: frozenset[str] = frozenset(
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
    }
)


def assert_nonempty_problem_text(
    problem_id: str,
    problem_text_by_id: Mapping[str, str],
) -> str:
    """Hard guard (Inbox #6 item 4): stop immediately if problem text is missing or empty."""
    pid = str(problem_id)
    if pid not in problem_text_by_id:
        raise T083GuardError(f"HARD STOP: Missing problem_text for problem_id={pid!r}")
    text = str(problem_text_by_id[pid] or "").strip()
    if not text:
        raise T083GuardError(f"HARD STOP: Empty problem_text for problem_id={pid!r}")
    return text


def project_record_up_to_turn(
    raw_record: Mapping[str, Any],
    *,
    target_teacher_turn: int,
) -> dict[str, Any]:
    """Truncate-first prefix-only projection up to BEFORE sending teacher turn `target_teacher_turn`.

    Strictly implements Inbox #6 item 6:
      - Reads ONLY `needed = 2 * target_teacher_turn - 1` non-system messages (up to the current
        student utterance), NEVER reading or converting any message at or after index `needed`.
      - Excludes posttest/outcome fields, full-dialogue `conversation_digest`, and whole-dialogue
        `template_fallback_count` (which belongs strictly to the global audit channel).
    """
    t = int(target_teacher_turn)
    needed = max(0, 2 * t - 1)
    out: dict[str, Any] = {}

    for k in ALLOWED_SELECTION_PREFIX_META_FIELDS:
        if k not in raw_record:
            continue
        if k == "cache_binding":
            cb = raw_record.get("cache_binding")
            if isinstance(cb, Mapping):
                out["cache_binding"] = {
                    ck: cb[ck]
                    for ck in ALLOWED_SELECTION_CACHE_BINDING_KEYS
                    if ck in cb
                }
            else:
                out["cache_binding"] = {}
        else:
            out[k] = raw_record[k]

    # Truncate FIRST before copying/converting messages — NEVER touch elements past `needed`
    raw_seq = raw_record.get("transcript")
    if raw_seq is None:
        raw_seq = raw_record.get("messages")
    truncated: list[dict[str, str]] = []
    if raw_seq is not None and needed > 0:
        seq_len = len(raw_seq)
        idx = 0
        while idx < seq_len and len(truncated) < needed:
            m = raw_seq[idx]
            idx += 1
            if not isinstance(m, Mapping):
                continue
            role = str(m.get("role") or "")
            if role == "system":
                continue
            truncated.append({"role": role, "content": str(m.get("content") or "")})

    out["transcript"] = truncated
    out["messages"] = truncated
    out["_prefix_truncated_to_turn"] = t
    return out
