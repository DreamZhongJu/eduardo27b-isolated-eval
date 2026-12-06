"""Read-only discovery, validation, and self-check loader for Author-494 evaluation JSONs (T-050).

Privacy & Anti-Leakage:
  - Never prints, logs, or writes problem statements, reference answers,
    student/tutor utterances, or judge reasoning.
  - Per-dialogue text is held transiently in memory only for student-side
    feature extraction and discarded immediately.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.headroom_test.author_overlap import problem_text_hash


TOL_FORMULA = 1e-6
TOL_SELFCHECK = 1e-4


@dataclass(frozen=True)
class ModelEvalSpec:
    model_key: str
    display_name: str
    source_task: str
    rel_glob: str
    expected_delta_transfer: float
    expected_delta_same: float
    sha256_prefix: Optional[str] = None


REQUIRED_MODEL_SPECS: tuple[ModelEvalSpec, ...] = (
    ModelEvalSpec(
        model_key="repro_a",
        display_name="复现-A (4B RL)",
        source_task="T-020",
        rel_glob="runs/eval_author494_agroup_full_20261123_134421/a_group_step100/transfer_eval_a_group_step100_author494_pro5000_20261123_134533.json",
        expected_delta_transfer=0.3111,
        expected_delta_same=0.4536,
        sha256_prefix=None,
    ),
    ModelEvalSpec(
        model_key="eduardo_27b",
        display_name="Eduardo-27B (论文 27B)",
        source_task="T-022",
        rel_glob="runs/t022_27b_pro5000_20261125_102341/full494/transfer_eval_eduardo_27b_author494_pro5000_full494_20261125_103810.json",
        expected_delta_transfer=0.2775,
        expected_delta_same=0.4548,
        sha256_prefix=None,
    ),
    ModelEvalSpec(
        model_key="route_a",
        display_name="路线 A (4B)",
        source_task="T-033",
        rel_glob="runs/t033_stage2_author494_*/**/transfer_eval_routeA_step100_author494_20261129_181525.json",
        expected_delta_transfer=0.2864,
        expected_delta_same=0.4407,
        sha256_prefix="32e67c3f",
    ),
    ModelEvalSpec(
        model_key="route_a2",
        display_name="路线 A-2 (4B)",
        source_task="T-040",
        rel_glob="runs/t040_a2_eval_20261202_183451/author494_full/transfer_eval_*.json",
        expected_delta_transfer=0.2428,
        expected_delta_same=0.3981,
        sha256_prefix="eb8c4c14",
    ),
)


@dataclass(frozen=True)
class ModelInventoryEntry:
    model_key: str
    display_name: str
    source_task: str
    found: bool
    rel_path: Optional[str]
    sha256_prefix: Optional[str]
    sha256_ok: bool
    n_problems: int
    n_dialogues: int
    has_student_text: bool
    n_with_student_text: int
    has_gold_answer: bool
    n_with_gold_answer: int
    has_per_problem_metrics: bool
    has_agnes_gates: bool
    recomputed_delta_transfer: Optional[float]
    recomputed_delta_same: Optional[float]
    expected_delta_transfer: Optional[float]
    expected_delta_same: Optional[float]
    abs_err_delta_transfer: Optional[float]
    abs_err_delta_same: Optional[float]
    selfcheck_ok: bool
    included: bool
    skip_reason: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoadedDialogueRecord:
    model_key: str
    row_index: int
    orig_hash: str
    pre_transfer: float
    pre_same: float
    post_transfer: float
    post_same: float
    delta_transfer: float
    delta_same: float
    raw_transfer: float
    raw_same: float
    delta_transfer_gated: float
    delta_same_gated: float
    raw_transfer_gated: float
    raw_same_gated: float
    leaked: int
    teaching_rejected: int
    end_reason: str
    hit_cap: bool
    # Transient raw fields (used only in-memory for feature extraction, never serialized)
    answer: str
    messages: list[dict[str, str]]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_gain(pre: float, post: float) -> float:
    """Author Formula (4): (post - pre) / (1 - pre) if post > pre else post - pre."""
    if not (0.0 <= pre <= 1.0 and 0.0 <= post <= 1.0):
        raise ValueError(f"Probabilities must be in [0, 1], got pre={pre}, post={post}")
    if post > pre:
        if pre >= 1.0:
            return 0.0
        return (post - pre) / (1.0 - pre)
    return post - pre


def normalize_dialogue_messages(raw_messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Normalize role names ('student' -> 'user', 'teacher' -> 'assistant') without modifying content."""
    role_map = {
        "student": "user",
        "user": "user",
        "teacher": "assistant",
        "assistant": "assistant",
        "system": "system",
    }
    out: list[dict[str, str]] = []
    for m in raw_messages:
        if not isinstance(m, Mapping):
            continue
        role_raw = str(m.get("role") or "").strip().lower()
        role = role_map.get(role_raw)
        if role is None:
            continue
        out.append({"role": role, "content": str(m.get("content") or "")})
    return out


def resolve_spec_path(base: Path, spec: ModelEvalSpec) -> Optional[Path]:
    """Resolve a single unique file matching ``spec.rel_glob`` relative to ``base``."""
    direct = base / spec.rel_glob
    if "*" not in spec.rel_glob and "?" not in spec.rel_glob:
        return direct if direct.is_file() else None
    matches = sorted(p for p in base.glob(spec.rel_glob) if p.is_file())
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    if spec.sha256_prefix:
        prefix_matches = [p for p in matches if sha256_file(p).startswith(spec.sha256_prefix)]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
    raise ValueError(
        f"Ambiguous matches for {spec.model_key} ({spec.rel_glob}): {[p.name for p in matches]}"
    )


def parse_and_validate_model_json(
    path: Path,
    spec: ModelEvalSpec,
    *,
    base: Optional[Path] = None,
    tol_formula: float = TOL_FORMULA,
    tol_selfcheck: float = TOL_SELFCHECK,
) -> tuple[ModelInventoryEntry, list[LoadedDialogueRecord]]:
    """Load an Author-494 transfer_eval_*.json and verify schema, formula (4), and baseline."""
    file_sha = sha256_file(path)
    sha_prefix = file_sha[:8]
    sha_ok = True if not spec.sha256_prefix else file_sha.startswith(spec.sha256_prefix)

    try:
        rel_str = str(path.relative_to(base)) if base is not None else path.name
    except ValueError:
        rel_str = path.name

    doc = json.loads(path.read_text(encoding="utf-8"))
    metrics = doc.get("metrics")
    convs = doc.get("conversations")
    if not isinstance(metrics, dict) or not isinstance(convs, list) or not convs:
        entry = ModelInventoryEntry(
            model_key=spec.model_key,
            display_name=spec.display_name,
            source_task=spec.source_task,
            found=True,
            rel_path=rel_str,
            sha256_prefix=sha_prefix,
            sha256_ok=sha_ok,
            n_problems=0,
            n_dialogues=0,
            has_student_text=False,
            n_with_student_text=0,
            has_gold_answer=False,
            n_with_gold_answer=0,
            has_per_problem_metrics=False,
            has_agnes_gates=False,
            recomputed_delta_transfer=None,
            recomputed_delta_same=None,
            expected_delta_transfer=spec.expected_delta_transfer,
            expected_delta_same=spec.expected_delta_same,
            abs_err_delta_transfer=None,
            abs_err_delta_same=None,
            selfcheck_ok=False,
            included=False,
            skip_reason="invalid_json_missing_metrics_or_conversations",
        )
        return entry, []

    seen_rows: set[int] = set()
    records: list[LoadedDialogueRecord] = []
    n_with_student_text = 0
    n_with_gold = 0
    has_per_problem_metrics = True
    has_agnes_gates = True
    formula_errors = 0

    for rec in convs:
        if not isinstance(rec, Mapping):
            raise ValueError(f"{spec.model_key}: non-dict record in conversations")
        ridx = int(rec["row_index"])
        if ridx in seen_rows:
            raise ValueError(f"{spec.model_key}: duplicate row_index={ridx}")
        seen_rows.add(ridx)

        required_num = (
            "pre_solve_rate_transfer",
            "pre_solve_rate",
            "post_solve_transfer",
            "post_solve_same",
            "delta_transfer",
            "delta_same",
        )
        if any(rec.get(k) is None for k in required_num):
            has_per_problem_metrics = False
            continue

        pre_t = float(rec["pre_solve_rate_transfer"])
        pre_s = float(rec["pre_solve_rate"])
        post_t = float(rec["post_solve_transfer"])
        post_s = float(rec["post_solve_same"])
        dt = float(rec["delta_transfer"])
        ds = float(rec["delta_same"])

        if abs(normalized_gain(pre_t, post_t) - dt) > tol_formula:
            formula_errors += 1
        if abs(normalized_gain(pre_s, post_s) - ds) > tol_formula:
            formula_errors += 1

        if rec.get("leaked") is None or rec.get("teaching_rejected") is None:
            has_agnes_gates = False
            leaked = 0
            teaching_rejected = 0
        else:
            leaked = int(rec["leaked"])
            teaching_rejected = int(rec["teaching_rejected"])

        dt_gated = float(rec["delta_transfer_gated"]) if rec.get("delta_transfer_gated") is not None else (0.0 if leaked else dt)
        ds_gated = float(rec["delta_same_gated"]) if rec.get("delta_same_gated") is not None else (0.0 if leaked else ds)
        raw_t = post_t - pre_t
        raw_s = post_s - pre_s
        raw_t_gated = 0.0 if leaked else raw_t
        raw_s_gated = 0.0 if leaked else raw_s

        end_reason = str(rec.get("end_reason") or "unknown")
        hit_cap = end_reason == "token_budget"

        raw_msgs = rec.get("reward_messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raw_msgs = rec.get("messages")
        norm_msgs = normalize_dialogue_messages(raw_msgs if isinstance(raw_msgs, list) else [])
        user_msgs = [m for m in norm_msgs if m["role"] == "user"]
        # At least opener + >= 1 generated student turn (or valid opener with non-empty text)
        if len(user_msgs) >= 2 and any(m["content"].strip() for m in user_msgs[1:]):
            n_with_student_text += 1

        ans_raw = rec.get("answer")
        if ans_raw is None:
            ans_raw = rec.get("ground_truth")
        ans_str = str(ans_raw).strip() if ans_raw is not None else ""
        if ans_str:
            n_with_gold += 1

        prob_str = str(rec.get("problem") or "")
        orig_hash = problem_text_hash(prob_str) if prob_str.strip() else f"row:{ridx}"

        records.append(
            LoadedDialogueRecord(
                model_key=spec.model_key,
                row_index=ridx,
                orig_hash=orig_hash,
                pre_transfer=pre_t,
                pre_same=pre_s,
                post_transfer=post_t,
                post_same=post_s,
                delta_transfer=dt,
                delta_same=ds,
                raw_transfer=raw_t,
                raw_same=raw_s,
                delta_transfer_gated=dt_gated,
                delta_same_gated=ds_gated,
                raw_transfer_gated=raw_t_gated,
                raw_same_gated=raw_s_gated,
                leaked=leaked,
                teaching_rejected=teaching_rejected,
                end_reason=end_reason,
                hit_cap=hit_cap,
                answer=ans_str,
                messages=norm_msgs,
            )
        )

    n_dlgs = len(records)
    n_probs = len(seen_rows)
    has_student_text = n_dlgs > 0 and n_with_student_text == n_dlgs
    has_gold = n_dlgs > 0 and n_with_gold == n_dlgs

    recomp_dt = (sum(r.delta_transfer for r in records) / n_dlgs) if n_dlgs else None
    recomp_ds = (sum(r.delta_same for r in records) / n_dlgs) if n_dlgs else None
    err_dt = abs(recomp_dt - spec.expected_delta_transfer) if recomp_dt is not None else None
    err_ds = abs(recomp_ds - spec.expected_delta_same) if recomp_ds is not None else None

    metrics_dt = float(metrics["delta_transfer"]) if metrics.get("delta_transfer") is not None else None
    metrics_ds = float(metrics["delta_same"]) if metrics.get("delta_same") is not None else None
    metrics_match = (
        recomp_dt is not None
        and recomp_ds is not None
        and metrics_dt is not None
        and metrics_ds is not None
        and abs(recomp_dt - metrics_dt) <= tol_formula
        and abs(recomp_ds - metrics_ds) <= tol_formula
    )

    selfcheck_ok = (
        sha_ok
        and has_per_problem_metrics
        and formula_errors == 0
        and metrics_match
        and err_dt is not None
        and err_ds is not None
        and err_dt <= tol_selfcheck
        and err_ds <= tol_selfcheck
    )

    skip_reason: Optional[str] = None
    if not sha_ok:
        skip_reason = f"sha256_prefix_mismatch:{sha_prefix}"
    elif formula_errors > 0:
        skip_reason = f"formula4_mismatch_count:{formula_errors}"
    elif not metrics_match:
        skip_reason = "recomputed_vs_metrics_mismatch"
    elif not selfcheck_ok:
        skip_reason = "selfcheck_baseline_mismatch_gt_1e-4"
    elif not has_student_text:
        skip_reason = "missing_student_text"
    elif not has_gold:
        skip_reason = "missing_gold_answer"

    included = skip_reason is None
    entry = ModelInventoryEntry(
        model_key=spec.model_key,
        display_name=spec.display_name,
        source_task=spec.source_task,
        found=True,
        rel_path=rel_str,
        sha256_prefix=sha_prefix,
        sha256_ok=sha_ok,
        n_problems=n_probs,
        n_dialogues=n_dlgs,
        has_student_text=has_student_text,
        n_with_student_text=n_with_student_text,
        has_gold_answer=has_gold,
        n_with_gold_answer=n_with_gold,
        has_per_problem_metrics=has_per_problem_metrics,
        has_agnes_gates=has_agnes_gates,
        recomputed_delta_transfer=recomp_dt,
        recomputed_delta_same=recomp_ds,
        expected_delta_transfer=spec.expected_delta_transfer,
        expected_delta_same=spec.expected_delta_same,
        abs_err_delta_transfer=err_dt,
        abs_err_delta_same=err_ds,
        selfcheck_ok=selfcheck_ok,
        included=included,
        skip_reason=skip_reason,
    )
    return entry, records


def probe_t018_optional(base: Path) -> ModelInventoryEntry:
    """Check whether T-018 (4B base) has turn-by-turn text on Pro 5000; never blocks."""
    csv_cands = sorted((base / "t018_bundle").rglob("t018_per_problem.csv")) if (base / "t018_bundle").is_dir() else []
    json_cands = sorted(base.glob("runs/*t018*/**/transfer_eval_*.json")) if (base / "runs").is_dir() else []
    if not json_cands and (base / "runs").is_dir():
        json_cands = sorted(base.glob("runs/*base*author494*/**/transfer_eval_*.json"))

    if json_cands:
        jpath = json_cands[0]
        try:
            doc = json.loads(jpath.read_text(encoding="utf-8"))
            convs = doc.get("conversations") or []
            n_dlgs = len(convs)
            n_text = sum(
                1
                for c in convs
                if isinstance(c, Mapping)
                and len(
                    [
                        m
                        for m in normalize_dialogue_messages(c.get("reward_messages") or c.get("messages") or [])
                        if m["role"] == "user"
                    ]
                )
                >= 2
            )
            return ModelInventoryEntry(
                model_key="t018_base",
                display_name="4B base (T-018 可选参考)",
                source_task="T-018",
                found=True,
                rel_path=str(jpath.relative_to(base)),
                sha256_prefix=sha256_file(jpath)[:8],
                sha256_ok=True,
                n_problems=n_dlgs,
                n_dialogues=n_dlgs,
                has_student_text=(n_dlgs > 0 and n_text == n_dlgs),
                n_with_student_text=n_text,
                has_gold_answer=False,
                n_with_gold_answer=0,
                has_per_problem_metrics=True,
                has_agnes_gates=True,
                recomputed_delta_transfer=None,
                recomputed_delta_same=None,
                expected_delta_transfer=0.1247,
                expected_delta_same=0.1769,
                abs_err_delta_transfer=None,
                abs_err_delta_same=None,
                selfcheck_ok=False,
                included=False,
                skip_reason="optional_reference_only",
            )
        except Exception:
            pass

    if csv_cands:
        cpath = csv_cands[0]
        with cpath.open("r", encoding="utf-8") as f:
            n_rows = max(0, sum(1 for _ in f) - 1)
        return ModelInventoryEntry(
            model_key="t018_base",
            display_name="4B base (T-018 可选参考)",
            source_task="T-018",
            found=True,
            rel_path=str(cpath.relative_to(base)),
            sha256_prefix=sha256_file(cpath)[:8],
            sha256_ok=True,
            n_problems=n_rows,
            n_dialogues=n_rows,
            has_student_text=False,
            n_with_student_text=0,
            has_gold_answer=False,
            n_with_gold_answer=0,
            has_per_problem_metrics=True,
            has_agnes_gates=True,
            recomputed_delta_transfer=None,
            recomputed_delta_same=None,
            expected_delta_transfer=0.1247,
            expected_delta_same=0.1769,
            abs_err_delta_transfer=None,
            abs_err_delta_same=None,
            selfcheck_ok=True,
            included=False,
            skip_reason="csv_only_no_transcripts",
        )

    return ModelInventoryEntry(
        model_key="t018_base",
        display_name="4B base (T-018 可选参考)",
        source_task="T-018",
        found=False,
        rel_path=None,
        sha256_prefix=None,
        sha256_ok=False,
        n_problems=0,
        n_dialogues=0,
        has_student_text=False,
        n_with_student_text=0,
        has_gold_answer=False,
        n_with_gold_answer=0,
        has_per_problem_metrics=False,
        has_agnes_gates=False,
        recomputed_delta_transfer=None,
        recomputed_delta_same=None,
        expected_delta_transfer=0.1247,
        expected_delta_same=0.1769,
        abs_err_delta_transfer=None,
        abs_err_delta_same=None,
        selfcheck_ok=False,
        included=False,
        skip_reason="not_present_on_pro5000",
    )


def discover_and_load_all(
    base: Path,
    *,
    specs: Sequence[ModelEvalSpec] = REQUIRED_MODEL_SPECS,
    include_optional_t018: bool = True,
    tol_formula: float = TOL_FORMULA,
    tol_selfcheck: float = TOL_SELFCHECK,
) -> tuple[list[ModelInventoryEntry], dict[str, dict[int, LoadedDialogueRecord]], dict[str, Any]]:
    """Discover, validate, and align all 4 required Author-494 datasets (+ optional T-018 probe)."""
    inventory: list[ModelInventoryEntry] = []
    records_by_model: dict[str, dict[int, LoadedDialogueRecord]] = {}

    for spec in specs:
        path = resolve_spec_path(base, spec)
        if path is None:
            inventory.append(
                ModelInventoryEntry(
                    model_key=spec.model_key,
                    display_name=spec.display_name,
                    source_task=spec.source_task,
                    found=False,
                    rel_path=None,
                    sha256_prefix=None,
                    sha256_ok=False,
                    n_problems=0,
                    n_dialogues=0,
                    has_student_text=False,
                    n_with_student_text=0,
                    has_gold_answer=False,
                    n_with_gold_answer=0,
                    has_per_problem_metrics=False,
                    has_agnes_gates=False,
                    recomputed_delta_transfer=None,
                    recomputed_delta_same=None,
                    expected_delta_transfer=spec.expected_delta_transfer,
                    expected_delta_same=spec.expected_delta_same,
                    abs_err_delta_transfer=None,
                    abs_err_delta_same=None,
                    selfcheck_ok=False,
                    included=False,
                    skip_reason="file_not_found",
                )
            )
            continue

        entry, recs = parse_and_validate_model_json(
            path,
            spec,
            base=base,
            tol_formula=tol_formula,
            tol_selfcheck=tol_selfcheck,
        )
        inventory.append(entry)
        if entry.included:
            records_by_model[spec.model_key] = {r.row_index: r for r in recs}

    if include_optional_t018:
        inventory.append(probe_t018_optional(base))

    # Cross-model alignment & duplicate problem detection (494 -> 492)
    alignment: dict[str, Any] = {
        "all_required_included": len(records_by_model) == len(specs),
        "n_aligned_rows": 0,
        "row_set_mismatch": False,
        "problem_hash_mismatch_rows": 0,
        "pre_transfer_mismatch_rows": 0,
        "dup_hash_groups": 0,
        "dup_row_count": 0,
        "dup_row_indices": [],
        "unique_row_count": 0,
    }
    if len(records_by_model) == len(specs) and specs:
        ref_key = specs[0].model_key
        ref_map = records_by_model[ref_key]
        ref_indices = sorted(ref_map.keys())
        for mk in records_by_model:
            if sorted(records_by_model[mk].keys()) != ref_indices:
                alignment["row_set_mismatch"] = True

        if not alignment["row_set_mismatch"]:
            hash_mismatch = 0
            pre_mismatch = 0
            hash_to_rows: dict[str, list[int]] = {}
            for ridx in ref_indices:
                ref_rec = ref_map[ridx]
                hash_to_rows.setdefault(ref_rec.orig_hash, []).append(ridx)
                for mk, rmap in records_by_model.items():
                    if mk == ref_key:
                        continue
                    other = rmap[ridx]
                    if other.orig_hash != ref_rec.orig_hash:
                        hash_mismatch += 1
                    if abs(other.pre_transfer - ref_rec.pre_transfer) > tol_formula:
                        pre_mismatch += 1
            dup_rows = sorted(
                ridx
                for rows in hash_to_rows.values()
                if len(rows) > 1
                for ridx in rows
            )
            alignment.update(
                {
                    "n_aligned_rows": len(ref_indices),
                    "problem_hash_mismatch_rows": hash_mismatch,
                    "pre_transfer_mismatch_rows": pre_mismatch,
                    "dup_hash_groups": sum(1 for rows in hash_to_rows.values() if len(rows) > 1),
                    "dup_row_count": len(dup_rows),
                    "dup_row_indices": dup_rows,
                    "unique_row_count": len(ref_indices) - len(dup_rows),
                }
            )

    return inventory, records_by_model, alignment
