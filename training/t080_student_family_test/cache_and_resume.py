"""T-080 strict cache isolation, split-zone guard, duplicate/missing key detection, and resume.

Extends T-075 cache isolation by binding:
  - grading_version_hash (math-verify 0.8.0 + latex2sympy2-extended 1.10.2 + Qwen4-35B-A3B)
  - split_zone (dev100_yellow vs test500_red) to prevent Dev-100 / Test-500 contamination
  - strict resume that ONLY fills missing fixed slots and NEVER overwrites completed valid records
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from training.t070_csbsp_supplement.arm_configs import sha256_canonical_json
from training.t075_student_family.cache_isolation import (
    CacheIsolationError,
    validate_live_server_identity,
)


@dataclass(frozen=True)
class T080PretestKey:
    student_id: str
    student_revision: str
    template_config_hash: str
    sampling_config_hash: str
    grading_version_hash: str
    dataset_version: str
    split_zone: str
    source_id: str
    variant_id: str

    def digest(self) -> str:
        return sha256_canonical_json(asdict(self))


@dataclass(frozen=True)
class T080LessonKey:
    student_id: str
    student_revision: str
    template_config_hash: str
    sampling_config_hash: str
    grading_version_hash: str
    dataset_version: str
    split_zone: str
    teacher_id: str
    teacher_config_hash: str
    source_id: str
    slot_idx: int

    def digest(self) -> str:
        return sha256_canonical_json(asdict(self))


@dataclass(frozen=True)
class T080PosttestKey:
    lesson_key: T080LessonKey
    variant_id: str
    transcript_sha256: str
    posttest_sampling_hash: str

    def digest(self) -> str:
        return sha256_canonical_json(
            {
                "lesson_key": asdict(self.lesson_key),
                "variant_id": self.variant_id,
                "transcript_sha256": self.transcript_sha256,
                "posttest_sampling_hash": self.posttest_sampling_hash,
            }
        )


def validate_t080_pretest_table(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_student_id: str,
    expected_revision: str,
    expected_template_hash: str,
    expected_sampling_hash: str,
    expected_grading_hash: str,
    expected_dataset_version: str,
    expected_split_zone: str,
    expected_keys: set[tuple[str, str]],
    require_exact_k: int = 16,
) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Reject cross-student, dev/test mix, grading drift, duplicate keys, missing keys, or bad n_scored."""
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for idx, rec in enumerate(records):
        for field, expected in (
            ("student_id", expected_student_id),
            ("student_revision", expected_revision),
            ("template_config_hash", expected_template_hash),
            ("sampling_config_hash", expected_sampling_hash),
            ("grading_version_hash", expected_grading_hash),
            ("dataset_version", expected_dataset_version),
            ("split_zone", expected_split_zone),
        ):
            if rec.get(field) != expected:
                raise CacheIsolationError(
                    f"Pretest record #{idx} mismatch on {field}: got {rec.get(field)!r}, expected {expected!r}"
                )
        n_scored = int(rec.get("n_scored", -1))
        if n_scored != int(require_exact_k):
            raise CacheIsolationError(
                f"Pretest record #{idx} has n_scored={n_scored}, expected {require_exact_k}"
            )
        if int(rec.get("n_tech_failed", 0)) != 0:
            raise CacheIsolationError(
                f"Pretest record #{idx} has unresolved n_tech_failed={rec.get('n_tech_failed')}"
            )
        key = (str(rec["source_id"]), str(rec["variant_id"]))
        if key in by_key:
            raise CacheIsolationError(f"Duplicate pretest key: {key}")
        by_key[key] = rec

    missing = expected_keys - set(by_key.keys())
    extra = set(by_key.keys()) - expected_keys
    if missing:
        raise CacheIsolationError(f"Missing {len(missing)} pretest keys (sample={sorted(missing)[:3]})")
    if extra:
        raise CacheIsolationError(f"Unexpected {len(extra)} extra pretest keys (sample={sorted(extra)[:3]})")
    return by_key


def load_and_validate_resumable_dialogues(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_student_id: str,
    expected_revision: str,
    expected_template_hash: str,
    expected_sampling_hash: str,
    expected_grading_hash: str,
    expected_dataset_version: str,
    expected_split_zone: str,
    teacher_config_hashes: Mapping[str, str],
    expected_variants_by_source: Mapping[str, set[str]],
    allowed_slots: tuple[int, ...] = (0, 1, 2, 3),
    require_exact_k: int = 16,
) -> dict[tuple[str, str, int], Mapping[str, Any]]:
    """Validate persisted dialogue checkpoint records for safe resume.

    Rejects:
      - cross-student / cross-arm / dev-in-test contamination
      - duplicate (teacher_id, source_id, slot_idx) slots
      - invalid slot_idx or missing transcript_sha256
      - missing per_variant_posttest or missing/extra variant keys or n_scored != 16
    """
    completed: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for idx, rec in enumerate(records):
        for field, expected in (
            ("student_id", expected_student_id),
            ("student_revision", expected_revision),
            ("template_config_hash", expected_template_hash),
            ("sampling_config_hash", expected_sampling_hash),
            ("grading_version_hash", expected_grading_hash),
            ("dataset_version", expected_dataset_version),
            ("split_zone", expected_split_zone),
        ):
            if rec.get(field) != expected:
                raise CacheIsolationError(
                    f"Dialogue record #{idx} mismatch on {field}: got {rec.get(field)!r}, expected {expected!r}"
                )
        tid = str(rec.get("teacher_id") or "")
        if tid not in teacher_config_hashes:
            raise CacheIsolationError(f"Dialogue record #{idx} has unexpected teacher_id={tid!r}")
        if rec.get("teacher_config_hash") != teacher_config_hashes[tid]:
            raise CacheIsolationError(
                f"Dialogue record #{idx} teacher_config_hash mismatch for {tid}"
            )
        sid = str(rec.get("source_id") or "")
        if sid not in expected_variants_by_source:
            raise CacheIsolationError(f"Dialogue record #{idx} has unexpected source_id={sid!r}")
        slot_idx = int(rec.get("slot_idx", -1))
        if slot_idx not in allowed_slots:
            raise CacheIsolationError(f"Dialogue record #{idx} invalid slot_idx={slot_idx}")
        tsha = str(rec.get("transcript_sha256") or "")
        if len(tsha) != 64:
            raise CacheIsolationError(f"Dialogue record #{idx} invalid transcript_sha256={tsha!r}")

        pv = rec.get("per_variant_posttest")
        if not isinstance(pv, Mapping) or not pv:
            raise CacheIsolationError(f"Dialogue record #{idx} missing per_variant_posttest")
        exp_vars = expected_variants_by_source[sid]
        got_vars = set(pv.keys())
        if got_vars != exp_vars:
            raise CacheIsolationError(
                f"Dialogue record #{idx} variant set mismatch on {sid}: "
                f"missing={sorted(exp_vars - got_vars)}, extra={sorted(got_vars - exp_vars)}"
            )
        for vid, vrec in pv.items():
            if int(vrec.get("n_scored", -1)) != int(require_exact_k):
                raise CacheIsolationError(
                    f"Dialogue record #{idx} ({sid}, {vid}) n_scored={vrec.get('n_scored')} != {require_exact_k}"
                )
            if int(vrec.get("n_tech_failed", 0)) != 0:
                raise CacheIsolationError(
                    f"Dialogue record #{idx} ({sid}, {vid}) unresolved n_tech_failed={vrec.get('n_tech_failed')}"
                )

        slot_key = (tid, sid, slot_idx)
        if slot_key in completed:
            raise CacheIsolationError(f"Duplicate dialogue slot detected: {slot_key}")
        completed[slot_key] = rec
    return completed


def plan_resumable_pending_slots(
    full_schedule: Sequence[Mapping[str, Any]],
    completed_slots: Mapping[tuple[str, str, int], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return ONLY missing fixed slots from full_schedule without touching completed records."""
    pending: list[dict[str, Any]] = []
    for item in full_schedule:
        key = (str(item["teacher_id"]), str(item["source_id"]), int(item["slot_idx"]))
        if key not in completed_slots:
            pending.append(dict(item))
    return pending
