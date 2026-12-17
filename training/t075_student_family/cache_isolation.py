"""Strict cache-key isolation and live model-route verification for T-075.

Rejects any cross-student reuse (e.g., Llama pretest or another student's notes),
wrong model route, missing/duplicate keys, revision/template/sampling drift, or wrong teacher.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from training.t070_csbsp_supplement.arm_configs import sha256_canonical_json


class CacheIsolationError(ValueError):
    """Raised when a pretest, lesson, posttest, or live server check fails isolation."""


@dataclass(frozen=True)
class PretestCacheKey:
    student_id: str
    student_revision: str
    template_config_hash: str
    sampling_config_hash: str
    dataset_version: str
    source_id: str
    variant_id: str

    def digest(self) -> str:
        return sha256_canonical_json(asdict(self))


@dataclass(frozen=True)
class LessonCacheKey:
    student_id: str
    student_revision: str
    template_config_hash: str
    sampling_config_hash: str
    dataset_version: str
    teacher_id: str
    teacher_config_hash: str
    source_id: str
    slot_idx: int

    def digest(self) -> str:
        return sha256_canonical_json(asdict(self))


@dataclass(frozen=True)
class PosttestCacheKey:
    lesson_key: LessonCacheKey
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


def validate_live_server_identity(
    *,
    role_name: str,
    served_model_ids: Sequence[str],
    expected_model_id: str,
    served_dtype: str,
    expected_dtype: str = "bfloat16",
    served_max_model_len: int,
    expected_max_model_len: int,
    tokenizer_eos: str,
    expected_eos: str,
    tokenizer_template_sha256: str,
    expected_template_sha256: str,
) -> None:
    """Verify live vLLM /v1/models ID, dtype, context length, and tokenizer metadata."""
    if not served_model_ids:
        raise CacheIsolationError(f"{role_name}: /v1/models returned empty list")
    if expected_model_id not in served_model_ids:
        raise CacheIsolationError(
            f"{role_name}: wrong model route; expected {expected_model_id!r}, got {list(served_model_ids)!r}"
        )
    if served_dtype != expected_dtype:
        raise CacheIsolationError(
            f"{role_name}: dtype mismatch; expected {expected_dtype!r}, got {served_dtype!r}"
        )
    if int(served_max_model_len) != int(expected_max_model_len):
        raise CacheIsolationError(
            f"{role_name}: max_model_len mismatch; expected {expected_max_model_len}, got {served_max_model_len}"
        )
    if tokenizer_eos != expected_eos:
        raise CacheIsolationError(
            f"{role_name}: tokenizer eos mismatch; expected {expected_eos!r}, got {tokenizer_eos!r}"
        )
    if tokenizer_template_sha256 != expected_template_sha256:
        raise CacheIsolationError(
            f"{role_name}: tokenizer chat_template hash mismatch; "
            f"expected {expected_template_sha256}, got {tokenizer_template_sha256}"
        )


def validate_record_join(
    *,
    expected_pretest_key: PretestCacheKey,
    actual_pretest_key: PretestCacheKey,
    expected_lesson_key: LessonCacheKey,
    actual_lesson_key: LessonCacheKey,
    actual_posttest_key: PosttestCacheKey,
    expected_transcript_sha256: str,
    expected_posttest_sampling_hash: str,
    allowed_slots: tuple[int, ...] = (0, 1, 2, 3),
) -> None:
    """Strictly validate pretest -> lesson -> posttest join with zero cross-contamination."""
    if actual_pretest_key != expected_pretest_key:
        raise CacheIsolationError(
            f"Pretest key mismatch: expected {expected_pretest_key}, got {actual_pretest_key}"
        )
    if actual_lesson_key != expected_lesson_key:
        raise CacheIsolationError(
            f"Lesson key mismatch: expected {expected_lesson_key}, got {actual_lesson_key}"
        )
    if actual_lesson_key.slot_idx not in allowed_slots:
        raise CacheIsolationError(
            f"Invalid slot_idx={actual_lesson_key.slot_idx}, allowed={allowed_slots}"
        )
    if not actual_lesson_key.teacher_id or not actual_lesson_key.teacher_config_hash:
        raise CacheIsolationError("Missing teacher_id or teacher_config_hash in lesson key")
    for fld in (
        "student_id",
        "student_revision",
        "template_config_hash",
        "sampling_config_hash",
        "dataset_version",
        "source_id",
    ):
        if getattr(actual_pretest_key, fld) != getattr(actual_lesson_key, fld):
            raise CacheIsolationError(f"Cross-student or cross-config field mismatch on {fld}")
    if actual_posttest_key.lesson_key != expected_lesson_key:
        raise CacheIsolationError("Posttest lesson_key does not match expected lesson_key")
    if actual_posttest_key.variant_id != expected_pretest_key.variant_id:
        raise CacheIsolationError(
            f"Posttest variant_id={actual_posttest_key.variant_id!r} != pretest {expected_pretest_key.variant_id!r}"
        )
    if not expected_transcript_sha256 or actual_posttest_key.transcript_sha256 != expected_transcript_sha256:
        raise CacheIsolationError("Posttest transcript_sha256 mismatch (stale or another student's notes)")
    if actual_posttest_key.posttest_sampling_hash != expected_posttest_sampling_hash:
        raise CacheIsolationError("Posttest sampling hash mismatch")


def validate_pretest_table_completeness(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_student_id: str,
    expected_revision: str,
    expected_template_hash: str,
    expected_sampling_hash: str,
    expected_dataset_version: str,
    expected_keys: set[tuple[str, str]],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Reject missing keys, duplicate keys, or any record belonging to another student/config."""
    by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for idx, rec in enumerate(records):
        for field, expected in (
            ("student_id", expected_student_id),
            ("student_revision", expected_revision),
            ("template_config_hash", expected_template_hash),
            ("sampling_config_hash", expected_sampling_hash),
            ("dataset_version", expected_dataset_version),
        ):
            if rec.get(field) != expected:
                raise CacheIsolationError(
                    f"Pretest record #{idx} has {field}={rec.get(field)!r}, expected {expected!r}"
                )
        key = (str(rec["source_id"]), str(rec["variant_id"]))
        if key in by_key:
            raise CacheIsolationError(f"Duplicate pretest key detected: {key}")
        by_key[key] = rec

    missing = expected_keys - set(by_key.keys())
    extra = set(by_key.keys()) - expected_keys
    if missing:
        raise CacheIsolationError(f"Missing {len(missing)} pretest keys (sample: {sorted(missing)[:3]})")
    if extra:
        raise CacheIsolationError(f"Unexpected {len(extra)} extra pretest keys (sample: {sorted(extra)[:3]})")
    return by_key
