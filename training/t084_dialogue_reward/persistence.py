"""Full-dialogue, per-trial, and training persistence with 0700/0600 permissions and resume."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .views_and_thinking import (
    build_posttest_masked_view,
    build_student_judge_view,
    build_turn_breakdowns,
    canonical_messages_sha256,
)

LessonKey = tuple[str, int, int, str, int]  # (run_id, step, prompt_slot, source_id, lesson_slot)
TrialKey = tuple[str, int, int, str, int, str, int, str, int]  # LessonKey + (arm, replicate, variant_id, trial_slot)


def ensure_dir_0700(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def set_file_0600(path: Path) -> None:
    os.chmod(path, 0o600)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LessonRecord:
    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    policy_version: str
    train_update_step: int | None
    lesson_fingerprint: str
    finish_reason: str
    num_turns: int
    eoc_used: bool
    hit_max_turns: bool
    empty_reply_turns: int
    original_solved: bool | None
    messages: list[dict[str, str]]  # FULL messages, never 800-char truncated
    turn_records: list[dict[str, Any]]
    masked_input_sha256: str
    masked_replay_version: str
    judge_votes: dict[str, Any]
    gate_status: str  # pass | reject_leak | reject_teaching | reject_both | tech_failed
    posttest_status: str  # complete | skipped_gate | tech_failed | incomplete
    efficiency: dict[str, Any]
    reward_breakdown: dict[str, Any]
    online_score: float
    record_status: str = "complete"  # complete | partial

    def key(self) -> LessonKey:
        return (self.run_id, self.step, self.prompt_slot, self.source_id, self.lesson_slot)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LessonRecord":
        return cls(**dict(d))


@dataclass
class PosttestTrialRecord:
    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    arm: str  # e.g. "author_16", "pair_8_8", "triple_5_6_5", "selfgen_16"
    replicate: int
    variant_id: str
    trial_slot: int
    origin: str  # paper_transfer | self_generated
    variant_version: str
    direction: str
    pre_correct: int
    pre_denom: int
    pre_rate: float
    pretest_version: str
    measured_gap: float | None
    allocation_n: int
    raw_response: str | None
    graded_correct: int | None  # 0 | 1 | None (when tech_failed)
    incorrect_format: bool
    tech_failed: bool
    request_id: str
    choice_index: int
    retries: int
    sampling_seed: int | None
    shared_sample_id: str | None

    def key(self) -> TrialKey:
        return (
            self.run_id,
            self.step,
            self.prompt_slot,
            self.source_id,
            self.lesson_slot,
            self.arm,
            self.replicate,
            self.variant_id,
            self.trial_slot,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PosttestTrialRecord":
        return cls(**dict(d))


@dataclass
class TrainingStepRecord:
    run_id: str
    step: int
    stage: str  # fixed_eval | train_3step | train_formal
    applicable: bool
    group_scores_raw: list[list[float]] | None = None
    group_advantages_unnorm: list[list[float]] | None = None
    valid_tokens: int | None = None
    active_groups: int | None = None
    policy_loss: float | None = None
    grad_norm: float | None = None
    lr: float | None = None
    update_applied: bool | None = None
    checkpoint_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TranscriptStore:
    """Sharded JSONL persistence store with 0700/0600 permissions, manifest, and safe resume."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = ensure_dir_0700(Path(run_dir))
        self.transcripts_dir = ensure_dir_0700(self.run_dir / "transcripts")
        self.trials_dir = ensure_dir_0700(self.run_dir / "posttest_trials")
        self.train_dir = ensure_dir_0700(self.run_dir / "training_steps")
        self.manifest_path = self.run_dir / "manifest.json"
        if not self.manifest_path.exists():
            self._write_manifest({"completed_shards": {}, "incomplete_shards": []})

    def _read_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, data: Mapping[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        set_file_0600(tmp)
        os.replace(tmp, self.manifest_path)

    def write_lessons_shard(
        self,
        shard_name: str,
        records: Sequence[LessonRecord],
        *,
        mark_complete: bool = True,
    ) -> dict[str, Any]:
        """Write a lesson shard, verify line count & sha256, and update manifest."""
        shard_path = self.transcripts_dir / f"{shard_name}.jsonl"
        manifest = self._read_manifest()
        if shard_name in manifest["completed_shards"]:
            raise FileExistsError(f"Refusing to overwrite completed shard: {shard_name}")

        seen_keys: set[LessonKey] = set()
        lines: list[str] = []
        for rec in records:
            k = rec.key()
            if k in seen_keys:
                raise ValueError(f"Duplicate lesson key in shard {shard_name}: {k}")
            seen_keys.add(k)
            lines.append(json.dumps(rec.to_dict(), ensure_ascii=False, separators=(",", ":")))

        shard_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        set_file_0600(shard_path)
        sha = file_sha256(shard_path)
        info = {
            "path": str(shard_path.relative_to(self.run_dir)),
            "lines": len(lines),
            "bytes": shard_path.stat().st_size,
            "sha256": sha,
            "status": "complete" if mark_complete else "incomplete",
        }
        if mark_complete:
            manifest["completed_shards"][shard_name] = info
            if shard_name in manifest["incomplete_shards"]:
                manifest["incomplete_shards"].remove(shard_name)
        else:
            if shard_name not in manifest["incomplete_shards"]:
                manifest["incomplete_shards"].append(shard_name)
        self._write_manifest(manifest)
        return info

    def write_trials_shard(
        self,
        shard_name: str,
        trials: Sequence[PosttestTrialRecord],
    ) -> dict[str, Any]:
        """Write post-test trials separately (never written back into classroom transcript)."""
        shard_path = self.trials_dir / f"{shard_name}.jsonl"
        seen: set[TrialKey] = set()
        lines: list[str] = []
        for tr in trials:
            k = tr.key()
            if k in seen:
                raise ValueError(f"Duplicate trial key in {shard_name}: {k}")
            seen.add(k)
            lines.append(json.dumps(tr.to_dict(), ensure_ascii=False, separators=(",", ":")))
        shard_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        set_file_0600(shard_path)
        return {
            "path": str(shard_path.relative_to(self.run_dir)),
            "lines": len(lines),
            "bytes": shard_path.stat().st_size,
            "sha256": file_sha256(shard_path),
        }

    def write_training_step(self, rec: TrainingStepRecord) -> Path:
        p = self.train_dir / f"step_{rec.step:05d}.json"
        p.write_text(json.dumps(rec.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        set_file_0600(p)
        return p

    def load_all_lessons(self, *, include_incomplete_shards: bool = False) -> tuple[list[LessonRecord], dict[str, Any]]:
        """Read back lessons, verify shard checksums, and report complete/partial/duplicate/missing counts."""
        manifest = self._read_manifest()
        lessons: list[LessonRecord] = []
        seen: set[LessonKey] = set()
        duplicates = 0
        partial_count = 0
        complete_count = 0
        corrupt_shards: list[str] = []

        shard_items = list(manifest["completed_shards"].items())
        if include_incomplete_shards:
            for sname in manifest.get("incomplete_shards", []):
                p = self.transcripts_dir / f"{sname}.jsonl"
                if p.exists():
                    shard_items.append((sname, {"path": str(p.relative_to(self.run_dir)), "sha256": None, "lines": None}))

        for sname, meta in shard_items:
            p = self.run_dir / meta["path"]
            if not p.exists():
                corrupt_shards.append(sname)
                continue
            if meta.get("sha256") is not None and file_sha256(p) != meta["sha256"]:
                corrupt_shards.append(sname)
                continue
            raw_lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if meta.get("lines") is not None and len(raw_lines) != meta["lines"]:
                corrupt_shards.append(sname)
                continue
            for ln in raw_lines:
                rec = LessonRecord.from_dict(json.loads(ln))
                k = rec.key()
                if k in seen:
                    duplicates += 1
                    continue
                seen.add(k)
                if rec.record_status == "complete":
                    complete_count += 1
                else:
                    partial_count += 1
                lessons.append(rec)

        summary = {
            "loaded": len(lessons),
            "complete": complete_count,
            "partial": partial_count,
            "duplicates": duplicates,
            "corrupt_shards": corrupt_shards,
            "completed_shard_names": sorted(manifest["completed_shards"].keys()),
            "incomplete_shard_names": list(manifest.get("incomplete_shards", [])),
        }
        return lessons, summary

    def verify_replay_from_disk(
        self,
        *,
        problems_by_source: Mapping[str, str],
        transfer_by_source: Mapping[str, str],
        enable_thinking: bool = True,
    ) -> dict[str, Any]:
        """Read back all complete lessons from disk and verify full-length content + masked replay hash."""
        lessons, load_summary = self.load_all_lessons(include_incomplete_shards=False)
        mismatches = 0
        verified = 0
        for rec in lessons:
            if rec.record_status != "complete":
                continue
            prob = problems_by_source[rec.source_id]
            tprob = transfer_by_source[rec.source_id]
            _, recomputed_sha = build_posttest_masked_view(
                rec.messages,
                problem=prob,
                transfer_problem=tprob,
                omit_teacher_turns=True,
                enable_thinking=enable_thinking,
            )
            if recomputed_sha != rec.masked_input_sha256:
                mismatches += 1
            else:
                verified += 1
        return {
            **load_summary,
            "replay_verified": verified,
            "replay_mismatches": mismatches,
        }


def make_lesson_fingerprint(messages: Sequence[Mapping[str, Any]]) -> str:
    return canonical_messages_sha256(messages)[:24]


def format_safe_summary_log(summary: Mapping[str, Any]) -> str:
    """Format a safe machine-readable summary with ZERO problem/answer/transcript text."""
    return json.dumps(summary, ensure_ascii=False, sort_keys=True)
