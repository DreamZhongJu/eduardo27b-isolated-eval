"""Full-dialogue, per-vote, per-trial, and training persistence with 0700/0600 manifest protection."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .reward_and_batching import recompute_eduardo_reward
from .views_and_thinking import build_posttest_masked_view, canonical_messages_sha256

LessonKey = tuple[str, int, int, str, int]
VoteKey = tuple[str, int, int, str, int, str, int]
TrialKey = tuple[str, int, int, str, int, str, int, str, int]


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
    messages: list[dict[str, str]]
    turn_records: list[dict[str, Any]]
    masked_input_sha256: str
    masked_replay_version: str
    judge_votes: dict[str, Any]
    gate_status: str
    posttest_status: str
    efficiency: dict[str, Any]
    reward_breakdown: dict[str, Any]
    online_score: float
    arm: str = "author_16"
    total_posttest_budget: int = 16
    record_status: str = "complete"

    def key(self) -> LessonKey:
        return (self.run_id, self.step, self.prompt_slot, self.source_id, self.lesson_slot)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LessonRecord":
        return cls(**dict(d))


@dataclass
class JudgeVoteRecord:
    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    criterion: str
    vote_slot: int
    decision: str | None
    raw_response: str | None
    tech_failed: bool
    request_id: str
    choice_index: int
    retries: int

    def key(self) -> VoteKey:
        return (
            self.run_id, self.step, self.prompt_slot, self.source_id,
            self.lesson_slot, self.criterion, self.vote_slot,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "JudgeVoteRecord":
        return cls(**dict(d))


@dataclass
class PosttestTrialRecord:
    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    arm: str
    replicate: int
    variant_id: str
    trial_slot: int
    origin: str
    variant_version: str
    direction: str
    pre_correct: int
    pre_denom: int
    pre_rate: float
    pretest_version: str
    measured_gap: float | None
    allocation_n: int
    raw_response: str | None
    graded_correct: int | None
    incorrect_format: bool
    tech_failed: bool
    request_id: str
    choice_index: int
    retries: int
    sampling_seed: int | None
    shared_sample_id: str | None

    def key(self) -> TrialKey:
        return (
            self.run_id, self.step, self.prompt_slot, self.source_id,
            self.lesson_slot, self.arm, self.replicate, self.variant_id, self.trial_slot,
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
    stage: str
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
    """Sharded JSONL store registering ALL artifact types in manifest.json with overwrite protection."""

    _KINDS = ("lessons", "judge_votes", "posttest_trials", "training_steps")

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = ensure_dir_0700(Path(run_dir))
        self.dirs = {
            "lessons": ensure_dir_0700(self.run_dir / "transcripts"),
            "judge_votes": ensure_dir_0700(self.run_dir / "judge_votes"),
            "posttest_trials": ensure_dir_0700(self.run_dir / "posttest_trials"),
            "training_steps": ensure_dir_0700(self.run_dir / "training_steps"),
        }
        self.transcripts_dir = self.dirs["lessons"]
        self.trials_dir = self.dirs["posttest_trials"]
        self.votes_dir = self.dirs["judge_votes"]
        self.train_dir = self.dirs["training_steps"]
        self.manifest_path = self.run_dir / "manifest.json"
        if not self.manifest_path.exists():
            self._write_manifest({
                k: {"completed_shards": {}, "incomplete_shards": []} for k in self._KINDS
            })

    def _read_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, data: Mapping[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        set_file_0600(tmp)
        os.replace(tmp, self.manifest_path)

    def _write_jsonl_shard(
        self, kind: str, shard_name: str, items: Sequence[Any], *, mark_complete: bool = True
    ) -> dict[str, Any]:
        manifest = self._read_manifest()
        sec = manifest[kind]
        if shard_name in sec["completed_shards"]:
            raise FileExistsError(f"Refusing to overwrite completed {kind} shard: {shard_name}")

        seen_keys: set[Any] = set()
        lines: list[str] = []
        for obj in items:
            k = obj.key()
            if k in seen_keys:
                raise ValueError(f"Duplicate {kind} key in shard {shard_name}: {k}")
            seen_keys.add(k)
            lines.append(json.dumps(obj.to_dict(), ensure_ascii=False, separators=(",", ":")))

        shard_path = self.dirs[kind] / f"{shard_name}.jsonl"
        tmp_path = shard_path.with_suffix(".jsonl.tmp")
        tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        set_file_0600(tmp_path)
        os.replace(tmp_path, shard_path)

        info = {
            "path": str(shard_path.relative_to(self.run_dir)),
            "lines": len(lines),
            "bytes": shard_path.stat().st_size,
            "sha256": file_sha256(shard_path),
            "status": "complete" if mark_complete else "incomplete",
        }
        if mark_complete:
            sec["completed_shards"][shard_name] = info
            if shard_name in sec["incomplete_shards"]:
                sec["incomplete_shards"].remove(shard_name)
        else:
            if shard_name not in sec["incomplete_shards"]:
                sec["incomplete_shards"].append(shard_name)
        self._write_manifest(manifest)
        return info

    def write_lessons_shard(
        self, shard_name: str, records: Sequence[LessonRecord], *, mark_complete: bool = True
    ) -> dict[str, Any]:
        return self._write_jsonl_shard("lessons", shard_name, records, mark_complete=mark_complete)

    def write_judge_votes_shard(
        self, shard_name: str, votes: Sequence[JudgeVoteRecord], *, mark_complete: bool = True
    ) -> dict[str, Any]:
        return self._write_jsonl_shard("judge_votes", shard_name, votes, mark_complete=mark_complete)

    def write_trials_shard(
        self, shard_name: str, trials: Sequence[PosttestTrialRecord], *, mark_complete: bool = True
    ) -> dict[str, Any]:
        return self._write_jsonl_shard("posttest_trials", shard_name, trials, mark_complete=mark_complete)

    def write_training_step(self, rec: TrainingStepRecord, *, mark_complete: bool = True) -> dict[str, Any]:
        shard_name = f"step_{rec.step:05d}"
        manifest = self._read_manifest()
        sec = manifest["training_steps"]
        if shard_name in sec["completed_shards"]:
            raise FileExistsError(f"Refusing to overwrite completed training step: {shard_name}")
        p = self.train_dir / f"{shard_name}.json"
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        set_file_0600(tmp)
        os.replace(tmp, p)
        info = {
            "path": str(p.relative_to(self.run_dir)),
            "lines": 1,
            "bytes": p.stat().st_size,
            "sha256": file_sha256(p),
            "status": "complete" if mark_complete else "incomplete",
        }
        if mark_complete:
            sec["completed_shards"][shard_name] = info
        self._write_manifest(manifest)
        return info

    def _load_kind(
        self, kind: str, cls: type, *, include_incomplete_shards: bool = False
    ) -> tuple[list[Any], dict[str, Any]]:
        manifest = self._read_manifest()
        sec = manifest[kind]
        items: list[Any] = []
        seen: set[Any] = set()
        duplicates = 0
        corrupt_shards: list[str] = []

        shard_items = list(sec["completed_shards"].items())
        if include_incomplete_shards:
            for sname in sec.get("incomplete_shards", []):
                p = self.dirs[kind] / f"{sname}.jsonl"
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
                obj = cls.from_dict(json.loads(ln))
                k = obj.key()
                if k in seen:
                    duplicates += 1
                    continue
                seen.add(k)
                items.append(obj)

        return items, {
            "kind": kind,
            "loaded": len(items),
            "duplicates": duplicates,
            "corrupt_shards": corrupt_shards,
            "completed_shards": sorted(sec["completed_shards"].keys()),
            "incomplete_shards": list(sec.get("incomplete_shards", [])),
        }

    def load_all_lessons(self, *, include_incomplete_shards: bool = False) -> tuple[list[LessonRecord], dict[str, Any]]:
        lessons, info = self._load_kind("lessons", LessonRecord, include_incomplete_shards=include_incomplete_shards)
        info["complete"] = sum(1 for r in lessons if r.record_status == "complete")
        info["partial"] = sum(1 for r in lessons if r.record_status != "complete")
        return lessons, info

    def load_all_judge_votes(self, *, include_incomplete_shards: bool = False) -> tuple[list[JudgeVoteRecord], dict[str, Any]]:
        return self._load_kind("judge_votes", JudgeVoteRecord, include_incomplete_shards=include_incomplete_shards)

    def load_all_trials(self, *, include_incomplete_shards: bool = False) -> tuple[list[PosttestTrialRecord], dict[str, Any]]:
        return self._load_kind("posttest_trials", PosttestTrialRecord, include_incomplete_shards=include_incomplete_shards)

    def reconstruct_and_verify_from_disk(
        self,
        *,
        planned_lesson_keys: Sequence[LessonKey],
        problems_by_source: Mapping[str, str],
        transfer_by_source: Mapping[str, str],
        pre_rate_by_source: Mapping[str, float],
        enable_thinking: bool = True,
        prompts_dir: Path | None = None,
    ) -> dict[str, Any]:
        lessons, l_info = self.load_all_lessons(include_incomplete_shards=False)
        votes, v_info = self.load_all_judge_votes(include_incomplete_shards=False)
        trials, t_info = self.load_all_trials(include_incomplete_shards=False)

        lessons_by_key = {r.key(): r for r in lessons if r.record_status == "complete"}
        votes_by_lesson: dict[tuple[LessonKey, str], dict[int, JudgeVoteRecord]] = {}
        for v in votes:
            lk = (v.run_id, v.step, v.prompt_slot, v.source_id, v.lesson_slot)
            votes_by_lesson.setdefault((lk, v.criterion), {})[v.vote_slot] = v

        trials_by_lesson: dict[LessonKey, dict[int, PosttestTrialRecord]] = {}
        for tr in trials:
            lk = (tr.run_id, tr.step, tr.prompt_slot, tr.source_id, tr.lesson_slot)
            trials_by_lesson.setdefault(lk, {})[tr.trial_slot] = tr

        planned_set = set(planned_lesson_keys)
        missing_lessons = sorted(planned_set - set(lessons_by_key))
        replay_mismatches = 0
        score_mismatches = 0
        max_abs_score_diff = 0.0
        missing_vote_lessons = 0
        missing_trial_lessons = 0

        for lk in sorted(lessons_by_key):
            rec = lessons_by_key[lk]
            _, recomputed_sha = build_posttest_masked_view(
                rec.messages,
                problem=problems_by_source[rec.source_id],
                transfer_problem=transfer_by_source[rec.source_id],
                omit_teacher_turns=True,
                enable_thinking=enable_thinking,
                prompts_dir=prompts_dir,
            )
            if recomputed_sha != rec.masked_input_sha256:
                replay_mismatches += 1

            nl_map = votes_by_lesson.get((lk, "no_leak"), {})
            tg_map = votes_by_lesson.get((lk, "teaching"), {})
            if sorted(nl_map.keys()) != [0, 1, 2] or sorted(tg_map.keys()) != [0, 1, 2]:
                missing_vote_lessons += 1
                continue
            nl_votes = [nl_map[i].decision for i in range(3)]
            tg_votes = [tg_map[i].decision for i in range(3)]

            if rec.posttest_status == "skipped_gate":
                pt_res = None
            else:
                tr_map = trials_by_lesson.get(lk, {})
                if sorted(tr_map.keys()) != list(range(rec.total_posttest_budget)):
                    missing_trial_lessons += 1
                    continue
                pt_res = [tr_map[i].graded_correct for i in range(rec.total_posttest_budget)]

            rb = rec.reward_breakdown
            recomp = recompute_eduardo_reward(
                messages=rec.messages,
                pre_solve_rate=pre_rate_by_source[rec.source_id],
                no_leak_votes=nl_votes,
                teaching_votes=tg_votes,
                posttest_results=pt_res,
                enable_thinking=enable_thinking,
                recorded_thinking_counts=rb.get("thinking_tokens_per_turn"),
                recorded_visible_counts=rb.get("visible_tokens_per_turn"),
                token_count_source=rb.get("token_count_source"),
            )
            diff = abs(recomp["score"] - rec.online_score)
            if diff > max_abs_score_diff:
                max_abs_score_diff = diff
            if diff > 1e-12:
                score_mismatches += 1

        return {
            "planned_lessons": len(planned_lesson_keys),
            "written_lessons": l_info["loaded"],
            "complete_lessons": l_info["complete"],
            "partial_lessons": l_info["partial"],
            "missing_lessons": len(missing_lessons),
            "duplicate_lessons": l_info["duplicates"],
            "duplicate_votes": v_info["duplicates"],
            "duplicate_trials": t_info["duplicates"],
            "corrupt_shards": l_info["corrupt_shards"] + v_info["corrupt_shards"] + t_info["corrupt_shards"],
            "missing_vote_lessons": missing_vote_lessons,
            "missing_trial_lessons": missing_trial_lessons,
            "replay_mismatches": replay_mismatches,
            "score_mismatches": score_mismatches,
            "max_abs_score_diff": max_abs_score_diff,
        }


def make_lesson_fingerprint(messages: Sequence[Mapping[str, Any]]) -> str:
    return canonical_messages_sha256(messages)[:24]


def format_safe_summary_log(summary: Mapping[str, Any]) -> str:
    return json.dumps(summary, ensure_ascii=False, sort_keys=True)
