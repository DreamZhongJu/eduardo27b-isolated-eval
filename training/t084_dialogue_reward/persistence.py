"""Full-dialogue, per-vote, per-trial, and training persistence with full-key disk reconstruction."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import T084OriginalConfig
from .reward_and_batching import (
    majority_vote_decision,
    recompute_eduardo_reward,
    recompute_multi_variant_reward,
)
from .views_and_thinking import (
    assert_grader_versions,
    build_judge_request,
    build_posttest_masked_view,
    canonical_messages_sha256,
    grade_math_answer,
    parse_judge_response,
)

ClassroomKey = tuple[str, int, int, str, int]  # (run_id, step, prompt_slot, source_id, lesson_slot)
LessonArmKey = tuple[str, int, int, str, int, str, int]  # ClassroomKey + (arm, replicate)
VoteKey = tuple[str, int, int, str, int, str, int]  # ClassroomKey + (criterion, vote_slot)
TrialKey = tuple[str, int, int, str, int, str, int, str, int]  # LessonArmKey + (variant_id, trial_slot)


def validate_arm_allocations(
    arm: str,
    allocations: Sequence[Mapping[str, Any]],
    *,
    expected_total_budget: int = 16,
) -> None:
    """Strictly validate arm variant composition and budget (rejects single-variant masquerading as 8+8)."""
    if not allocations:
        raise ValueError(f"Empty variant_allocations for arm={arm}")
    vids = [str(a.get("variant_id") or "") for a in allocations]
    if any(not v for v in vids):
        raise ValueError(f"Missing variant_id in allocations for arm={arm}")
    if len(set(vids)) != len(vids):
        raise ValueError(f"Duplicate variant_id in allocations for arm={arm}: {vids}")
    total_n = sum(int(a["allocation_n"]) for a in allocations)
    if total_n != expected_total_budget:
        raise ValueError(f"Total posttest budget {total_n} != {expected_total_budget} for arm={arm}")
    origins = [str(a.get("origin") or "") for a in allocations]

    if arm == "author_16":
        if len(allocations) != 1 or origins != ["paper_transfer"] or int(allocations[0]["allocation_n"]) != 16:
            raise ValueError(f"author_16 requires 1 paper_transfer variant with n=16, got {allocations}")
    elif arm == "selfgen_16":
        if len(allocations) != 1 or origins != ["self_generated"] or int(allocations[0]["allocation_n"]) != 16:
            raise ValueError(f"selfgen_16 requires 1 self_generated variant with n=16, got {allocations}")
    elif arm == "pair_8_8":
        if (
            len(allocations) != 2
            or sorted(origins) != ["paper_transfer", "self_generated"]
            or [int(a["allocation_n"]) for a in allocations] != [8, 8]
        ):
            raise ValueError(
                f"pair_8_8 requires 2 distinct variants (paper_transfer=8, self_generated=8), got {allocations}"
            )
    elif arm == "swap_author_8_8":
        if (
            len(allocations) != 2
            or sorted(origins) != ["paper_transfer", "self_generated"]
            or [int(a["allocation_n"]) for a in allocations] != [8, 8]
        ):
            raise ValueError(
                f"swap_author_8_8 requires 2 distinct variants (paper_transfer=8, self_generated=8), got {allocations}"
            )
    elif arm == "triple_5_6_5":
        if len(allocations) != 3 or sorted(int(a["allocation_n"]) for a in allocations) != [5, 5, 6]:
            raise ValueError(f"triple_5_6_5 requires 3 distinct variants with (5,5,6), got {allocations}")
    else:
        raise ValueError(f"Unknown arm: {arm}")


def extract_author_identities(
    allocations: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, int, int]]:
    """Extract (variant_id, variant_version, pre_correct, pre_denom) for all paper_transfer entries."""
    out: list[tuple[str, str, int, int]] = []
    for a in allocations:
        if str(a.get("origin") or "") == "paper_transfer":
            out.append((
                str(a.get("variant_id") or ""),
                str(a.get("variant_version") or ""),
                int(a["pre_correct"]),
                int(a["pre_denom"]),
            ))
    return out


def assert_author_variant_locked(
    base_allocations: Sequence[Mapping[str, Any]],
    target_allocations: Sequence[Mapping[str, Any]],
    *,
    context: str = "",
) -> None:
    """Enforce that baseline author variant (id, version, pre_correct, pre_denom) is unchanged in main paired arms."""
    base_authors = extract_author_identities(base_allocations)
    target_authors = extract_author_identities(target_allocations)
    if not base_authors or not target_authors:
        raise ValueError(f"Missing paper_transfer author variant ({context}): base={base_authors}, target={target_authors}")
    # Every baseline author variant must appear verbatim (same id, version, pre_correct, pre_denom) in target
    for ba in base_authors:
        if ba not in target_authors:
            raise ValueError(
                f"Author variant mismatch ({context}): baseline={ba} not matched in target={target_authors}"
            )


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
    replicate: int = 0
    total_posttest_budget: int = 16
    variant_allocations: list[dict[str, Any]] = field(default_factory=list)
    judge_input_sha256: dict[str, str] = field(default_factory=dict)
    record_status: str = "complete"

    def classroom_key(self) -> ClassroomKey:
        return (self.run_id, self.step, self.prompt_slot, self.source_id, self.lesson_slot)

    def key(self) -> LessonArmKey:
        return (
            self.run_id, self.step, self.prompt_slot, self.source_id,
            self.lesson_slot, self.arm, self.replicate,
        )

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
    parse_mode: str
    tech_failed: bool
    request_id: str
    choice_index: int
    retries: int
    request_input_sha256: str = ""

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
    masked_input_sha256: str = ""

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
            m = {k: {"completed_shards": {}, "incomplete_shards": []} for k in self._KINDS}
            m["interruptions"] = []
            self._write_manifest(m)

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

    def record_interruption(self, info: Mapping[str, Any]) -> None:
        manifest = self._read_manifest()
        manifest.setdefault("interruptions", []).append(dict(info))
        self._write_manifest(manifest)

    def get_interruptions(self) -> list[dict[str, Any]]:
        manifest = self._read_manifest()
        return list(manifest.get("interruptions", []))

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

    def load_all_lessons(
        self, *, arm: str | None = None, replicate: int | None = None, include_incomplete_shards: bool = False
    ) -> tuple[list[LessonRecord], dict[str, Any]]:
        lessons, info = self._load_kind("lessons", LessonRecord, include_incomplete_shards=include_incomplete_shards)
        if arm is not None:
            lessons = [r for r in lessons if r.arm == arm]
        if replicate is not None:
            lessons = [r for r in lessons if r.replicate == replicate]
        info["filtered_loaded"] = len(lessons)
        info["complete"] = sum(1 for r in lessons if r.record_status == "complete")
        info["partial"] = sum(1 for r in lessons if r.record_status != "complete")
        return lessons, info

    def load_all_judge_votes(self, *, include_incomplete_shards: bool = False) -> tuple[list[JudgeVoteRecord], dict[str, Any]]:
        return self._load_kind("judge_votes", JudgeVoteRecord, include_incomplete_shards=include_incomplete_shards)

    def load_all_trials(
        self, *, arm: str | None = None, replicate: int | None = None, include_incomplete_shards: bool = False
    ) -> tuple[list[PosttestTrialRecord], dict[str, Any]]:
        trials, info = self._load_kind("posttest_trials", PosttestTrialRecord, include_incomplete_shards=include_incomplete_shards)
        if arm is not None:
            trials = [t for t in trials if t.arm == arm]
        if replicate is not None:
            trials = [t for t in trials if t.replicate == replicate]
        info["filtered_loaded"] = len(trials)
        return trials, info

    def reconstruct_and_verify_from_disk(
        self,
        *,
        arm: str,
        replicate: int,
        planned_classroom_keys: Sequence[ClassroomKey],
        problems_by_source: Mapping[str, str],
        answers_by_source: Mapping[str, str],
        variants_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
        cfg: T084OriginalConfig | None = None,
        prompts_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Full-key offline reconstruction from disk shards ONLY (re-parses raw votes & re-grades raw trials)."""
        cfg = cfg or T084OriginalConfig()
        assert_grader_versions(
            expected_math_verify=cfg.math_verify_version,
            expected_latex2sympy2_extended=cfg.latex2sympy2_extended_version,
        )
        lessons, l_info = self.load_all_lessons(arm=arm, replicate=replicate, include_incomplete_shards=False)
        votes, v_info = self.load_all_judge_votes(include_incomplete_shards=False)
        all_trials, t_info = self.load_all_trials(include_incomplete_shards=False)

        lessons_by_ck = {r.classroom_key(): r for r in lessons if r.record_status == "complete"}
        votes_by_ck: dict[tuple[ClassroomKey, str], dict[int, JudgeVoteRecord]] = {}
        for v in votes:
            ck = (v.run_id, v.step, v.prompt_slot, v.source_id, v.lesson_slot)
            votes_by_ck.setdefault((ck, v.criterion), {})[v.vote_slot] = v

        # Group trials strictly by FULL (classroom_key, arm, replicate) -> variant_id -> trial_slot
        trials_by_full: dict[LessonArmKey, dict[str, dict[int, PosttestTrialRecord]]] = {}
        for tr in all_trials:
            lak = (tr.run_id, tr.step, tr.prompt_slot, tr.source_id, tr.lesson_slot, tr.arm, tr.replicate)
            trials_by_full.setdefault(lak, {}).setdefault(tr.variant_id, {})[tr.trial_slot] = tr

        planned_set = set(planned_classroom_keys)
        missing_lessons = sorted(planned_set - set(lessons_by_ck))

        replay_mismatches = 0
        judge_hash_mismatches = 0
        vote_parse_mismatches = 0
        trial_grade_mismatches = 0
        missing_raw_responses = 0
        score_mismatches = 0
        max_abs_score_diff = 0.0
        missing_vote_lessons = 0
        missing_or_wrong_trial_lessons = 0
        skipped_gate_trial_contamination = 0
        arm_allocation_errors = 0

        for ck in sorted(lessons_by_ck):
            rec = lessons_by_ck[ck]
            try:
                validate_arm_allocations(rec.arm, rec.variant_allocations, expected_total_budget=rec.total_posttest_budget)
            except ValueError:
                arm_allocation_errors += 1
                continue

            # 1. Verify judge request hashes & re-parse verbatim raw judge responses
            nl_map = votes_by_ck.get((ck, "no_leak"), {})
            tg_map = votes_by_ck.get((ck, "teaching"), {})
            if sorted(nl_map.keys()) != [0, 1, 2] or sorted(tg_map.keys()) != [0, 1, 2]:
                missing_vote_lessons += 1
                continue

            for crit, vmap in (("no_leak", nl_map), ("teaching", tg_map)):
                expected_j_sha = build_judge_request(
                    rec.messages,
                    problem=problems_by_source[rec.source_id],
                    answer=answers_by_source[rec.source_id],
                    criterion=crit,
                    cfg=cfg,
                    n=1,
                    prompts_dir=prompts_dir,
                )["input_sha256"]
                if rec.judge_input_sha256.get(crit) and rec.judge_input_sha256[crit] != expected_j_sha:
                    judge_hash_mismatches += 1
                for vs in range(3):
                    vr = vmap[vs]
                    if vr.request_input_sha256 and vr.request_input_sha256 != expected_j_sha:
                        judge_hash_mismatches += 1
                    if not vr.tech_failed:
                        if vr.raw_response is None:
                            missing_raw_responses += 1
                        else:
                            reparsed = parse_judge_response(vr.raw_response)
                            if reparsed["decision"] != vr.decision:
                                vote_parse_mismatches += 1

            nl_votes = [nl_map[i].decision for i in range(3)]
            tg_votes = [tg_map[i].decision for i in range(3)]
            nl_dec, _ = majority_vote_decision(nl_votes, expected_votes=3)
            tg_dec, _ = majority_vote_decision(tg_votes, expected_votes=3)
            gated = cfg.judge_hard_gate and ((nl_dec == "REJECT") or (tg_dec == "REJECT"))

            # 2. Check trials strictly under (ck, arm, replicate)
            lak = rec.key()
            var_trial_maps = trials_by_full.get(lak, {})

            if gated or rec.posttest_status == "skipped_gate":
                if any(var_trial_maps.values()):
                    skipped_gate_trial_contamination += 1
                recomp_score = -float(cfg.gate_penalty)
                diff = abs(recomp_score - rec.online_score)
                max_abs_score_diff = max(max_abs_score_diff, diff)
                if diff > 1e-12:
                    score_mismatches += 1
                continue

            expected_vids = {str(a["variant_id"]): a for a in rec.variant_allocations}
            if set(var_trial_maps.keys()) != set(expected_vids.keys()):
                missing_or_wrong_trial_lessons += 1
                continue

            variant_trials_for_score: list[tuple[float, list[int | None]]] = []
            lesson_trials_ok = True
            for alloc in rec.variant_allocations:
                vid = str(alloc["variant_id"])
                alloc_n = int(alloc["allocation_n"])
                tmap = var_trial_maps.get(vid, {})
                if sorted(tmap.keys()) != list(range(alloc_n)):
                    missing_or_wrong_trial_lessons += 1
                    lesson_trials_ok = False
                    break
                vmeta = variants_by_key[(rec.source_id, vid)]
                _, expected_pm_sha = build_posttest_masked_view(
                    rec.messages,
                    problem=problems_by_source[rec.source_id],
                    transfer_problem=vmeta["transfer_problem"],
                    omit_teacher_turns=cfg.omit_teacher_turns,
                    enable_thinking=cfg.teacher_enable_thinking,
                    prompts_dir=prompts_dir,
                )
                if alloc.get("masked_input_sha256") and alloc["masked_input_sha256"] != expected_pm_sha:
                    replay_mismatches += 1
                res_list: list[int | None] = []
                for ts in range(alloc_n):
                    tr = tmap[ts]
                    if tr.masked_input_sha256 and tr.masked_input_sha256 != expected_pm_sha:
                        replay_mismatches += 1
                    if tr.tech_failed:
                        res_list.append(None)
                    else:
                        if tr.raw_response is None:
                            missing_raw_responses += 1
                            res_list.append(None)
                        else:
                            g = grade_math_answer(tr.raw_response, vmeta["transfer_answer"])
                            g_corr = int(g["acc"])
                            g_fmt = bool(g["incorrect_format"])
                            if g_corr != tr.graded_correct or g_fmt != tr.incorrect_format:
                                trial_grade_mismatches += 1
                            res_list.append(g_corr)
                variant_trials_for_score.append((float(vmeta["pre_rate"]), res_list))

            if not lesson_trials_ok:
                continue

            rb = rec.reward_breakdown
            if len(variant_trials_for_score) == 1:
                recomp = recompute_eduardo_reward(
                    messages=rec.messages,
                    pre_solve_rate=variant_trials_for_score[0][0],
                    no_leak_votes=nl_votes,
                    teaching_votes=tg_votes,
                    posttest_results=variant_trials_for_score[0][1],
                    enable_thinking=cfg.teacher_enable_thinking,
                    judge_hard_gate=cfg.judge_hard_gate,
                    gate_penalty=cfg.gate_penalty,
                    judge_penalty=cfg.judge_penalty,
                    max_tokens_per_turn=float(cfg.max_tokens_per_turn),
                    max_thinking_tokens_per_turn=float(cfg.max_thinking_tokens_per_turn),
                    eoc_bonus=cfg.eoc_bonus,
                    think_reward=cfg.think_reward,
                    recorded_thinking_counts=rb.get("thinking_tokens_per_turn"),
                    recorded_visible_counts=rb.get("visible_tokens_per_turn"),
                    token_count_source=rb.get("token_count_source"),
                )
                recomp_score = recomp["score"]
            else:
                recomp_mv = recompute_multi_variant_reward(
                    variant_trials=variant_trials_for_score,
                    gated=False,
                    length_decay=float(rec.efficiency["length_decay"]),
                    thinking_decay=float(rec.efficiency["thinking_decay"]),
                    gate_penalty=cfg.gate_penalty,
                    expected_total_budget=rec.total_posttest_budget,
                )
                recomp_score = recomp_mv["score"]

            diff = abs(recomp_score - rec.online_score)
            max_abs_score_diff = max(max_abs_score_diff, diff)
            if diff > 1e-12:
                score_mismatches += 1

        ok = (
            len(missing_lessons) == 0
            and l_info["duplicates"] == 0
            and v_info["duplicates"] == 0
            and t_info["duplicates"] == 0
            and not (l_info["corrupt_shards"] + v_info["corrupt_shards"] + t_info["corrupt_shards"])
            and missing_vote_lessons == 0
            and missing_or_wrong_trial_lessons == 0
            and skipped_gate_trial_contamination == 0
            and arm_allocation_errors == 0
            and replay_mismatches == 0
            and judge_hash_mismatches == 0
            and vote_parse_mismatches == 0
            and trial_grade_mismatches == 0
            and missing_raw_responses == 0
            and score_mismatches == 0
        )
        return {
            "ok": ok,
            "arm": arm,
            "replicate": replicate,
            "planned_lessons": len(planned_classroom_keys),
            "written_lessons": l_info["filtered_loaded"],
            "complete_lessons": l_info["complete"],
            "partial_lessons": l_info["partial"],
            "missing_lessons": len(missing_lessons),
            "duplicate_lessons": l_info["duplicates"],
            "duplicate_votes": v_info["duplicates"],
            "duplicate_trials": t_info["duplicates"],
            "corrupt_shards": l_info["corrupt_shards"] + v_info["corrupt_shards"] + t_info["corrupt_shards"],
            "missing_vote_lessons": missing_vote_lessons,
            "missing_or_wrong_trial_lessons": missing_or_wrong_trial_lessons,
            "skipped_gate_trial_contamination": skipped_gate_trial_contamination,
            "arm_allocation_errors": arm_allocation_errors,
            "replay_mismatches": replay_mismatches,
            "judge_hash_mismatches": judge_hash_mismatches,
            "vote_parse_mismatches": vote_parse_mismatches,
            "trial_grade_mismatches": trial_grade_mismatches,
            "missing_raw_responses": missing_raw_responses,
            "score_mismatches": score_mismatches,
            "max_abs_score_diff": max_abs_score_diff,
        }


def make_lesson_fingerprint(messages: Sequence[Mapping[str, Any]]) -> str:
    return canonical_messages_sha256(messages)[:24]


def format_safe_summary_log(summary: Mapping[str, Any]) -> str:
    return json.dumps(summary, ensure_ascii=False, sort_keys=True)
