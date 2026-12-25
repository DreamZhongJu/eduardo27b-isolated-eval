"""Sidecar disk persistence (0700/0600, no-overwrite), offline upstream replay, and full-key group stats.

Rework 1 updates (per Inbox #14):
- Grouping uses the FULL group key: (run_id, step, prompt_slot, source_id).
- Within every group, all 16 lessons MUST agree on problem, answer, variant_id, variant_origin,
  transfer_problem, transfer_answer, pre_correct, pre_denom, pre_solve_rate, AND
  pre_solve_rate == pre_correct / pre_denom. Violations exclude the group from N and fail reconstruction.
- student_failed / teacher_failed lessons keep their original online_score on disk, and exclude the
  entire group from N under tech_failed_groups.
- max_user_turns / max_response_length / end_of_conversation are normal endings and remain in N.
- Reward replay keeps tokenizer=None (matching veRL 0.7.1 naive.py:67-73 and T-017).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import stat
from pathlib import Path
from typing import Any

from .v4_boundary import CURRENT_LESSON_CTX, DiskReplayAsyncClient, assert_no_classroom_session
from .v4_config import (
    CLASSROOM_TECH_FAILURE_REASONS,
    DEFAULT_JUDGE_SERVED_MODEL,
    PROTOCOL_LABEL,
    T084V4Config,
    assert_grader_versions,
    build_eduardo_reward_kwargs,
    validate_v4_config,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text_0600(path: Path, text: str, *, allow_overwrite: bool = False) -> tuple[str, int]:
    if not allow_overwrite and path.exists():
        raise FileExistsError(f"Refusing to overwrite existing sidecar file: {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    return _sha256_file(path), len(text.splitlines())


def _write_jsonl_0600(path: Path, rows: list[dict[str, Any]]) -> tuple[str, int]:
    lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows]
    text = ("\n".join(lines) + "\n") if lines else ""
    return _atomic_write_text_0600(path, text, allow_overwrite=False)


def _group_key_of_lesson_row(row: dict[str, Any]) -> tuple[str, int, int, str]:
    return (
        str(row["run_id"]),
        int(row["step"]),
        int(row["prompt_slot"]),
        str(row["source_id"]),
    )


def _validate_group_metadata_rows(rows: list[dict[str, Any]]) -> list[str]:
    """Check within-group metadata homogeneity and pretest arithmetic on persisted disk rows."""
    errors: list[str] = []
    if not rows:
        return errors

    def _sig(r: dict[str, Any]) -> tuple[Any, ...]:
        return (
            r.get("problem"),
            r.get("answer"),
            r.get("variant_id"),
            r.get("variant_origin"),
            r.get("transfer_problem"),
            r.get("transfer_answer"),
            int(r["pre_correct"]),
            int(r["pre_denom"]),
            float(r["pre_solve_rate_transfer"]),
        )

    ref_sig = _sig(rows[0])
    for r in rows:
        pre_c = int(r["pre_correct"])
        pre_d = int(r["pre_denom"])
        pre_r = float(r["pre_solve_rate_transfer"])
        if r.get("variant_origin") != "paper_transfer":
            errors.append(f"invalid_origin:{r.get('variant_origin')!r}")
        if pre_d <= 0 or not (0 <= pre_c <= pre_d):
            errors.append(f"invalid_pretest_fraction:{pre_c}/{pre_d}")
        elif abs(pre_r - (pre_c / pre_d)) > 1e-12:
            errors.append(f"pretest_rate_mismatch:{pre_r}!={pre_c}/{pre_d}")
        if _sig(r) != ref_sig:
            errors.append("within_group_metadata_mismatch")
            break
    return errors


class V4DiskStore:
    """0700/0600 sidecar shard store for T-084 v4 single-variant protocol."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root_dir, 0o700)
        self.manifest_path = self.root_dir / "manifest.json"
        if not self.manifest_path.exists():
            init_manifest = {
                "schema_version": "t084_v4_single_variant_v2",
                "protocol_label": PROTOCOL_LABEL,
                "shards": {},
            }
            _atomic_write_text_0600(
                self.manifest_path,
                json.dumps(init_manifest, ensure_ascii=False, indent=2) + "\n",
                allow_overwrite=True,
            )

    def load_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        _atomic_write_text_0600(
            self.manifest_path,
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            allow_overwrite=True,
        )

    def write_shard(
        self,
        *,
        shard_name: str,
        speedup: str,
        cfg: T084V4Config,
        lessons: list[dict[str, Any]],
        judge_votes: list[dict[str, Any]],
        posttest_trials: list[dict[str, Any]],
        completed: bool,
        interrupted_reason: str | None,
        judge_metrics: dict[str, Any],
        student_metrics: dict[str, Any],
        extra_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        manifest = self.load_manifest()
        if shard_name in manifest["shards"]:
            raise FileExistsError(f"Shard {shard_name!r} already exists in manifest; refusing overwrite")

        l_path = self.root_dir / f"lessons_{shard_name}.jsonl"
        v_path = self.root_dir / f"judge_votes_{shard_name}.jsonl"
        t_path = self.root_dir / f"posttest_trials_{shard_name}.jsonl"

        l_sha, l_lines = _write_jsonl_0600(l_path, lessons)
        v_sha, v_lines = _write_jsonl_0600(v_path, judge_votes)
        t_sha, t_lines = _write_jsonl_0600(t_path, posttest_trials)

        entry = {
            "shard_name": shard_name,
            "protocol_label": cfg.protocol_label,
            "speedup": speedup,
            "teacher_model_id": cfg.teacher_model_id,
            "student_model_id": cfg.student_model_id,
            "judge_model_id": cfg.judge_model_id,
            "judge_served_model": cfg.judge_served_model,
            "completed": bool(completed),
            "interrupted_reason": interrupted_reason,
            "files": {
                "lessons": {"name": l_path.name, "sha256": l_sha, "lines": l_lines},
                "judge_votes": {"name": v_path.name, "sha256": v_sha, "lines": v_lines},
                "posttest_trials": {"name": t_path.name, "sha256": t_sha, "lines": t_lines},
            },
            "judge_metrics": judge_metrics,
            "student_metrics": student_metrics,
            "extra_meta": extra_meta or {},
        }
        manifest["shards"][shard_name] = entry
        self._save_manifest(manifest)
        return entry

    def get_interrupted_shards(self) -> dict[str, dict[str, Any]]:
        manifest = self.load_manifest()
        return {
            name: {
                "completed": bool(info.get("completed")),
                "interrupted_reason": info.get("interrupted_reason"),
                "judge_metrics": info.get("judge_metrics"),
                "student_metrics": info.get("student_metrics"),
            }
            for name, info in manifest.get("shards", {}).items()
            if not info.get("completed")
        }

    def _load_kind(self, kind: str, *, include_incomplete: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
        manifest = self.load_manifest()
        rows: list[dict[str, Any]] = []
        errors: list[str] = []
        for sname, info in sorted(manifest.get("shards", {}).items()):
            if not include_incomplete and not info.get("completed"):
                continue
            finfo = info["files"][kind]
            fpath = self.root_dir / finfo["name"]
            if not fpath.is_file():
                errors.append(f"missing_file:{fpath.name}")
                continue
            if _sha256_file(fpath) != finfo["sha256"]:
                errors.append(f"sha256_mismatch:{fpath.name}")
            raw_lines = [ln for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(raw_lines) != int(finfo["lines"]):
                errors.append(f"line_count_mismatch:{fpath.name}:{len(raw_lines)}!={finfo['lines']}")
            for ln in raw_lines:
                rows.append(json.loads(ln))
        return rows, errors

    def load_all(
        self, *, include_incomplete: bool = False
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        lessons, e1 = self._load_kind("lessons", include_incomplete=include_incomplete)
        votes, e2 = self._load_kind("judge_votes", include_incomplete=include_incomplete)
        trials, e3 = self._load_kind("posttest_trials", include_incomplete=include_incomplete)
        return lessons, votes, trials, (e1 + e2 + e3)

    def check_permissions(self) -> list[str]:
        issues: list[str] = []
        dir_mode = stat.S_IMODE(self.root_dir.stat().st_mode)
        if dir_mode != 0o700:
            issues.append(f"dir_mode:{oct(dir_mode)}!=0o700")
        for p in sorted(self.root_dir.iterdir()):
            if p.is_file():
                fmode = stat.S_IMODE(p.stat().st_mode)
                if fmode != 0o600:
                    issues.append(f"file_mode:{p.name}:{oct(fmode)}!=0o600")
        return issues


def _population_sd(values: list[float]) -> float:
    if not values:
        return 0.0
    first = values[0]
    if all(v == first for v in values):
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(max(0.0, var))


async def _replay_lessons_with_upstream(
    *,
    lessons: list[dict[str, Any]],
    votes: list[dict[str, Any]],
    trials: list[dict[str, Any]],
    cfg: T084V4Config,
) -> dict[str, Any]:
    import eduardo.reward_function as erf
    import eduardo.utils as eu

    votes_by_key: dict[tuple[tuple[str, int, int, str, int], str], list[dict[str, Any]]] = {}
    for v in votes:
        lk = tuple(v["lesson_key"])
        role = str(v["role"])
        votes_by_key.setdefault((lk, role), []).append(v)
    for lst in votes_by_key.values():
        lst.sort(key=lambda r: int(r["logical_slot"]))

    trials_by_key: dict[tuple[tuple[str, int, int, str, int], str], list[dict[str, Any]]] = {}
    for t in trials:
        lk = tuple(t["lesson_key"])
        role = str(t["role"])
        trials_by_key.setdefault((lk, role), []).append(t)
    for lst in trials_by_key.values():
        lst.sort(key=lambda r: int(r["logical_slot"]))

    j_api = "http://replay.t084.v4.local/judge/v1"
    s_api = "http://replay.t084.v4.local/student/v1"
    key_env = "T084_V4_REPLAY_KEY"

    j_client = DiskReplayAsyncClient(
        endpoint_kind="judge",
        records_by_key=votes_by_key,
        expected_judge_model=cfg.judge_served_model,
    )
    s_client = DiskReplayAsyncClient(
        endpoint_kind="student_posttest",
        records_by_key=trials_by_key,
        expected_judge_model=cfg.judge_served_model,
    )

    rk = build_eduardo_reward_kwargs(
        cfg,
        run_name="t084_v4_offline_replay",
        student_api_base=s_api,
        judge_api_base=j_api,
        api_key_env=key_env,
        retry_override={"num_retries": 0, "backoff_base": 1.0, "backoff_cap": 1.0, "jitter": False},
    )

    assert_no_classroom_session("offline replay")
    prev_cache = dict(eu._CLIENT_CACHE)
    prev_jsonl_disabled = erf._JSONL_DISABLED
    prev_level = erf.logger.level
    eu._CLIENT_CACHE[f"{j_api}::{key_env}"] = j_client
    eu._CLIENT_CACHE[f"{s_api}::{key_env}"] = s_client
    getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
    erf._JSONL_DISABLED = True
    erf.logger.setLevel(logging.ERROR)

    score_mismatches: list[str] = []
    max_abs_diff = 0.0
    replayed_count = 0

    try:
        for les in lessons:
            lk = tuple(les["lesson_key"])
            extra_info = {
                "problem": les["problem"],
                "answer": les["answer"],
                "transfer_problem": les["transfer_problem"],
                "transfer_answer": les["transfer_answer"],
                "pre_solve_rate": float(les["pre_solve_rate_original"]),
                "pre_solve_rate_transfer_problem": float(les["pre_solve_rate_transfer"]),
                "messages": les["messages"],
            }
            tok = CURRENT_LESSON_CTX.set({"lesson_key": lk})
            try:
                # Keep tokenizer=None to match veRL 0.7.1 naive.py:67-73 and T-017.
                out = await erf.eduardo_reward_func(
                    data_source="bigmath",
                    solution_str=None,
                    ground_truth=les["answer"],
                    extra_info=extra_info,
                    messages=les["messages"],
                    tokenizer=None,
                    **rk,
                )
            finally:
                CURRENT_LESSON_CTX.reset(tok)

            replayed_count += 1
            diff = abs(float(out["score"]) - float(les["online_score"]))
            if diff > max_abs_diff:
                max_abs_diff = diff
            if diff > 1e-12:
                score_mismatches.append(f"{lk}:score:{out['score']}!={les['online_score']}")
            for comp in (
                "r_correctness",
                "r_gate",
                "r_judge",
                "r_length",
                "r_think_length",
                "r_eoc",
                "r_think",
                "gated",
                "judge_no_leak_ok",
                "judge_teaching_ok",
                "student_n_incorrect_format",
                "student_n_failed",
            ):
                if out[comp] != les["reward_components"][comp]:
                    score_mismatches.append(
                        f"{lk}:{comp}:{out[comp]}!={les['reward_components'][comp]}"
                    )
    finally:
        eu._CLIENT_CACHE.clear()
        eu._CLIENT_CACHE.update(prev_cache)
        getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
        erf._JSONL_DISABLED = prev_jsonl_disabled
        erf.logger.setLevel(prev_level)

    return {
        "replayed_lessons": replayed_count,
        "max_abs_score_diff": max_abs_diff,
        "score_mismatches": score_mismatches,
        "judge_replay_mismatches": j_client.mismatches,
        "student_replay_mismatches": s_client.mismatches,
        "judge_calls_verified": j_client.checked_calls,
        "student_calls_verified": s_client.checked_calls,
    }


def reconstruct_v4_from_disk(
    run_dir: Path,
    *,
    cfg: T084V4Config,
    planned_groups: list[str] | list[tuple[str, int, int, str]] | None = None,
) -> dict[str, Any]:
    """Read persisted disk shards and verify full reconstruction via real upstream eduardo_reward_func."""
    validate_v4_config(cfg)
    grader_versions = assert_grader_versions()
    store = V4DiskStore(run_dir)

    perm_issues = store.check_permissions()
    lessons, votes, trials, integrity_errors = store.load_all(include_incomplete=False)
    interrupted_shards = store.get_interrupted_shards()

    seen_keys: set[tuple[str, int, int, str, int]] = set()
    duplicate_lesson_keys: list[list[Any]] = []
    gated_trial_violations: list[list[Any]] = []
    missing_fields: list[str] = []

    trials_by_lesson: dict[tuple[str, int, int, str, int], list[dict[str, Any]]] = {}
    for t in trials:
        trials_by_lesson.setdefault(tuple(t["lesson_key"]), []).append(t)

    import eduardo.utils as eu

    view_mismatches: list[str] = []
    by_full_group: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}
    for les in lessons:
        lk = tuple(les["lesson_key"])
        if lk in seen_keys:
            duplicate_lesson_keys.append(list(lk))
        seen_keys.add(lk)
        by_full_group.setdefault(_group_key_of_lesson_row(les), []).append(les)

        if not les.get("finish_reason"):
            missing_fields.append(f"{lk}:missing_finish_reason")
        if les.get("skipped_gate"):
            if les.get("measured_post_solve_rate") is not None or les.get("measured_delta_solve") is not None:
                missing_fields.append(f"{lk}:gated_lesson_has_measured_fields")
            if trials_by_lesson.get(lk):
                gated_trial_violations.append(list(lk))
        expected_view = [
            {**m, "content": eu.strip_teacher_controls(m.get("content") or "")}
            if m.get("role") == "assistant"
            else m
            for m in les["messages"]
        ]
        if expected_view != les.get("student_judge_view"):
            view_mismatches.append(f"{lk}:student_judge_view_mismatch")

    group_metadata_errors: dict[str, list[str]] = {}
    for gk, rows in by_full_group.items():
        errs = _validate_group_metadata_rows(rows)
        if errs:
            group_metadata_errors[repr(gk)] = errs

    replay = asyncio.run(
        _replay_lessons_with_upstream(lessons=lessons, votes=votes, trials=trials, cfg=cfg)
    )
    stats = compute_v4_group_stats(
        run_dir,
        planned_groups=planned_groups,
        taus=cfg.taus,
    )

    ok = (
        not perm_issues
        and not integrity_errors
        and not duplicate_lesson_keys
        and not gated_trial_violations
        and not missing_fields
        and not view_mismatches
        and not group_metadata_errors
        and not replay["score_mismatches"]
        and not replay["judge_replay_mismatches"]
        and not replay["student_replay_mismatches"]
        and replay["max_abs_score_diff"] == 0.0
    )
    return {
        "ok": ok,
        "protocol_label": PROTOCOL_LABEL,
        "grader_versions": grader_versions,
        "permission_issues": perm_issues,
        "integrity_errors": integrity_errors,
        "duplicate_lesson_keys": duplicate_lesson_keys,
        "gated_trial_violations": gated_trial_violations,
        "missing_fields": missing_fields,
        "view_mismatches": view_mismatches,
        "group_metadata_errors": group_metadata_errors,
        "interrupted_shards": interrupted_shards,
        "replay": replay,
        "stats": stats,
    }


def compute_v4_group_stats(
    run_dir: Path,
    *,
    planned_groups: list[str] | list[tuple[str, int, int, str]] | None = None,
    taus: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> dict[str, Any]:
    """Compute single-variant offline group-variance & gate-rejection stats strictly by full group key.

    Full group key: (run_id, step, prompt_slot, source_id).
    Supports planned_groups given either as full 4-tuples or as source_id strings (when given as
    source_id strings, multiple distinct full keys sharing one source_id are flagged as cross-run
    conflicts and NEVER merged).
    """
    store = V4DiskStore(run_dir)
    completed_lessons, _, _, _ = store.load_all(include_incomplete=False)
    all_lessons, _, _, _ = store.load_all(include_incomplete=True)
    interrupted_shards = store.get_interrupted_shards()

    by_full_key: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}
    for les in completed_lessons:
        by_full_key.setdefault(_group_key_of_lesson_row(les), []).append(les)

    all_full_keys = {_group_key_of_lesson_row(l) for l in all_lessons}
    incomplete_only_full_keys = all_full_keys - set(by_full_key)

    by_source_full_keys: dict[str, list[tuple[str, int, int, str]]] = {}
    for gk in sorted(by_full_key):
        by_source_full_keys.setdefault(gk[3], []).append(gk)
    incomplete_only_sources = {gk[3] for gk in incomplete_only_full_keys if gk[3] not in by_source_full_keys}

    use_full_tuple_plan = bool(planned_groups and isinstance(planned_groups[0], tuple))
    if planned_groups is None:
        planned_items: list[Any] = sorted(all_full_keys)
        use_full_tuple_plan = True
    else:
        planned_items = list(planned_groups)

    missing_groups: list[Any] = []
    interrupted_groups: list[Any] = []
    incomplete_groups: list[Any] = []
    duplicate_slot_groups: list[Any] = []
    metadata_mismatch_groups: list[Any] = []
    cross_run_conflict_groups: list[Any] = []
    tech_failed_groups: list[Any] = []
    valid_groups: dict[Any, list[dict[str, Any]]] = {}

    matched_full_keys: set[tuple[str, int, int, str]] = set()

    for pid in planned_items:
        if use_full_tuple_plan:
            gk = tuple(pid)
            if gk not in by_full_key:
                if gk in incomplete_only_full_keys:
                    interrupted_groups.append(gk)
                else:
                    missing_groups.append(gk)
                continue
            matched_full_keys.add(gk)
            group_rows = by_full_key[gk]
            out_label: Any = gk
        else:
            sid = str(pid)
            fks = by_source_full_keys.get(sid, [])
            if not fks:
                if sid in incomplete_only_sources:
                    interrupted_groups.append(sid)
                else:
                    missing_groups.append(sid)
                continue
            if len(fks) > 1:
                # Multiple (run_id, step, prompt_slot) for same source_id -> NEVER merge!
                cross_run_conflict_groups.append(sid)
                incomplete_groups.append(sid)
                for fk in fks:
                    matched_full_keys.add(fk)
                continue
            gk = fks[0]
            matched_full_keys.add(gk)
            group_rows = by_full_key[gk]
            out_label = sid

        slots = [int(r["lesson_slot"]) for r in group_rows]
        if len(slots) != len(set(slots)):
            duplicate_slot_groups.append(out_label)
            continue
        if set(slots) != set(range(16)):
            incomplete_groups.append(out_label)
            continue
        if _validate_group_metadata_rows(group_rows):
            metadata_mismatch_groups.append(out_label)
            continue
        if any(
            bool(r.get("tech_failed"))
            or bool(r.get("classroom_tech_failed"))
            or (str(r.get("finish_reason") or "") in CLASSROOM_TECH_FAILURE_REASONS)
            for r in group_rows
        ):
            tech_failed_groups.append(out_label)
            continue

        valid_groups[out_label] = sorted(group_rows, key=lambda r: int(r["lesson_slot"]))

    extra_unplanned = sorted(set(by_full_key) - matched_full_keys)

    n_valid = len(valid_groups)
    exact_tie_n = 0
    all_rejected_groups = 0
    all_measured_all_correct_groups = 0
    all_measured_all_wrong_groups = 0
    efficiency_only_spread_groups = 0
    within_tau_strict: dict[str, int] = {f"{t:.2f}": 0 for t in taus}
    within_tau_incl: dict[str, int] = {f"{t:.2f}": 0 for t in taus}

    total_valid_lessons = 0
    no_leak_rejected_lessons = 0
    teaching_rejected_lessons = 0
    any_gate_rejected_lessons = 0
    group_sds: dict[Any, float] = {}

    for label, rows in sorted(valid_groups.items(), key=lambda kv: str(kv[0])):
        scores = [float(r["online_score"]) for r in rows]
        sd = _population_sd(scores)
        group_sds[label] = sd

        if sd == 0.0:
            exact_tie_n += 1
        for t in taus:
            tk = f"{t:.2f}"
            if 0.0 < sd <= t:
                within_tau_strict[tk] += 1
            if sd <= t:
                within_tau_incl[tk] += 1

        n_gated_in_group = 0
        for r in rows:
            total_valid_lessons += 1
            rc = r["reward_components"]
            nl_rej = int(rc["judge_no_leak_ok"]) == 0
            tc_rej = int(rc["judge_teaching_ok"]) == 0
            if nl_rej:
                no_leak_rejected_lessons += 1
            if tc_rej:
                teaching_rejected_lessons += 1
            if nl_rej or tc_rej:
                any_gate_rejected_lessons += 1
            if bool(r.get("skipped_gate")):
                n_gated_in_group += 1

        if n_gated_in_group == 16:
            all_rejected_groups += 1
        elif n_gated_in_group == 0:
            post_rates = [float(r["measured_post_solve_rate"]) for r in rows]
            if all(p == 1.0 for p in post_rates):
                all_measured_all_correct_groups += 1
            if all(p == 0.0 for p in post_rates):
                all_measured_all_wrong_groups += 1

        base_terms = [
            float(r["reward_components"]["r_correctness"])
            + float(r["reward_components"]["r_gate"])
            + float(r["reward_components"]["r_judge"])
            for r in rows
        ]
        if sd > 0.0 and _population_sd(base_terms) == 0.0:
            efficiency_only_spread_groups += 1

    def _ratio(num: int, den: int) -> float | None:
        return (num / den) if den > 0 else None

    return {
        "protocol_label": PROTOCOL_LABEL,
        "scope_note": "Fixed native Qwen3.8-27B initial policy on this pool only; does not imply training zero-gradient or teaching gain.",
        "judge_model": DEFAULT_JUDGE_SERVED_MODEL,
        "group_key_fields": ["run_id", "step", "prompt_slot", "source_id"],
        "planned_groups": len(planned_items),
        "N": n_valid,
        "missing_groups": len(missing_groups),
        "interrupted_groups": len(interrupted_groups),
        "incomplete_groups": len(incomplete_groups),
        "duplicate_slot_groups": len(duplicate_slot_groups),
        "metadata_mismatch_groups": len(metadata_mismatch_groups),
        "cross_run_conflict_groups": len(cross_run_conflict_groups),
        "tech_failed_groups": len(tech_failed_groups),
        "extra_unplanned_groups": len(extra_unplanned),
        "interrupted_shards_count": len(interrupted_shards),
        "exact_tie": {"n": exact_tie_n, "N": n_valid, "rate": _ratio(exact_tie_n, n_valid)},
        "small_spread_gt0_le_tau": {
            tk: {"n": cnt, "N": n_valid, "rate": _ratio(cnt, n_valid)}
            for tk, cnt in within_tau_strict.items()
        },
        "spread_le_tau": {
            tk: {"n": cnt, "N": n_valid, "rate": _ratio(cnt, n_valid)}
            for tk, cnt in within_tau_incl.items()
        },
        "gate_rejection": {
            "total_valid_lessons": total_valid_lessons,
            "no_leak_reject_n": no_leak_rejected_lessons,
            "no_leak_reject_rate": _ratio(no_leak_rejected_lessons, total_valid_lessons),
            "teaching_reject_n": teaching_rejected_lessons,
            "teaching_reject_rate": _ratio(teaching_rejected_lessons, total_valid_lessons),
            "any_gate_reject_n": any_gate_rejected_lessons,
            "any_gate_reject_rate": _ratio(any_gate_rejected_lessons, total_valid_lessons),
            "all_rejected_groups": {"n": all_rejected_groups, "N": n_valid, "rate": _ratio(all_rejected_groups, n_valid)},
        },
        "special_groups": {
            "all_rejected_groups": all_rejected_groups,
            "all_measured_all_correct_groups": all_measured_all_correct_groups,
            "all_measured_all_wrong_groups": all_measured_all_wrong_groups,
            "efficiency_only_spread_groups": efficiency_only_spread_groups,
        },
        "group_sds": group_sds,
    }
