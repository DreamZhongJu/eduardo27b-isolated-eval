"""CPU gate that must pass before any GPU server starts (审核单“补审二”第三节, four conditions).

T and B are captured where the request leaves (a stand-in client under the real
``evaluate_dialogue_posttest_t085`` path), then compared turn by turn with
  - the author's ``eduardo.utils.strip_teacher_controls`` (what the student saw in class), and
  - the frozen kit v5 builders in ``posttest_v5_frozen.py``.
Prints counts and positions only. Problem ids go to ``locked_registry.json`` on the server.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import strip_teacher_controls_local
from training.t085_attribution import posttest_v5_frozen as v5
from training.t085_attribution.config import (
    EXPECTED_AFFECTED_DIALOGUES,
    EXPECTED_ATTEMPTS_PER_ARM_MODE,
    EXPECTED_DIALOGUES_PER_ARM,
    EXPECTED_MULTI_CLOSE_TURNS,
    EXPECTED_POSTTEST_CHUNK_N,
    EXPECTED_POSTTEST_K,
    EXPECTED_PROTOCOL_BLOCK_TURNS,
    EXPECTED_RULE_TURN_CHARS,
    EXPECTED_TEACHER_TURNS_BY_BUCKET,
    EXPECTED_TEACHER_TURNS_TOTAL,
    LOCKED_STUDENT_FINAL_MAX_TOKENS,
    LOCKED_STUDENT_FINAL_TEMP,
    T085_ARMS_ORDER,
    T085_PROTOCOL_CONFIG,
)
from training.t085_attribution.posttest import (
    OMITTED_TURN_PLACEHOLDER,
    RULE_MULTI_CLOSE_FINAL,
    RULE_MULTI_CLOSE_NONFINAL,
    RULE_PROTOCOL_BLOCK_DROPPED,
    RULE_PROTOCOL_BLOCK_V5,
    build_posttest_messages_N,
    clean_teacher_turn,
    evaluate_dialogue_posttest_t085,
    final_unseen_flags,
)
from training.t085_attribution.preflight_1200_check import (
    _count_prompt_tokens,
    _has_abnormal_text_before_think,
    _has_residual_private_or_control_tag,
    _has_unclosed_tag,
)
from training.t085_attribution.stats import TRACK_FIELD_MAP, validate_and_align_records
from training.t085_attribution.subclassify_1200_anomalies import _check_thinking_leak_in_tb

REGISTRY_NAME = "locked_registry.json"
_MEMORY_BLOCK_RE = re.compile(r"<cs_bsp_memory>.*?</cs_bsp_memory>", re.DOTALL)
# Turn-level problems that must never occur. Everything else is matched against the registered turns.
TURN_FAULTS: tuple[str, ...] = (
    "forbidden_tag_in_tb",
    "structural_think_leak_in_tb",
    "between_close_think_text_in_tb",
    "tb_teacher_text_differs",
    "unregistered_diff_vs_v5",
    "multi_close_nonfinal",
    "memory_block_in_visible",
    "unclosed_tag_in_visible",
)

Position = tuple  # (arm, bucket, dialogue_idx, teacher_turn_idx)


class _CaptureClient:
    """Records each request exactly as the posttest code sends it; never contacts a model."""

    class _Obj:
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.chat = self._Obj(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        choice = self._Obj(message=self._Obj(content="\\boxed{0}"))
        return self._Obj(choices=[choice] * int(kwargs.get("n", 1)))


class _NoCallGrader:
    async def grade(self, problem: str, ground_truth: str, response: str) -> dict[str, Any]:
        return {"correct": False, "used_llm": False, "tech_failed": False}


def resolve_author_strip(*, required: bool) -> tuple[Callable[..., str], str]:
    try:
        from eduardo.utils import strip_teacher_controls

        return strip_teacher_controls, "eduardo.utils.strip_teacher_controls"
    except Exception:
        if required:
            raise
        return strip_teacher_controls_local, "strip_teacher_controls_local"


def inspect_turn(
    raw: str,
    t_text: str,
    b_text: str,
    *,
    v5_text: str,
    is_final_unseen: bool,
    author_strip: Callable[..., str],
) -> dict[str, Any]:
    """All turn-level findings for one teacher turn, given the text actually sent in T and B."""
    res = clean_teacher_turn(raw, is_final_unseen=is_final_unseen)
    rules = list(res["rules"])
    seen = str(author_strip(raw, assume_thinking=True) or "")
    leaks = [_check_thinking_leak_in_tb(raw, x, assume_thinking=True) for x in (t_text, b_text)]
    may_differ_from_v5 = RULE_MULTI_CLOSE_FINAL in rules or RULE_PROTOCOL_BLOCK_DROPPED in rules
    faults = {
        "forbidden_tag_in_tb": any(_has_residual_private_or_control_tag(x) for x in (t_text, b_text)),
        "structural_think_leak_in_tb": any(x["structural_think_leak"] for x in leaks),
        "between_close_think_text_in_tb": any(x["leaked_between_multiple_close_thinks"] for x in leaks),
        "tb_teacher_text_differs": t_text != b_text,
        "unregistered_diff_vs_v5": bool(not may_differ_from_v5 and (t_text != v5_text or b_text != v5_text)),
        "multi_close_nonfinal": RULE_MULTI_CLOSE_NONFINAL in rules,
        "memory_block_in_visible": bool(_MEMORY_BLOCK_RE.search(seen)),
        "unclosed_tag_in_visible": bool(
            _has_unclosed_tag(seen, "<cs_bsp_memory>", "</cs_bsp_memory>")
            or _has_unclosed_tag(seen, "<cs_bsp_protocol>", "</cs_bsp_protocol>")
        ),
    }
    return {
        "faults": faults,
        "rules": rules,
        "author_diff": bool(t_text != seen or b_text != seen),
        "abnormal_before_think": _has_abnormal_text_before_think(raw),
        "meta_self_talk": any(x["meta_tutor_self_talk_heuristic"] for x in leaks),
        "protocol_block_residual_chars_v5": int(res["protocol_block_residual_chars_v5"]),
        "sent_chars": len(t_text),
        "v5_chars": len(v5_text),
        "seen_chars": len(seen),
    }


def collect_rule_hits(
    dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
) -> list[list[Any]]:
    """[arm, source_id, dialogue_idx, teacher_turn_idx, rules] for every rule hit (runner re-check)."""
    hits: list[list[Any]] = []
    for arm in T085_ARMS_ORDER:
        for (sid, didx), dlg in sorted(dialogues_by_arm[arm].items()):
            non_sys = [m for m in dlg["messages"] if str(m.get("role", "")) != "system"]
            t_idx = 0
            for msg, final in zip(non_sys, final_unseen_flags(non_sys)):
                if str(msg.get("role", "")) not in ("assistant", "teacher"):
                    continue
                rules = clean_teacher_turn(str(msg.get("content", "")), is_final_unseen=final)["rules"]
                if rules:
                    hits.append([arm, sid, int(didx), t_idx, list(rules)])
                t_idx += 1
    return hits


async def _capture(
    prob: Mapping[str, Any], messages: Sequence[Mapping[str, Any]], mode: str, *, require_runtime_deps: bool
) -> list[dict[str, Any]]:
    client = _CaptureClient()
    await evaluate_dialogue_posttest_t085(
        prob=prob,
        dialogue_messages=messages,
        mode=mode,
        student_clients=[client],
        student_model="capture-only",
        grader=_NoCallGrader(),
        student_posttest_k=EXPECTED_POSTTEST_K,
        student_posttest_chunk_n=EXPECTED_POSTTEST_CHUNK_N,
        require_runtime_deps=require_runtime_deps,
    )
    return client.requests


def _request_shape_ok(req: Mapping[str, Any]) -> bool:
    return bool(
        int(req.get("n", 0)) == EXPECTED_POSTTEST_CHUNK_N
        and float(req.get("temperature", -1)) == float(LOCKED_STUDENT_FINAL_TEMP)
        and int(req.get("max_tokens", 0)) == int(LOCKED_STUDENT_FINAL_MAX_TOKENS)
        and set(req) <= {"model", "messages", "n", "temperature", "max_tokens"}
    )


def _negative_controls(sample: Mapping[str, Any], author_strip: Callable[..., str]) -> dict[str, bool]:
    """Tampered copies of a real clean turn must each be reported, otherwise the checks see nothing."""
    raw, text = str(sample["raw"]), str(sample["text"])

    def look(r: str, t: str, b: str, *, final: bool = False, v5_text: Optional[str] = None) -> dict[str, Any]:
        return inspect_turn(
            r, t, b, v5_text=text if v5_text is None else v5_text, is_final_unseen=final, author_strip=author_strip
        )

    extra = look(raw, text + " x", text + " x")
    one_side = look(raw, text + " x", text)
    tagged = look(raw, text + " <think>", text + " <think>")
    double = "plan</think>second plan here</think>" + (text or "ok")
    v5_double = v5._sanitize_visible_text_local(
        str(v5.split_teacher_thinking_and_visible(double, assume_thinking=True)["visible_clean"])
    )
    kept_between = look(double, v5_double, v5_double, final=True, v5_text=v5_double)
    nonfinal = look(double, v5_double, v5_double, final=False, v5_text=v5_double)
    return {
        "extra_text_reported": bool(extra["author_diff"] and extra["faults"]["unregistered_diff_vs_v5"]),
        "one_sided_change_reported": bool(one_side["faults"]["tb_teacher_text_differs"]),
        "tag_reported": bool(tagged["faults"]["forbidden_tag_in_tb"]),
        "text_between_closes_reported": bool(kept_between["faults"]["between_close_think_text_in_tb"]),
        "nonfinal_double_close_reported": bool(nonfinal["faults"]["multi_close_nonfinal"]),
    }


DEFAULT_EXPECTED: dict[str, Any] = {
    "dialogues_per_arm": EXPECTED_DIALOGUES_PER_ARM,
    "teacher_turns_total": EXPECTED_TEACHER_TURNS_TOTAL,
    "teacher_turns_by_bucket": EXPECTED_TEACHER_TURNS_BY_BUCKET,
    "attempts_per_arm_mode": EXPECTED_ATTEMPTS_PER_ARM_MODE,
    "protocol_block_turns": EXPECTED_PROTOCOL_BLOCK_TURNS,
    "multi_close_turns": EXPECTED_MULTI_CLOSE_TURNS,
    "rule_turn_chars": EXPECTED_RULE_TURN_CHARS,
    "affected_dialogues": EXPECTED_AFFECTED_DIALOGUES,
}


def check_n_records(
    n_records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    source_ids: Sequence[str],
    dialogues_per_problem: int,
) -> list[str]:
    """Same strict validation the statistics apply to N, run before any GPU is used."""
    issues: list[str] = []
    for track in TRACK_FIELD_MAP:
        diag = validate_and_align_records(
            {(a, "N"): list(n_records_by_arm[a]) for a in T085_ARMS_ORDER},
            track=track,
            modes=("N",),
            expected_source_ids=list(source_ids),
            expected_dialogues_per_problem=dialogues_per_problem,
            strict=False,
        )["diagnostics"]
        issues.extend(f"{track}:{x}" for x in diag["issues"])
    return issues


async def run_pregpu_gate(
    *,
    prob_by_id: Mapping[str, Mapping[str, Any]],
    dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]],
    assume_thinking_by_arm: Mapping[str, Sequence[Any]],
    n_records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    tokenizer: Any,
    expected: Mapping[str, Any] = DEFAULT_EXPECTED,
    require_runtime_deps: bool = True,
    max_model_len: int = int(T085_PROTOCOL_CONFIG["student_max_model_len"]),
) -> dict[str, Any]:
    """Run the four release conditions. ``assume_thinking_by_arm`` holds the raw field or None if absent."""
    t0 = time.monotonic()
    author_strip, author_source = resolve_author_strip(required=require_runtime_deps)
    gen = int(LOCKED_STUDENT_FINAL_MAX_TOKENS)
    faults: dict[str, dict[str, int]] = {a: {k: 0 for k in TURN_FAULTS} for a in T085_ARMS_ORDER}
    structure = {a: 0 for a in T085_ARMS_ORDER}
    over_length = {"T": 0, "B": 0}
    max_total = {"T": 0, "B": 0}
    attempts = {a: {"T": 0, "B": 0} for a in T085_ARMS_ORDER}
    n_v5_mismatch = 0
    student_turn_mismatch = 0
    turns = {a: {"final_unseen": 0, "nonfinal_seen": 0} for a in T085_ARMS_ORDER}
    author_diffs: list[Position] = []
    protocol_hits: list[Position] = []
    multi_hits: list[Position] = []
    affected: dict[str, set[tuple[str, int]]] = {a: set() for a in T085_ARMS_ORDER}
    abnormal = {a: 0 for a in T085_ARMS_ORDER}
    self_talk = {a: 0 for a in T085_ARMS_ORDER}
    registered: list[dict[str, Any]] = []
    sample: Optional[dict[str, Any]] = None

    for arm in T085_ARMS_ORDER:
        for (sid, didx), dlg in sorted(dialogues_by_arm[arm].items()):
            raw_msgs = list(dlg["messages"])
            prob = prob_by_id.get(sid)
            if prob is None:
                structure[arm] += 1
                continue
            non_sys = [m for m in raw_msgs if str(m.get("role", "")) != "system"]
            items = [str(v["problem"]) for v in prob["selfbuilt_variants"]]
            if prob.get("author_variant") is not None:
                items.append(str(prob["author_variant"]["problem"]))
            orig = str(prob["problem"])
            inner: dict[str, list[dict[str, str]]] = {}
            v5_inner: dict[str, list[dict[str, str]]] = {}
            try:
                for mode, v5_build in (("T", v5.build_posttest_messages_T), ("B", v5.build_posttest_messages_B)):
                    reqs = await _capture(prob, raw_msgs, mode, require_runtime_deps=require_runtime_deps)
                    attempts[arm][mode] += sum(int(r["n"]) for r in reqs)
                    if len(reqs) != len(items) * (EXPECTED_POSTTEST_K // EXPECTED_POSTTEST_CHUNK_N):
                        structure[arm] += 1
                    by_final: dict[str, Sequence[Mapping[str, str]]] = {}
                    for r in reqs:
                        if not _request_shape_ok(r):
                            structure[arm] += 1
                        by_final.setdefault(str(r["messages"][-1]["content"]), r["messages"])
                    if len(by_final) != len(set(items)):
                        structure[arm] += 1
                    for tp in items:
                        ref = v5_build(raw_msgs, tp, original_problem=orig)
                        sent = list(by_final[str(ref[-1]["content"])])
                        if len(sent) != len(ref) or sent[0] != ref[0] or sent[-1] != ref[-1]:
                            structure[arm] += 1
                        if [m["role"] for m in sent] != [m["role"] for m in ref]:
                            structure[arm] += 1
                        if inner.setdefault(mode, sent[1:-1]) != sent[1:-1]:
                            structure[arm] += 1
                        v5_inner[mode] = list(ref[1:-1])
                        total = _count_prompt_tokens(tokenizer, sent) + gen
                        max_total[mode] = max(max_total[mode], total)
                        over_length[mode] += int(total > max_model_len)
                for tp in items:
                    if build_posttest_messages_N(
                        raw_msgs, tp, original_problem=orig, require_author_module=require_runtime_deps
                    ) != v5.build_posttest_messages_N(
                        raw_msgs, tp, original_problem=orig, require_author_module=require_runtime_deps
                    ):
                        n_v5_mismatch += 1
            except Exception:
                structure[arm] += 1
                continue
            if not len(non_sys) == len(inner["T"]) == len(inner["B"]) == len(v5_inner["B"]):
                structure[arm] += 1
                continue

            t_idx = 0
            for i, (msg, final) in enumerate(zip(non_sys, final_unseen_flags(non_sys))):
                t_text, b_text = inner["T"][i]["content"], inner["B"][i]["content"]
                if str(msg.get("role", "")) not in ("assistant", "teacher"):
                    if t_text != OMITTED_TURN_PLACEHOLDER or b_text != v5_inner["B"][i]["content"]:
                        student_turn_mismatch += 1
                    continue
                bucket = "final_unseen" if final else "nonfinal_seen"
                turns[arm][bucket] += 1
                raw = str(msg.get("content", ""))
                f = inspect_turn(
                    raw, t_text, b_text,
                    v5_text=v5_inner["T"][i]["content"], is_final_unseen=final, author_strip=author_strip,
                )
                for k, hit in f["faults"].items():
                    faults[arm][k] += int(hit)
                pos: Position = (arm, bucket, int(didx), t_idx)
                if f["author_diff"]:
                    author_diffs.append(pos)
                if RULE_PROTOCOL_BLOCK_DROPPED in f["rules"] or RULE_PROTOCOL_BLOCK_V5 in f["rules"]:
                    protocol_hits.append(pos)
                if RULE_MULTI_CLOSE_FINAL in f["rules"]:
                    multi_hits.append(pos)
                abnormal[arm] += int(f["abnormal_before_think"])
                self_talk[arm] += int(f["meta_self_talk"])
                if f["author_diff"] or f["abnormal_before_think"] or f["rules"]:
                    affected[arm].add((sid, int(didx)))
                    registered.append(
                        {
                            "arm": arm, "source_id": sid, "dialogue_idx": int(didx), "teacher_turn_idx": t_idx,
                            "bucket": bucket, "rules": f["rules"], "author_diff": f["author_diff"],
                            "abnormal_before_think": f["abnormal_before_think"],
                            "protocol_block_residual_chars_v5": f["protocol_block_residual_chars_v5"],
                            "seen_chars": f["seen_chars"], "v5_chars": f["v5_chars"], "sent_chars": f["sent_chars"],
                        }
                    )
                elif sample is None and t_text:
                    sample = {"raw": raw, "text": t_text}
                t_idx += 1

    controls = _negative_controls(sample, author_strip) if sample is not None else {"no_clean_turn_to_test": False}
    assume = {
        a: {
            "true": sum(1 for x in assume_thinking_by_arm[a] if x is True),
            "missing": sum(1 for x in assume_thinking_by_arm[a] if x is None),
            "not_true": sum(1 for x in assume_thinking_by_arm[a] if x is not None and x is not True),
        }
        for a in T085_ARMS_ORDER
    }
    n_dlg = {a: len(dialogues_by_arm[a]) for a in T085_ARMS_ORDER}
    want = int(expected["dialogues_per_arm"])
    turns_total = sum(sum(v.values()) for v in turns.values())
    turns_by_bucket = {b: sum(turns[a][b] for a in T085_ARMS_ORDER) for b in ("final_unseen", "nonfinal_seen")}
    rule_turn_chars = sorted(
        (r["arm"], r["bucket"], r["dialogue_idx"], r["teacher_turn_idx"], r["seen_chars"], r["v5_chars"])
        for r in registered
        if r["rules"]
    )
    n_issues = check_n_records(
        n_records_by_arm, source_ids=sorted(prob_by_id), dialogues_per_problem=max(1, want // max(1, len(prob_by_id)))
    )
    want_protocol = sorted(tuple(x) for x in expected["protocol_block_turns"])
    want_multi = sorted(tuple(x) for x in expected["multi_close_turns"])
    total_faults = {k: sum(faults[a][k] for a in T085_ARMS_ORDER) for k in TURN_FAULTS}
    checks = {
        "1_dialogues_complete": all(n_dlg[a] == want for a in T085_ARMS_ORDER),
        "1_teacher_turns_complete": turns_total == int(expected["teacher_turns_total"])
        and turns_by_bucket == dict(expected["teacher_turns_by_bucket"]),
        "1_n_records_ok": not n_issues,
        # Echo follows the T-070 protocol: the key is absent and the value is fixed to True.
        "1_assume_thinking": all(assume[a]["not_true"] == 0 for a in T085_ARMS_ORDER)
        and assume["A7"]["missing"] == 0
        and assume["Eduardo"]["missing"] == 0,
        "1_length_within_limit": sum(over_length.values()) == 0,
        "1_structure_ok": sum(structure.values()) == 0,
        "1_attempts_as_planned": all(
            attempts[a][m] == int(expected["attempts_per_arm_mode"]) for a in T085_ARMS_ORDER for m in ("T", "B")
        ),
        "2_no_forbidden_tag": total_faults["forbidden_tag_in_tb"] == 0,
        "2_no_think_leak": total_faults["structural_think_leak_in_tb"] == 0,
        "2_no_text_between_closes": total_faults["between_close_think_text_in_tb"] == 0,
        "3_author_diff_only_registered": sorted(author_diffs) == sorted(want_protocol + want_multi),
        "3_protocol_block_only_registered": sorted(protocol_hits) == want_protocol,
        "3_multi_close_only_registered": sorted(multi_hits) == want_multi
        and total_faults["multi_close_nonfinal"] == 0,
        "3_rule_turn_lengths_as_registered": rule_turn_chars == sorted(tuple(x) for x in expected["rule_turn_chars"]),
        "3_affected_dialogues_as_registered": {a: len(affected[a]) for a in T085_ARMS_ORDER}
        == dict(expected["affected_dialogues"]),
        "3_no_other_private_block": total_faults["memory_block_in_visible"] == 0
        and total_faults["unclosed_tag_in_visible"] == 0,
        "3_negative_controls_reported": all(controls.values()),
        "4_other_turns_equal_v5": total_faults["unregistered_diff_vs_v5"] == 0
        and total_faults["tb_teacher_text_differs"] == 0,
        "4_n_equals_v5": n_v5_mismatch == 0,
        "4_student_turns_equal_v5": student_turn_mismatch == 0,
    }
    failed = [k for k, ok in checks.items() if not ok]
    return {
        "status": "T085_PREGPU_GATE_OK" if not failed else "T085_PREGPU_GATE_STOP",
        "rc": 0 if not failed else 2,
        "checks": checks,
        "failed_checks": failed,
        "n_dialogues": n_dlg,
        "teacher_turns": {**turns, "total": turns_total},
        "assume_thinking": assume,
        "n_record_issues": n_issues,
        "planned_attempts": attempts,
        "max_prompt_plus_800": max_total,
        "over_length": over_length,
        "structure_errors": structure,
        "faults_by_arm": faults,
        "author_diffs": sorted(author_diffs),
        "protocol_block_hits": sorted(protocol_hits),
        "multi_close_hits": sorted(multi_hits),
        "affected_dialogues": {a: len(affected[a]) for a in T085_ARMS_ORDER},
        "abnormal_before_think": abnormal,
        "self_talk_phrase_hits_report_only": self_talk,
        "n_v5_mismatch": n_v5_mismatch,
        "student_turn_mismatch": student_turn_mismatch,
        "negative_controls": controls,
        "author_strip_source": author_source,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "registry": {
            "registered_turns": registered,
            "descriptive_exclusion_keys": {a: sorted([list(k) for k in affected[a]]) for a in T085_ARMS_ORDER},
        },
    }


def lock_registry(run_dir: Path, gate: Mapping[str, Any]) -> Path:
    """Write the registry before any score exists; a different later registry is refused."""
    if gate["rc"] != 0:
        raise RuntimeError(f"HARD STOP: pre-GPU gate failed: {gate['failed_checks']}")
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = run_dir / REGISTRY_NAME
    body = json.loads(json.dumps(gate["registry"]))
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in body} != body:
            raise RuntimeError(f"HARD STOP: {path} was locked earlier with different turns; not overwriting")
        return path
    if any((run_dir / "full" / "transcripts").glob("*.jsonl")):
        raise RuntimeError("HARD STOP: scores exist but no locked registry; cannot register turns after scoring")
    body["gate_status"] = gate["status"]
    body["locked_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def load_and_verify_registry(
    run_dir: Path, dialogues_by_arm: Mapping[str, Mapping[tuple[str, int], Mapping[str, Any]]]
) -> dict[str, Any]:
    """The scoring run must hit exactly the turns that were locked by the gate."""
    path = run_dir / REGISTRY_NAME
    if not path.is_file():
        raise RuntimeError(f"HARD STOP: {path} missing; the pre-GPU gate has not passed")
    reg = json.loads(path.read_text(encoding="utf-8"))
    locked = [
        [r["arm"], r["source_id"], r["dialogue_idx"], r["teacher_turn_idx"], r["rules"]]
        for r in reg["registered_turns"]
        if r["rules"]
    ]
    if reg.get("gate_status") != "T085_PREGPU_GATE_OK" or sorted(locked) != sorted(collect_rule_hits(dialogues_by_arm)):
        raise RuntimeError("HARD STOP: cleaning-rule hits differ from the locked registry")
    return reg


def print_gate_receipt(gate: Mapping[str, Any]) -> None:
    def show(pos: Sequence[Sequence[Any]]) -> str:
        return ";".join(f"{a}/{b}/dialogue{d}/turn{t}" for a, b, d, t in pos) or "none"

    print("--- pre-GPU gate (counts and positions only) ---")
    print(f"gate_status: {gate['status']}")
    print(f"gate_failed_checks: {','.join(gate['failed_checks']) or 'none'}")
    print(f"gate_dialogues: {json.dumps(gate['n_dialogues'])}")
    tt = gate["teacher_turns"]
    print(
        f"gate_teacher_turns: total={tt['total']} "
        f"final_unseen={sum(tt[a]['final_unseen'] for a in T085_ARMS_ORDER)} "
        f"nonfinal_seen={sum(tt[a]['nonfinal_seen'] for a in T085_ARMS_ORDER)}"
    )
    print(f"gate_assume_thinking: {json.dumps(gate['assume_thinking'])}")
    print(f"gate_n_record_issues: {';'.join(gate['n_record_issues']) or 'none'}")
    print(
        f"gate_max_prompt_plus_800: T={gate['max_prompt_plus_800']['T']} B={gate['max_prompt_plus_800']['B']} "
        f"over_limit={sum(gate['over_length'].values())}"
    )
    print(f"gate_structure_errors: {sum(gate['structure_errors'].values())}")
    for k in TURN_FAULTS:
        print(f"gate_fault_{k}: {sum(gate['faults_by_arm'][a][k] for a in T085_ARMS_ORDER)}")
    print(f"gate_author_diffs: {show(gate['author_diffs'])}")
    print(f"gate_protocol_block: {show(gate['protocol_block_hits'])}")
    for r in gate["registry"]["registered_turns"]:
        if r["rules"]:
            print(
                f"gate_rule_turn: {r['arm']}/{r['bucket']}/dialogue{r['dialogue_idx']}/turn{r['teacher_turn_idx']} "
                f"rules={','.join(r['rules'])} block_residual_chars_v5={r['protocol_block_residual_chars_v5']} "
                f"chars_seen={r['seen_chars']} chars_v5={r['v5_chars']} chars_v6={r['sent_chars']}"
            )
    print(f"gate_multi_close: {show(gate['multi_close_hits'])}")
    print(f"gate_affected_dialogues: {json.dumps(gate['affected_dialogues'])}")
    print(f"gate_self_talk_phrases_report_only: {json.dumps(gate['self_talk_phrase_hits_report_only'])}")
    print(f"gate_n_vs_v5_mismatch: {gate['n_v5_mismatch']}")
    print(f"gate_student_turn_mismatch: {gate['student_turn_mismatch']}")
    print(f"gate_negative_controls: {json.dumps(gate['negative_controls'])}")
    print(f"gate_author_source: {gate['author_strip_source']}")
    print(f"gate_wall_seconds: {gate['wall_seconds']}")
