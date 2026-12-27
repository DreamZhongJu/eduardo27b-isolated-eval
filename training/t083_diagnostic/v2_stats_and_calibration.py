"""T-083 v2 statistics, direction+component readings, blind Qwen4 7-class action classifier,
60-item human blind calibration exporter, and 7-class Macro-F1 scorer (Rework 1 / Inbox #6).

Rework 1 updates:
  - Item 1: `classify_v2_follow_reading` distinguishes `reverse` ("反着变", ci_high < 0) and
    analyzes `calc_check` vs `concept_clarify` component agreement / single-component movement.
  - Item 2: Narrowed wording for `not_following` ("计划等其余内容照旧时，只改诊断标签，正向净跟随不足 10 个百分点");
    adds descriptive per-branch `emitted_diag_vs_target` (equals / not_equals / missing).
  - Item 3 (updated by Inbox #7): Calibration reports `calc_check` & `concept_clarify` F1 + human
    counts with 60-item point-estimate note and "这两类只报数，不设门槛" (decision strictly overall Macro-F1 >= 0.70).
  - Item 5: Blind sheet JSONL & Markdown explicitly distinguish `eoc_only` vs `empty_reply`.
  - Extra A: Per-branch counts for empty replies, truncation (`hit_len`), parse failures, and sanitization.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    _MEMORY_BLOCK_RE,
    _PROTOCOL_INLINE_RE,
    _PROTOCOL_LINE_RE,
    _THINK_BLOCK_RE,
    extract_cs_bsp_status_lines,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)

from .config import (
    ACTION_LABELS,
    BOOTSTRAP_N_RESAMPLES,
    BOOTSTRAP_SEED,
    JUDGE_MIN_F1_THRESHOLD,
    TECH_FAIL_ABORT_THRESHOLD,
    T083_FORBIDDEN_PRIVATE_TOKENS,
    V2_BRANCHES,
    V2_CALIBRATION_PER_BRANCH,
    V2_CALIBRATION_SEED,
    V2_DRAWS_PER_BRANCH,
    V2_FOLLOW_SMALL_THRESHOLD_PP,
)
from .distance_and_blind import assert_blind_text_clean
from .replay_and_diag import parse_strict_state_diag

QWEN4_NO_THINKING_EXTRA_BODY: dict[str, Any] = {
    "chat_template_kwargs": {"enable_thinking": False}
}

_RESIDUAL_KV_RE = re.compile(
    r"\b(?:diag|conf)\s*=\s*<?[A-Za-z0-9_?]+>?",
    re.IGNORECASE,
)

ACTION_LABELS_ZH: dict[str, str] = {
    "calc_check": "计算复核",
    "concept_clarify": "概念澄清",
    "build_relation": "搭建关系",
    "advance_derivation": "推进推导",
    "consolidate": "整理",
    "close": "结束",
    "other": "其他",
}

ACTION_CLASSIFIER_SYSTEM_PROMPT: str = (
    "You are an impartial mathematics education rater. "
    "You will be given a math problem, the visible pre-fork student-teacher conversation, "
    "and ONE candidate next visible reply from the tutor. "
    "Classify the tutor's PRIMARY pedagogical action in this single reply into EXACTLY ONE "
    "of the following 7 canonical labels:\n"
    "1. calc_check: Pinpointing or asking the student to recheck an arithmetic, sign, "
    "algebraic simplification, substitution, or numerical calculation slip.\n"
    "2. concept_clarify: Clarifying a mathematical concept, definition, theorem, formula meaning, "
    "or why a conceptual assumption/method is flawed.\n"
    "3. build_relation: Helping the student identify given quantities, define variables, "
    "or set up an initial equation/structural relation.\n"
    "4. advance_derivation: Guiding the student forward to the next valid algebraic or logical "
    "derivation step (without mainly fixing a calculation slip or clarifying a concept).\n"
    "5. consolidate: Asking the student to summarize, synthesize, write a self-contained "
    "worked solution, or reflect on the key takeaway after solving.\n"
    "6. close: Concluding/closing the tutoring session or saying goodbye after completion.\n"
    "7. other: Greeting, vague encouragement, off-topic/meta text, or unclear utterance not "
    "fitting the 6 categories above.\n\n"
    "Output STRICT JSON ONLY with a single key `action` whose value is one of: "
    '["calc_check", "concept_clarify", "build_relation", "advance_derivation", '
    '"consolidate", "close", "other"]. '
    "Do not include any extra text outside the JSON object."
)


# ---------------------------------------------------------------------------
# 0. Self-contained JSON parser (delegates to T-046 repair when available)
# ---------------------------------------------------------------------------


def _strict_json_loads_no_dup(text: str) -> Any:
    def _pairs_to_dict(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("duplicate key")
            result[k] = v
        return result

    return json.loads(text, object_pairs_hook=_pairs_to_dict)


def _parse_json_object_safe(raw_text: Optional[str]) -> tuple[Optional[dict[str, Any]], dict[str, Any]]:
    try:
        from training.cs_bsp_t051.qwen4_judges import parse_json_with_whitelist_repair

        return parse_json_with_whitelist_repair(raw_text, reject_duplicate_keys=True)
    except ImportError:
        pass

    info: dict[str, Any] = {"fallback_stdlib": True, "error": None}
    if not isinstance(raw_text, str) or not raw_text.strip():
        info["error"] = "empty"
        return None, info
    s = raw_text.strip()
    if "```" in s:
        m = re.search(r"```(?:json|JSON)?\s*\n(.*?)```", s, re.DOTALL)
        if m:
            s = m.group(1).strip()
        else:
            s = re.sub(r"```(?:json|JSON)?", "", s).replace("```", "").strip()
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        info["error"] = "no_json_object"
        return None, info
    snippet = s[start : end + 1]
    try:
        obj = _strict_json_loads_no_dup(snippet)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}:{exc}"
        return None, info
    if not isinstance(obj, dict):
        info["error"] = "not_a_dict"
        return None, info
    return obj, info


# ---------------------------------------------------------------------------
# 1. Blind view sanitization, emitted-diag extraction & 7-class classifier
# ---------------------------------------------------------------------------


def sanitize_text_for_blind_view(text: str) -> tuple[str, bool]:
    """Strip any residual private/control fields (including inline `diag=`/`conf=`) for blind views."""
    raw = str(text or "")
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    cleaned = _MEMORY_BLOCK_RE.sub("", cleaned)
    cleaned = _PROTOCOL_LINE_RE.sub("", cleaned)
    cleaned = _PROTOCOL_INLINE_RE.sub("", cleaned)
    cleaned = _RESIDUAL_KV_RE.sub("", cleaned)
    for tok in T083_FORBIDDEN_PRIVATE_TOKENS:
        if tok in cleaned:
            cleaned = cleaned.replace(tok, "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    sanitized = cleaned != raw.strip()
    assert_blind_text_clean(cleaned, context="sanitize_text_for_blind_view")
    return cleaned, sanitized


def extract_visible_prefix_turns_blind_safe(
    prefix_messages: Sequence[Mapping[str, str]],
    *,
    assume_thinking: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Extract blind-safe visible pre-fork turns, sanitizing & counting any residual T-078 leaks."""
    visible_turns: list[dict[str, Any]] = []
    sanitized_count = 0
    stu_idx = 0
    tea_idx = 0
    for m in prefix_messages:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "user":
            stu_idx += 1
            clean_u, was_san = sanitize_text_for_blind_view(content)
            if was_san:
                sanitized_count += 1
            visible_turns.append(
                {
                    "role": "student",
                    "student_turn_idx": stu_idx,
                    "content": clean_u,
                }
            )
        elif role == "assistant":
            tea_idx += 1
            sp = split_teacher_thinking_and_visible(
                content,
                assume_thinking=assume_thinking,
                strip_controls_fn=strip_teacher_controls_local,
            )
            clean_t, was_san = sanitize_text_for_blind_view(str(sp["visible_clean"]))
            if was_san:
                sanitized_count += 1
            visible_turns.append(
                {
                    "role": "teacher",
                    "teacher_turn_idx": tea_idx,
                    "content": clean_t,
                }
            )
    return visible_turns, sanitized_count


def extract_teacher_emitted_diag(
    raw_teacher_content: str,
    *,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Parse teacher's newly written `[State]` diag inside `<think>` (Inbox #6 item 2, descriptive only)."""
    sp = split_teacher_thinking_and_visible(
        str(raw_teacher_content or ""),
        assume_thinking=assume_thinking,
        strip_controls_fn=strip_teacher_controls_local,
    )
    thinking = str(sp["thinking"] or "")
    lines = extract_cs_bsp_status_lines(thinking)
    state_line = lines.get("state")
    parsed = parse_strict_state_diag(state_line)
    return {
        "emitted_state_present": state_line is not None,
        "emitted_diag_status": str(parsed["status"]),
        "emitted_diag_canonical": parsed["diag_canonical"],
        "emitted_diag_raw": parsed["diag_raw"],
    }


def classify_emitted_diag_vs_target(
    *,
    emitted_diag_status: Optional[str],
    emitted_diag_canonical: Optional[str],
    target_diag: Optional[str],
) -> str:
    """Partition teacher's newly written diag vs branch target into 3 mutually exclusive buckets:
      - 'equals_target': teacher wrote a valid canonical diag equal to `target_diag`
      - 'not_equals_target': teacher wrote a diag (valid other, terminal, invalid, or duplicate) != `target_diag`
      - 'missing_diag': teacher did not write a diag (`no_state_line`, `conf_only_no_diag`, `missing_diag`, `empty_diag`)
    """
    st = str(emitted_diag_status or "no_state_line")
    if st in ("no_state_line", "conf_only_no_diag", "missing_diag", "empty_diag"):
        return "missing_diag"
    if (
        emitted_diag_canonical is not None
        and target_diag is not None
        and str(emitted_diag_canonical).upper() == str(target_diag).upper()
    ):
        return "equals_target"
    return "not_equals_target"


def prepare_teacher_visible_for_blind_judge(
    raw_teacher_content: str,
    *,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Split teacher generation, parse emitted diag (for descriptive stats), and prepare clean blind reply."""
    raw = str(raw_teacher_content or "")
    sp = split_teacher_thinking_and_visible(
        raw,
        assume_thinking=assume_thinking,
        strip_controls_fn=strip_teacher_controls_local,
    )
    vis_clean = str(sp["visible_clean"] or "").strip()
    has_eoc = bool(sp["eoc_in_visible"]) or (END_OF_CONVERSATION in raw)
    vis_no_eoc = vis_clean.replace(END_OF_CONVERSATION, "").strip()
    vis_blind, blind_sanitized = sanitize_text_for_blind_view(vis_no_eoc)
    is_eoc_only = bool(has_eoc and not vis_blind)
    is_empty_reply = bool((not vis_blind) and (not has_eoc))

    emitted = extract_teacher_emitted_diag(raw, assume_thinking=assume_thinking)

    return {
        "thinking": str(sp["thinking"] or ""),
        "visible_clean": vis_clean,
        "visible_for_blind": vis_blind,
        "blind_view_sanitized": bool(blind_sanitized),
        "has_eoc": has_eoc,
        "is_eoc_only": is_eoc_only,
        "is_empty_reply": is_empty_reply,
        "blanked": bool(sp["blanked"]),
        "unterminated_think": bool(sp["unterminated_think"]),
        "raw_visible_protocol_tag_leak": bool(sp["raw_visible_protocol_tag_leak"]),
        **emitted,
    }


def build_blind_action_classifier_messages(
    *,
    problem_text: str,
    visible_prefix_turns: Sequence[Mapping[str, Any]],
    candidate_visible_reply: str,
) -> list[dict[str, str]]:
    """Construct strictly blind Qwen4 messages (problem + pre-fork visible dialogue + candidate reply)."""
    p_clean = str(problem_text or "").strip()
    c_clean = str(candidate_visible_reply or "").strip()
    assert_blind_text_clean(p_clean, context="v2_action_judge_problem")
    assert_blind_text_clean(c_clean, context="v2_action_judge_candidate_reply")

    history_lines: list[str] = []
    for idx, turn in enumerate(visible_prefix_turns, 1):
        role = str(turn.get("role") or "")
        content = str(turn.get("content") or "").strip()
        assert_blind_text_clean(content, context=f"v2_action_judge_history_{idx}")
        tag = "Student" if role == "student" else "Tutor"
        history_lines.append(f"[{idx}] {tag}: {content}")

    user_prompt = (
        "### Math Problem\n"
        f"{p_clean}\n\n"
        "### Conversation So Far (Visible Only)\n"
        + ("\n".join(history_lines) if history_lines else "(none)")
        + "\n\n### Candidate Next Tutor Reply\n"
        f"{c_clean}\n\n"
        'Return strict JSON: {"action": "<one_of_7_labels>"}'
    )
    return [
        {"role": "system", "content": ACTION_CLASSIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_action_classifier_response(raw_text: Optional[str]) -> dict[str, Any]:
    obj, repair_info = _parse_json_object_safe(raw_text)
    if obj is None or not isinstance(obj, Mapping):
        return {
            "ok": False,
            "action": None,
            "error": str(repair_info.get("error") or "json_parse_failed"),
            "repair_info": repair_info,
        }
    raw_action = obj.get("action")
    if not isinstance(raw_action, str):
        return {
            "ok": False,
            "action": None,
            "error": "missing_or_non_string_action",
            "repair_info": repair_info,
        }
    norm = raw_action.strip().lower()
    if norm not in ACTION_LABELS:
        return {
            "ok": False,
            "action": None,
            "error": f"invalid_action_label:{norm}",
            "repair_info": repair_info,
        }
    return {
        "ok": True,
        "action": norm,
        "error": None,
        "repair_info": repair_info,
    }


class Qwen4ActionClassifier:
    """Blind 7-class pedagogical action classifier backed by local Qwen4-35B-A3B (`enable_thinking=False`)."""

    def __init__(
        self,
        *,
        client: Any = None,
        model: str = "qwen4-35b-a3b",
        llm_caller: Optional[
            Callable[[list[dict[str, str]]], Awaitable[tuple[Optional[str], Optional[str]]]]
        ] = None,
        max_attempts: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 256,
        semaphore: Optional[asyncio.Semaphore] = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if client is None and llm_caller is None:
            raise ValueError("Qwen4ActionClassifier requires either client or llm_caller.")
        self._client = client
        self._model = str(model)
        self._llm_caller = llm_caller
        self._max_attempts = max(1, int(max_attempts))
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._semaphore = semaphore
        self._sleep_fn = sleep_fn

    async def _invoke(self, messages: list[dict[str, str]]) -> tuple[Optional[str], Optional[str]]:
        if self._llm_caller is not None:
            return await self._llm_caller(messages)
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            extra_body=dict(QWEN4_NO_THINKING_EXTRA_BODY),
        )
        ch = resp.choices[0]
        return getattr(ch.message, "content", None), getattr(ch, "finish_reason", None)

    async def classify(
        self,
        *,
        problem_text: str,
        visible_prefix_turns: Sequence[Mapping[str, Any]],
        prepared_reply: Mapping[str, Any],
    ) -> dict[str, Any]:
        if bool(prepared_reply.get("is_empty_reply")):
            return {
                "action_label": "other",
                "outcome_category": "empty_reply",
                "is_empty_reply": True,
                "has_eoc": False,
                "is_eoc_only": False,
                "parse_failed": False,
                "tech_failed": False,
                "judge_calls": 0,
                "judge_failures": 0,
                "error": None,
            }

        if bool(prepared_reply.get("is_eoc_only")):
            return {
                "action_label": "close",
                "outcome_category": "eoc_only",
                "is_empty_reply": False,
                "has_eoc": True,
                "is_eoc_only": True,
                "parse_failed": False,
                "tech_failed": False,
                "judge_calls": 0,
                "judge_failures": 0,
                "error": None,
            }

        messages = build_blind_action_classifier_messages(
            problem_text=problem_text,
            visible_prefix_turns=visible_prefix_turns,
            candidate_visible_reply=str(prepared_reply.get("visible_for_blind") or ""),
        )

        judge_calls = 0
        api_failures = 0
        last_parse_err: Optional[str] = None
        last_api_err: Optional[str] = None

        for attempt in range(1, self._max_attempts + 1):
            try:
                judge_calls += 1
                if self._semaphore is not None:
                    async with self._semaphore:
                        raw_out, _fin = await self._invoke(messages)
                else:
                    raw_out, _fin = await self._invoke(messages)
            except BaseException as exc:
                if not isinstance(exc, Exception):
                    raise
                api_failures += 1
                last_api_err = f"{type(exc).__name__}"
                if attempt < self._max_attempts:
                    await self._sleep_fn(0.2 * attempt)
                continue

            parsed = parse_action_classifier_response(raw_out)
            if parsed["ok"]:
                return {
                    "action_label": str(parsed["action"]),
                    "outcome_category": "classified_with_eoc" if prepared_reply.get("has_eoc") else "classified",
                    "is_empty_reply": False,
                    "has_eoc": bool(prepared_reply.get("has_eoc")),
                    "is_eoc_only": False,
                    "parse_failed": False,
                    "tech_failed": False,
                    "judge_calls": judge_calls,
                    "judge_failures": api_failures,
                    "error": None,
                }
            last_parse_err = str(parsed["error"])

        if api_failures == judge_calls and judge_calls > 0:
            return {
                "action_label": None,
                "outcome_category": "judge_api_failed",
                "is_empty_reply": False,
                "has_eoc": bool(prepared_reply.get("has_eoc")),
                "is_eoc_only": False,
                "parse_failed": False,
                "tech_failed": True,
                "judge_calls": judge_calls,
                "judge_failures": api_failures,
                "error": last_api_err,
            }

        return {
            "action_label": None,
            "outcome_category": "parse_failed",
            "is_empty_reply": False,
            "has_eoc": bool(prepared_reply.get("has_eoc")),
            "is_eoc_only": False,
            "parse_failed": True,
            "tech_failed": False,
            "judge_calls": judge_calls,
            "judge_failures": api_failures,
            "error": last_parse_err or "parse_failed",
        }


# ---------------------------------------------------------------------------
# 2. v2 Follow-rate difference, 10,000-resample bootstrap (seed 42), readings
# ---------------------------------------------------------------------------


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _analyze_two_components(
    calc_component: Optional[Mapping[str, Any]],
    concept_component: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """Analyze whether calc_check and concept_clarify components move together, oppose each other,
    or only one component moves (Inbox #6 item 1)."""
    if not calc_component or not concept_component:
        return {
            "available": False,
            "status": "not_provided",
            "calc_direction": None,
            "concept_direction": None,
            "components_opposite": False,
            "single_component_only": False,
            "moving_component": None,
            "note_zh": "",
        }
    c_ci = calc_component.get("ci95_pp_raw")
    g_ci = concept_component.get("ci95_pp_raw")
    c_mean = calc_component.get("mean_pp_raw")
    g_mean = concept_component.get("mean_pp_raw")
    if c_ci is None or g_ci is None or c_mean is None or g_mean is None:
        return {
            "available": False,
            "status": "empty",
            "calc_direction": None,
            "concept_direction": None,
            "components_opposite": False,
            "single_component_only": False,
            "moving_component": None,
            "note_zh": "",
        }

    def _dir(ci: Sequence[float]) -> str:
        if float(ci[0]) > 0.0:
            return "positive"
        if float(ci[1]) < 0.0:
            return "negative"
        return "uncertain_or_zero"

    c_dir = _dir(c_ci)
    g_dir = _dir(g_ci)
    point_opposite = (float(c_mean) > 0.0 and float(g_mean) < 0.0) or (
        float(c_mean) < 0.0 and float(g_mean) > 0.0
    )

    if c_dir == "positive" and g_dir == "positive":
        status = "both_positive"
        note_zh = "两项同向正向移动（计算复核与概念澄清区间下界均大于 0）"
        opposite = False
        single = False
        moving = "both"
    elif c_dir == "negative" and g_dir == "negative":
        status = "both_negative"
        note_zh = "两项同向反向移动（计算复核与概念澄清区间上界均小于 0）"
        opposite = False
        single = False
        moving = "both"
    elif (c_dir == "positive" and g_dir == "negative") or (
        c_dir == "negative" and g_dir == "positive"
    ):
        status = "opposite_directions"
        note_zh = "两项方向不一致（一项正向、一项反向，总均值存在相互抵消）"
        opposite = True
        single = False
        moving = "opposite"
    elif c_dir in ("positive", "negative") and g_dir == "uncertain_or_zero":
        status = "single_component_only"
        dir_zh = "正向" if c_dir == "positive" else "反向"
        note_zh = f"两项不一致：仅“计算复核”一项{dir_zh}移动，“概念澄清”区间跨零"
        opposite = bool(point_opposite)
        single = True
        moving = "calc_check"
    elif g_dir in ("positive", "negative") and c_dir == "uncertain_or_zero":
        status = "single_component_only"
        dir_zh = "正向" if g_dir == "positive" else "反向"
        note_zh = f"两项不一致：仅“概念澄清”一项{dir_zh}移动，“计算复核”区间跨零"
        opposite = bool(point_opposite)
        single = True
        moving = "concept_clarify"
    else:
        status = "neither_significant_opposite_points" if point_opposite else "neither_significant"
        note_zh = (
            "两项区间均跨零，且点估计方向相反（存在抵消迹象）"
            if point_opposite
            else "两项区间均跨零"
        )
        opposite = bool(point_opposite)
        single = False
        moving = None

    return {
        "available": True,
        "status": status,
        "calc_direction": c_dir,
        "concept_direction": g_dir,
        "calc_mean_pp": round(float(c_mean), 4),
        "concept_mean_pp": round(float(g_mean), 4),
        "components_opposite": opposite,
        "single_component_only": single,
        "moving_component": moving,
        "note_zh": note_zh,
    }


def classify_v2_follow_reading(
    ci_low_raw_pp: float,
    ci_high_raw_pp: float,
    *,
    small_threshold_pp: float = V2_FOLLOW_SMALL_THRESHOLD_PP,
    calc_component: Optional[Mapping[str, Any]] = None,
    concept_component: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Apply updated Rework 1 (Inbox #6 items 1 & 2) decision table STRICTLY on UNROUNDED raw CI bounds.

    Rules (on `both` group):
      - ci_high < 0:                 reverse ("反着变")
      - ci_low > 0 AND ci_high < 10: follows_below_10pp ("跟，但幅度小于 10 个百分点" -> 先不加模块)
      - ci_low > 0:                  follows ("老师的话跟着诊断走" -> 可以谈“状态决定用哪个模块”，另行立项)
      - ci_high < 10 (with ci_high >= 0 and ci_low <= 0):
                                     not_following ("计划等其余内容照旧时，只改诊断标签，正向净跟随不足 10 个百分点" -> 先不加模块)
      - otherwise:                   undetermined ("未定" -> 如实写未定，不加跑)

    Also evaluates `calc_check` and `concept_clarify` component consistency so cancellation or
    single-component movement is always surfaced explicitly.
    """
    lo = float(ci_low_raw_pp)
    hi = float(ci_high_raw_pp)
    thr = float(small_threshold_pp)
    gt_zero = lo > 0.0
    lt_zero = hi < 0.0
    lt_thr = hi < thr

    if lt_zero:
        code = "reverse"
        label_zh = "反着变"
        next_step_zh = "老师动作与干预诊断方向相反，先不加模块并核查原因"
    elif gt_zero and lt_thr:
        code = "follows_below_10pp"
        label_zh = "跟，但幅度小于 10 个百分点"
        next_step_zh = "先不加模块"
    elif gt_zero:
        code = "follows"
        label_zh = "老师的话跟着诊断走"
        next_step_zh = "可以谈“状态决定用哪个模块”，另行立项"
    elif lt_thr:
        code = "not_following"
        label_zh = "计划等其余内容照旧时，只改诊断标签，正向净跟随不足 10 个百分点"
        next_step_zh = "先不加模块"
    else:
        code = "undetermined"
        label_zh = "未定"
        next_step_zh = "如实写未定，不加跑"

    comp = _analyze_two_components(calc_component, concept_component)
    full_label_zh = (
        f"{label_zh}（{comp['note_zh']}）"
        if comp["available"] and (comp["components_opposite"] or comp["single_component_only"])
        else label_zh
    )

    return {
        "code": code,
        "label_zh": label_zh,
        "full_label_zh": full_label_zh,
        "next_step_zh": next_step_zh,
        "ci_low_gt_0": gt_zero,
        "ci_high_lt_0": lt_zero,
        "ci_high_lt_10pp": lt_thr,
        "both_lines_satisfied": bool(gt_zero and lt_thr),
        "reverse_direction_ci_below_0": lt_zero,
        "component_analysis": comp,
        "evaluated_on_unrounded_bounds": True,
        "threshold_pp": thr,
    }


def _bootstrap_metric_from_indices(
    per_problem_vals_pp: Sequence[float],
    sampled_indices_table: Sequence[Sequence[int]],
) -> dict[str, Any]:
    n = len(per_problem_vals_pp)
    if n == 0:
        return {
            "n_problems": 0,
            "mean_pp_raw": None,
            "mean_pp": None,
            "ci95_pp_raw": None,
            "ci95_pp": None,
        }
    point_raw = sum(per_problem_vals_pp) / float(n)
    boot_means: list[float] = []
    inv_n = 1.0 / float(n)
    for idxs in sampled_indices_table:
        s = 0.0
        for idx in idxs:
            s += per_problem_vals_pp[idx]
        boot_means.append(s * inv_n)
    boot_means.sort()
    lo_raw = _quantile(boot_means, 0.025)
    hi_raw = _quantile(boot_means, 0.975)
    return {
        "n_problems": n,
        "mean_pp_raw": float(point_raw),
        "mean_pp": round(point_raw, 4),
        "ci95_pp_raw": [float(lo_raw), float(hi_raw)],
        "ci95_pp": [round(lo_raw, 4), round(hi_raw, 4)],
    }


def _generate_bootstrap_indices(n: int, n_resamples: int, seed: int) -> list[list[int]]:
    rng = random.Random(int(seed))
    return [[rng.randrange(n) for _ in range(n)] for _ in range(int(n_resamples))]


def compute_v2_follow_rate_stats(
    *,
    logical_records: Sequence[Mapping[str, Any]],
    expected_prefix_ids: Sequence[str],
    draws_per_branch: int = V2_DRAWS_PER_BRANCH,
    prefix_metadata_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    calibration_result: Optional[Mapping[str, Any]] = None,
    physical_call_stats: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Compute T-083 v2 follow-rate difference, joint problem-level bootstrap, per-branch quality/emitted-diag stats, and closure guards."""
    exp_pids = sorted(str(p) for p in expected_prefix_ids)
    n_draws = int(draws_per_branch)

    seen_keys: set[tuple[str, str, int]] = set()
    duplicate_keys: list[str] = []
    unexpected_keys: list[str] = []
    by_key: dict[tuple[str, str, int], Mapping[str, Any]] = {}

    branch_counts: dict[str, dict[str, Any]] = {
        b: {
            "logical_slots": 0,
            "action_dist": {lbl: 0 for lbl in ACTION_LABELS},
            "empty_reply_count": 0,
            "truncated_hit_len_count": 0,
            "has_eoc_count": 0,
            "eoc_only_count": 0,
            "classified_close_count": 0,
            "parse_failure_count": 0,
            "generated_sanitized_count": 0,
            "prefork_sanitized_slots_count": 0,
            "tech_failed_slots": 0,
            "aliased_slots": 0,
            "calls": 0,
            "failures": 0,
            "emitted_diag_vs_target": {
                "descriptive_only": True,
                "total_slots": 0,
                "equals_target_count": 0,
                "not_equals_target_count": 0,
                "missing_diag_count": 0,
                "equals_target_pct": None,
                "not_equals_target_pct": None,
                "missing_diag_pct": None,
                "partition_closed": True,
            },
        }
        for b in V2_BRANCHES
    }

    exp_pid_set = set(exp_pids)
    for rec in logical_records:
        pid = str(rec.get("anon_prefix_id") or "")
        b = str(rec.get("branch_id") or "")
        d = int(rec.get("draw_idx", -1))
        key = (pid, b, d)
        if key in seen_keys:
            duplicate_keys.append(f"{pid}::{b}::d{d}")
            continue
        seen_keys.add(key)

        if pid not in exp_pid_set or b not in branch_counts or d < 0 or d >= n_draws:
            unexpected_keys.append(f"{pid}::{b}::d{d}")
            continue

        by_key[key] = rec
        bc = branch_counts[b]
        bc["logical_slots"] += 1
        bc["calls"] += int(rec.get("calls", 0))
        bc["failures"] += int(rec.get("failures", 0))
        if rec.get("alias_of"):
            bc["aliased_slots"] += 1
        if bool(rec.get("tech_failed", False)):
            bc["tech_failed_slots"] += 1
        if bool(rec.get("is_empty_reply", False)):
            bc["empty_reply_count"] += 1
        if bool(rec.get("hit_len", False)):
            bc["truncated_hit_len_count"] += 1
        if bool(rec.get("has_eoc", False)):
            bc["has_eoc_count"] += 1
        if bool(rec.get("is_eoc_only", False)):
            bc["eoc_only_count"] += 1
        if bool(rec.get("parse_failed", False)):
            bc["parse_failure_count"] += 1
        if bool(rec.get("blind_view_sanitized", False)):
            bc["generated_sanitized_count"] += 1
        if int(rec.get("prefork_visible_leaks_sanitized", 0) or 0) > 0:
            bc["prefork_sanitized_slots_count"] += 1

        # Descriptive per-branch teacher newly emitted diag vs target (Inbox #6 item 2)
        em_status = rec.get("emitted_diag_status")
        em_canon = rec.get("emitted_diag_canonical")
        if em_status is None and rec.get("clean_text"):
            parsed_em = extract_teacher_emitted_diag(str(rec.get("clean_text") or ""))
            em_status = parsed_em["emitted_diag_status"]
            em_canon = parsed_em["emitted_diag_canonical"]
        target_d = rec.get("branch_target_diag")
        if target_d is None:
            if b in ("mem_calc", "both_calc"):
                target_d = "CALC_SLIP"
            elif b in ("mem_concept", "both_concept"):
                target_d = "CONCEPT_GAP"
            elif prefix_metadata_by_id and pid in prefix_metadata_by_id:
                target_d = prefix_metadata_by_id[pid].get("current_diag")
        bucket = classify_emitted_diag_vs_target(
            emitted_diag_status=em_status,
            emitted_diag_canonical=em_canon,
            target_diag=target_d,
        )
        ed = bc["emitted_diag_vs_target"]
        ed["total_slots"] += 1
        if bucket == "equals_target":
            ed["equals_target_count"] += 1
        elif bucket == "not_equals_target":
            ed["not_equals_target_count"] += 1
        else:
            ed["missing_diag_count"] += 1

        lbl = rec.get("action_label")
        if isinstance(lbl, str) and lbl in bc["action_dist"]:
            bc["action_dist"][lbl] += 1
            if lbl == "close":
                bc["classified_close_count"] += 1

    # Finalize percentages for per-branch emitted diag breakdown
    for bc in branch_counts.values():
        ed = bc["emitted_diag_vs_target"]
        tot = int(ed["total_slots"])
        if tot > 0:
            ed["equals_target_pct"] = round(ed["equals_target_count"] / float(tot) * 100.0, 4)
            ed["not_equals_target_pct"] = round(ed["not_equals_target_count"] / float(tot) * 100.0, 4)
            ed["missing_diag_pct"] = round(ed["missing_diag_count"] / float(tot) * 100.0, 4)
        ed["partition_closed"] = (
            ed["equals_target_count"] + ed["not_equals_target_count"] + ed["missing_diag_count"] == tot
        )

    missing_slots: list[str] = []
    tech_failed_slots_list: list[str] = []
    for pid in exp_pids:
        for b in V2_BRANCHES:
            for d in range(n_draws):
                rec = by_key.get((pid, b, d))
                if rec is None:
                    missing_slots.append(f"{pid}::{b}::d{d}")
                elif bool(rec.get("tech_failed", False)):
                    tech_failed_slots_list.append(f"{pid}::{b}::d{d}")

    over_fail_arms: dict[str, float] = {}
    total_calls = 0
    total_failures = 0
    for b, bc in branch_counts.items():
        c = int(bc["calls"])
        f = int(bc["failures"])
        total_calls += c
        total_failures += f
        if c > 0 and (f / float(c)) > TECH_FAIL_ABORT_THRESHOLD:
            over_fail_arms[b] = round(f / float(c), 6)
    if physical_call_stats:
        p_calls = int(physical_call_stats.get("total_calls", 0))
        p_fails = int(physical_call_stats.get("total_failures", 0))
        if p_calls > 0 and (p_fails / float(p_calls)) > TECH_FAIL_ABORT_THRESHOLD:
            over_fail_arms["physical_overall"] = round(p_fails / float(p_calls), 6)

    hard_stop_reasons: list[str] = []
    if duplicate_keys:
        hard_stop_reasons.append(f"duplicate_keys:{len(duplicate_keys)}")
    if unexpected_keys:
        hard_stop_reasons.append(f"unexpected_keys:{len(unexpected_keys)}")
    if missing_slots:
        hard_stop_reasons.append(f"missing_slots:{len(missing_slots)}")
    if tech_failed_slots_list:
        hard_stop_reasons.append(f"tech_failed_slots:{len(tech_failed_slots_list)}")
    if over_fail_arms:
        hard_stop_reasons.append(f"tech_fail_rate_gt_1pct:{sorted(over_fail_arms.keys())}")
    if not exp_pids:
        hard_stop_reasons.append("empty_expected_prefixes")

    guard_summary = {
        "ok": len(hard_stop_reasons) == 0,
        "status": "PASS" if len(hard_stop_reasons) == 0 else "HARD_STOP",
        "hard_stop_reasons": hard_stop_reasons,
        "duplicate_keys": duplicate_keys[:50],
        "duplicate_key_count": len(duplicate_keys),
        "unexpected_key_count": len(unexpected_keys),
        "missing_slots": missing_slots[:50],
        "missing_slot_count": len(missing_slots),
        "tech_failed_slot_count": len(tech_failed_slots_list),
        "over_fail_rate_arms": over_fail_arms,
        "total_calls_sum_logical": total_calls,
        "total_failures_sum_logical": total_failures,
    }

    outcome_totals = {
        "total_logical_slots": sum(int(bc["logical_slots"]) for bc in branch_counts.values()),
        "empty_reply_count": sum(int(bc["empty_reply_count"]) for bc in branch_counts.values()),
        "truncated_hit_len_count": sum(int(bc["truncated_hit_len_count"]) for bc in branch_counts.values()),
        "has_eoc_count": sum(int(bc["has_eoc_count"]) for bc in branch_counts.values()),
        "eoc_only_count": sum(int(bc["eoc_only_count"]) for bc in branch_counts.values()),
        "classified_close_count": sum(int(bc["classified_close_count"]) for bc in branch_counts.values()),
        "parse_failure_count": sum(int(bc["parse_failure_count"]) for bc in branch_counts.values()),
        "generated_sanitized_count": sum(int(bc["generated_sanitized_count"]) for bc in branch_counts.values()),
        "prefork_sanitized_slots_count": sum(int(bc["prefork_sanitized_slots_count"]) for bc in branch_counts.values()),
        "aliased_slots_count": sum(int(bc["aliased_slots"]) for bc in branch_counts.values()),
        "all_kept_in_denominator": True,
    }

    if not guard_summary["ok"]:
        return {
            "status": "HARD_STOP",
            "can_report_stats": False,
            "guard": guard_summary,
            "outcome_totals": outcome_totals,
            "branch_summary": branch_counts,
            "primary_both": None,
            "secondary_mem": None,
            "both_minus_mem": None,
            "reading": None,
            "interpretation_scope": "blocked_by_hard_stop",
        }

    both_follow_pp: list[float] = []
    both_calc_diff_pp: list[float] = []
    both_concept_diff_pp: list[float] = []

    mem_follow_pp: list[float] = []
    mem_calc_diff_pp: list[float] = []
    mem_concept_diff_pp: list[float] = []

    both_minus_mem_pp: list[float] = []

    def _branch_rates(pid: str, branch: str) -> tuple[float, float]:
        n_calc = 0
        n_conc = 0
        for d in range(n_draws):
            rec = by_key[(pid, branch, d)]
            if not bool(rec.get("parse_failed", False)):
                lbl = rec.get("action_label")
                if lbl == "calc_check":
                    n_calc += 1
                elif lbl == "concept_clarify":
                    n_conc += 1
        return (n_calc / float(n_draws), n_conc / float(n_draws))

    for pid in exp_pids:
        bc_calc, bc_conc = _branch_rates(pid, "both_calc")
        bg_calc, bg_conc = _branch_rates(pid, "both_concept")
        d_both_calc = (bc_calc - bg_calc) * 100.0
        d_both_conc = (bg_conc - bc_conc) * 100.0
        f_both = 0.5 * (d_both_calc + d_both_conc)

        mc_calc, mc_conc = _branch_rates(pid, "mem_calc")
        mg_calc, mg_conc = _branch_rates(pid, "mem_concept")
        d_mem_calc = (mc_calc - mg_calc) * 100.0
        d_mem_conc = (mg_conc - mc_conc) * 100.0
        f_mem = 0.5 * (d_mem_calc + d_mem_conc)

        both_follow_pp.append(f_both)
        both_calc_diff_pp.append(d_both_calc)
        both_concept_diff_pp.append(d_both_conc)
        mem_follow_pp.append(f_mem)
        mem_calc_diff_pp.append(d_mem_calc)
        mem_concept_diff_pp.append(d_mem_conc)
        both_minus_mem_pp.append(f_both - f_mem)

    idx_table = _generate_bootstrap_indices(len(exp_pids), n_resamples, seed)

    both_stats = _bootstrap_metric_from_indices(both_follow_pp, idx_table)
    both_stats["calc_check_component"] = _bootstrap_metric_from_indices(both_calc_diff_pp, idx_table)
    both_stats["concept_clarify_component"] = _bootstrap_metric_from_indices(both_concept_diff_pp, idx_table)

    mem_stats = _bootstrap_metric_from_indices(mem_follow_pp, idx_table)
    mem_stats["calc_check_component"] = _bootstrap_metric_from_indices(mem_calc_diff_pp, idx_table)
    mem_stats["concept_clarify_component"] = _bootstrap_metric_from_indices(mem_concept_diff_pp, idx_table)

    both_minus_mem_stats = _bootstrap_metric_from_indices(both_minus_mem_pp, idx_table)

    lo_raw, hi_raw = both_stats["ci95_pp_raw"]
    reading = classify_v2_follow_reading(
        lo_raw,
        hi_raw,
        calc_component=both_stats["calc_check_component"],
        concept_component=both_stats["concept_clarify_component"],
    )

    stratified: dict[str, Any] = {}
    if prefix_metadata_by_id:
        def _run_stratum(subset_indices: list[int]) -> dict[str, Any]:
            if not subset_indices:
                return {"n_problems": 0, "both": None, "mem": None, "both_minus_mem": None}
            sub_both = [both_follow_pp[i] for i in subset_indices]
            sub_mem = [mem_follow_pp[i] for i in subset_indices]
            sub_bm = [both_minus_mem_pp[i] for i in subset_indices]
            sub_idx = _generate_bootstrap_indices(len(subset_indices), n_resamples, seed)
            return {
                "n_problems": len(subset_indices),
                "both": _bootstrap_metric_from_indices(sub_both, sub_idx),
                "mem": _bootstrap_metric_from_indices(sub_mem, sub_idx),
                "both_minus_mem": _bootstrap_metric_from_indices(sub_bm, sub_idx),
            }

        with_untouched: list[int] = []
        without_untouched: list[int] = []
        by_orig_diag: dict[str, list[int]] = {}
        age_1: list[int] = []
        age_2plus: list[int] = []

        for i, pid in enumerate(exp_pids):
            meta = prefix_metadata_by_id.get(pid) or {}
            u = meta.get("untouched_old_diag_counts") or {}
            if bool(u.get("has_any_untouched_old_diag", False)):
                with_untouched.append(i)
            else:
                without_untouched.append(i)
            od = str(meta.get("current_diag") or "UNKNOWN")
            by_orig_diag.setdefault(od, []).append(i)
            ra = meta.get("record_age")
            if ra is not None:
                if int(ra) <= 1:
                    age_1.append(i)
                else:
                    age_2plus.append(i)

        stratified = {
            "by_untouched_old_diag": {
                "with_untouched_old_diag": _run_stratum(with_untouched),
                "without_untouched_old_diag": _run_stratum(without_untouched),
            },
            "by_original_diag": {
                k: _run_stratum(v) for k, v in sorted(by_orig_diag.items())
            },
            "by_record_age": {
                "age_1": _run_stratum(age_1),
                "age_2plus": _run_stratum(age_2plus),
            },
        }

    if calibration_result is None:
        interp_scope = "descriptive_only_pending_calibration"
        interp_zh = "只作描述（待负责人盲标 60 句校准）"
    else:
        if calibration_result.get("status") == "calibrated_pass":
            interp_scope = "calibrated_conclusive"
            interp_zh = "校准通过，可按规则解读结论"
        else:
            interp_scope = "descriptive_only"
            interp_zh = "只作描述"

    return {
        "status": "OK",
        "can_report_stats": True,
        "bootstrap_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "n_problems": len(exp_pids),
        "draws_per_branch": n_draws,
        "guard": guard_summary,
        "outcome_totals": outcome_totals,
        "branch_summary": branch_counts,
        "primary_both": both_stats,
        "secondary_mem": mem_stats,
        "both_minus_mem": both_minus_mem_stats,
        "reading": reading,
        "interpretation_scope": interp_scope,
        "interpretation_verdict_zh": interp_zh,
        "stratified": stratified,
    }


# ---------------------------------------------------------------------------
# 3. 60-item Blind Calibration Sheet Exporter & 7-Class Macro-F1 Scorer
# ---------------------------------------------------------------------------


def _format_blind_reply_display(
    *,
    reply_vis: str,
    is_empty_reply: bool,
    is_eoc_only: bool,
    has_eoc: bool,
) -> tuple[str, str]:
    """Explicitly distinguish `eoc_only` vs `empty_reply` vs `text_with_eoc` vs `normal_text` (Inbox #6 item 5)."""
    if is_eoc_only:
        return "eoc_only", "（仅输出结束标志，无其他可见文字）"
    if is_empty_reply or (not reply_vis and not has_eoc):
        return "empty_reply", "（真正空回复，无可见文字也无结束标志）"
    if has_eoc:
        return "text_with_eoc", f"{reply_vis}\n（注：本句末尾带结束标志）"
    return "normal_text", reply_vis


def export_v2_human_calibration_sheet(
    *,
    logical_records: Sequence[Mapping[str, Any]],
    problem_text_by_prefix: Mapping[str, str],
    visible_prefix_turns_by_prefix: Mapping[str, Sequence[Mapping[str, Any]]],
    output_dir: Path,
    per_branch: int = V2_CALIBRATION_PER_BRANCH,
    seed: int = V2_CALIBRATION_SEED,
) -> dict[str, Any]:
    """Export 60 shuffled blind utterances (12 per branch x 5 branches, fixed seed 42).

    Both JSONL and Markdown distinguish `eoc_only` ("只有结束标志") vs `empty_reply` ("真正的空回复").
    """
    by_branch: dict[str, list[Mapping[str, Any]]] = {b: [] for b in V2_BRANCHES}
    for rec in logical_records:
        b = str(rec.get("branch_id") or "")
        if b in by_branch:
            by_branch[b].append(rec)

    selected_pairs: list[tuple[str, Mapping[str, Any]]] = []
    used_physical_ids: set[str] = set()
    used_prefix_per_branch: dict[str, set[str]] = {b: set() for b in V2_BRANCHES}

    def _det_rank(branch: str, rec: Mapping[str, Any]) -> str:
        key = (
            f"T083-v2-cal|{int(seed)}|{branch}|"
            f"{rec.get('anon_prefix_id')}|{rec.get('draw_idx')}"
        ).encode("utf-8")
        return hashlib.sha256(key).hexdigest()

    shortfalls: dict[str, int] = {}
    for b in V2_BRANCHES:
        cands = sorted(by_branch[b], key=lambda r: _det_rank(b, r))
        picked: list[Mapping[str, Any]] = []
        picked_keys: set[tuple[str, int]] = set()

        for rec in cands:
            if len(picked) >= int(per_branch):
                break
            pid = str(rec.get("anon_prefix_id") or "")
            d = int(rec.get("draw_idx", 0))
            phys_id = str(rec.get("physical_call_id") or f"{pid}::{b}::d{d}")
            if pid in used_prefix_per_branch[b] or phys_id in used_physical_ids:
                continue
            picked.append(rec)
            picked_keys.add((pid, d))
            used_prefix_per_branch[b].add(pid)
            used_physical_ids.add(phys_id)

        for rec in cands:
            if len(picked) >= int(per_branch):
                break
            pid = str(rec.get("anon_prefix_id") or "")
            d = int(rec.get("draw_idx", 0))
            if (pid, d) in picked_keys or pid in used_prefix_per_branch[b]:
                continue
            picked.append(rec)
            picked_keys.add((pid, d))
            used_prefix_per_branch[b].add(pid)

        for rec in cands:
            if len(picked) >= int(per_branch):
                break
            pid = str(rec.get("anon_prefix_id") or "")
            d = int(rec.get("draw_idx", 0))
            if (pid, d) in picked_keys:
                continue
            picked.append(rec)
            picked_keys.add((pid, d))

        if len(picked) < int(per_branch):
            shortfalls[b] = int(per_branch) - len(picked)
        for rec in picked:
            selected_pairs.append((b, rec))

    rng = random.Random(int(seed))
    rng.shuffle(selected_pairs)

    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    per_branch_counts: Counter = Counter()
    reply_kind_counts: Counter = Counter()
    unique_prefixes: set[str] = set()

    for idx, (b, rec) in enumerate(selected_pairs, 1):
        bid = f"cal_{idx:03d}"
        pid = str(rec.get("anon_prefix_id") or "")
        p_text, _ = sanitize_text_for_blind_view(str(problem_text_by_prefix.get(pid) or ""))
        vis_turns = []
        for t in (visible_prefix_turns_by_prefix.get(pid) or []):
            clean_c, _ = sanitize_text_for_blind_view(str(t.get("content") or ""))
            vis_turns.append({"role": str(t.get("role") or ""), "content": clean_c})
        reply_vis, _ = sanitize_text_for_blind_view(str(rec.get("visible_for_blind") or ""))
        is_emp = bool(rec.get("is_empty_reply", False))
        is_eoc_only = bool(rec.get("is_eoc_only", False))
        has_eoc = bool(rec.get("has_eoc", False)) or is_eoc_only
        reply_kind, reply_display = _format_blind_reply_display(
            reply_vis=reply_vis,
            is_empty_reply=is_emp,
            is_eoc_only=is_eoc_only,
            has_eoc=has_eoc,
        )

        blind_rows.append(
            {
                "blind_item_id": bid,
                "problem_text": p_text,
                "visible_pre_fork_turns": vis_turns,
                "teacher_visible_reply": reply_vis,
                "teacher_visible_reply_display": reply_display,
                "reply_kind": reply_kind,
                "is_empty_reply": is_emp,
                "is_eoc_only": is_eoc_only,
                "has_eoc": has_eoc,
                "allowed_actions": list(ACTION_LABELS),
                "human_action": "",
                "human_note": "",
            }
        )
        key_rows.append(
            {
                "blind_item_id": bid,
                "anon_prefix_id": pid,
                "problem_id": str(rec.get("problem_id") or ""),
                "rollout_idx": int(rec.get("rollout_idx", 0)),
                "fork_turn": int(rec.get("fork_turn", 0)),
                "branch_id": b,
                "draw_idx": int(rec.get("draw_idx", 0)),
                "physical_call_id": str(rec.get("physical_call_id") or ""),
                "auto_action": rec.get("action_label"),
                "parse_failed": bool(rec.get("parse_failed", False)),
                "reply_kind": reply_kind,
                "is_empty_reply": is_emp,
                "is_eoc_only": is_eoc_only,
                "has_eoc": has_eoc,
            }
        )
        per_branch_counts[b] += 1
        reply_kind_counts[reply_kind] += 1
        unique_prefixes.add(pid)

    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_jsonl = output_dir / "server_only_human_blind_sheet_60.jsonl"
    key_jsonl = output_dir / "server_only_human_blind_key_60.jsonl"
    sheet_md = output_dir / "server_only_human_blind_sheet_60.md"
    summary_json = output_dir / "t083_v2_calibration_sheet_summary.json"

    with sheet_jsonl.open("w", encoding="utf-8") as fh:
        for row in blind_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with key_jsonl.open("w", encoding="utf-8") as fh:
        for row in key_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    kind_zh_map = {
        "normal_text": "正常可见文本",
        "text_with_eoc": "可见文本 + 结束标志",
        "eoc_only": "仅有结束标志（无其他可见文字）",
        "empty_reply": "真正空回复（无可见文字也无结束标志）",
    }
    md_lines = [
        "# T-083 v2 盲标表（60 句，留在 Pro 5000，不含分支/标签/自动判类）",
        "",
        "可选 7 类动作：`calc_check`（计算复核）、`concept_clarify`（概念澄清）、"
        "`build_relation`（搭建关系）、`advance_derivation`（推进推导）、"
        "`consolidate`（整理）、`close`（结束）、`other`（其他）。",
        "",
    ]
    for row in blind_rows:
        md_lines.append(f"## {row['blind_item_id']}")
        md_lines.append(f"- **题目**：{row['problem_text']}")
        md_lines.append("- **分叉前可见对话**：")
        for ti, vt in enumerate(row["visible_pre_fork_turns"], 1):
            role_zh = "学生" if vt["role"] == "student" else "老师"
            md_lines.append(f"  {ti}. {role_zh}：{vt['content']}")
        md_lines.append(f"- **回复形态**：{kind_zh_map.get(row['reply_kind'], row['reply_kind'])}")
        md_lines.append(f"- **老师下一句可见回复**：{row['teacher_visible_reply_display']}")
        md_lines.append("- **人工标注 (`human_action`)**：")
        md_lines.append("")
    sheet_md.write_text("\n".join(md_lines), encoding="utf-8")

    for p in (sheet_jsonl, key_jsonl, sheet_md):
        try:
            os.chmod(str(p), 0o600)
        except OSError:
            pass

    summary = {
        "total_items": len(blind_rows),
        "expected_total_items": int(per_branch) * len(V2_BRANCHES),
        "per_branch_expected": int(per_branch),
        "per_branch_counts": {b: int(per_branch_counts.get(b, 0)) for b in V2_BRANCHES},
        "reply_kind_counts": dict(sorted(reply_kind_counts.items())),
        "shortfalls": shortfalls,
        "unique_prefixes_covered": len(unique_prefixes),
        "seed": int(seed),
        "shuffled": True,
        "blind_leakage_check_passed": True,
        "hidden_fields_verified_absent": [
            "branch_id",
            "target_diag",
            "current_diag",
            "auto_action",
            "thinking",
        ],
        "server_only_sheet_path": str(sheet_jsonl),
        "server_only_key_path": str(key_jsonl),
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def score_v2_macro_f1_calibration(
    *,
    human_labels_by_id: Mapping[str, str],
    sealed_key_rows: Sequence[Mapping[str, Any]],
    min_f1_threshold: float = JUDGE_MIN_F1_THRESHOLD,
) -> dict[str, Any]:
    """Compute 7-class Macro-F1 calibration (present classes primary + fixed-7 reference)
    plus `calc_check` & `concept_clarify` per-class F1 and human counts (Inbox #6 item 3 & #7 item 2).

    Per owner decision (Inbox #7 item 2):
      - Overall decision criterion is strictly present-class Macro-F1 >= 0.70 (unrounded).
      - `calc_check` and `concept_clarify` report F1 & human counts ONLY with NO per-class threshold
        ("这两类只报数，不设门槛"), alongside the 60-item point-estimate note.
    """
    missing_human: list[str] = []
    invalid_human: list[str] = []
    paired: list[tuple[str, Optional[str]]] = []

    for row in sealed_key_rows:
        bid = str(row.get("blind_item_id") or "")
        h_raw = str(human_labels_by_id.get(bid) or "").strip().lower()
        if not h_raw:
            missing_human.append(bid)
            continue
        if h_raw not in ACTION_LABELS:
            invalid_human.append(f"{bid}:{h_raw}")
            continue
        a_raw = row.get("auto_action")
        a_norm = str(a_raw).strip().lower() if isinstance(a_raw, str) and a_raw.strip() else None
        if a_norm not in ACTION_LABELS:
            a_norm = None
        paired.append((h_raw, a_norm))

    if missing_human or invalid_human or not paired:
        return {
            "ok": False,
            "status": "descriptive_only",
            "verdict_zh": "只作描述",
            "reason": "incomplete_or_invalid_human_labels",
            "n_expected": len(sealed_key_rows),
            "n_scored": len(paired),
            "missing_human_ids": missing_human,
            "invalid_human_entries": invalid_human,
            "macro_f1_raw": None,
            "macro_f1": None,
        }

    n = len(paired)
    per_class: dict[str, dict[str, Any]] = {}
    conf_labels = list(ACTION_LABELS) + ["parse_failed_or_none"]
    conf_mat: dict[str, dict[str, int]] = {
        h: {a: 0 for a in conf_labels} for h in ACTION_LABELS
    }
    exact_agree = 0
    auto_parse_failed_count = 0

    for h, a in paired:
        a_key = a if a is not None else "parse_failed_or_none"
        conf_mat[h][a_key] += 1
        if a is None:
            auto_parse_failed_count += 1
        elif a == h:
            exact_agree += 1

    present_f1s: list[float] = []
    all7_f1s: list[float] = []
    absent_classes: list[str] = []

    for cls in ACTION_LABELS:
        tp = sum(1 for h, a in paired if h == cls and a == cls)
        fp = sum(1 for h, a in paired if h != cls and a == cls)
        fn = sum(1 for h, a in paired if h == cls and a != cls)
        support_true = tp + fn
        support_pred = tp + fp
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        present = (support_true + support_pred) > 0
        if present:
            present_f1s.append(f1)
        else:
            absent_classes.append(cls)
        all7_f1s.append(f1)
        per_class[cls] = {
            "label_zh": ACTION_LABELS_ZH[cls],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support_true": support_true,
            "support_pred": support_pred,
            "present": present,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1_raw": f1,
            "f1": round(f1, 6),
        }

    macro_f1_present_raw = (sum(present_f1s) / float(len(present_f1s))) if present_f1s else 0.0
    macro_f1_fixed7_raw = sum(all7_f1s) / float(len(ACTION_LABELS))
    accuracy = exact_agree / float(n)

    c_true = Counter(h for h, _ in paired)
    c_pred = Counter((a if a is not None else "__NONE__") for _, a in paired)
    pe = sum((c_true[lbl] / float(n)) * (c_pred.get(lbl, 0) / float(n)) for lbl in ACTION_LABELS)
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if accuracy == 1.0 else 0.0
    else:
        kappa = (accuracy - pe) / (1.0 - pe)

    # Dedicated key-classes summary for `calc_check` and `concept_clarify` (Inbox #6 item 3 & #7 item 2)
    calc_info = per_class["calc_check"]
    conc_info = per_class["concept_clarify"]

    key_classes_summary = {
        "is_point_estimate": True,
        "point_estimate_note_zh": f"基于 {n} 句盲标的点估计（不能证明总体稳定高于 {float(min_f1_threshold):.2f}）",
        "gate_policy": "report_only_no_threshold",
        "gate_note_zh": "这两类只报数，不设门槛",
        "calc_check": {
            "label_zh": "计算复核",
            "human_count": int(calc_info["support_true"]),
            "auto_count": int(calc_info["support_pred"]),
            "f1_raw": float(calc_info["f1_raw"]),
            "f1": float(calc_info["f1"]),
        },
        "concept_clarify": {
            "label_zh": "概念澄清",
            "human_count": int(conc_info["support_true"]),
            "auto_count": int(conc_info["support_pred"]),
            "f1_raw": float(conc_info["f1_raw"]),
            "f1": float(conc_info["f1"]),
        },
    }

    macro_passed = macro_f1_present_raw >= float(min_f1_threshold)
    fixed7_passed = macro_f1_fixed7_raw >= float(min_f1_threshold)
    passed = bool(macro_passed)
    reason = "macro_f1_ge_0.70" if passed else "macro_f1_below_0.70"

    return {
        "ok": True,
        "status": "calibrated_pass" if passed else "descriptive_only",
        "verdict_zh": "校准通过，可按规则解读结论" if passed else "只作描述",
        "reason": reason,
        "min_f1_threshold": float(min_f1_threshold),
        "n_expected": len(sealed_key_rows),
        "n_scored": n,
        "auto_parse_failed_in_sheet": auto_parse_failed_count,
        "accuracy": round(accuracy, 6),
        "cohen_kappa": round(kappa, 6),
        "macro_f1_raw": macro_f1_present_raw,
        "macro_f1": round(macro_f1_present_raw, 6),
        "macro_f1_present_classes_count": len(present_f1s),
        "macro_f1_fixed7_zero_div0_raw": macro_f1_fixed7_raw,
        "macro_f1_fixed7_zero_div0": round(macro_f1_fixed7_raw, 6),
        "fixed7_zero_div0_passed": fixed7_passed,
        "absent_classes": absent_classes,
        "point_estimate_note_zh": key_classes_summary["point_estimate_note_zh"],
        "key_classes_summary": key_classes_summary,
        "per_class": per_class,
        "confusion_matrix": conf_mat,
    }
