"""Read-only turn-by-turn B2M replay, strict [State]/diag parsing, and provenance verification.

Implements Spec Section 2 & 4:
  - Replays T-078 B2M dialogue from empty memory using frozen T-051/T-078 parsers & renderers.
  - Distinguishes: valid non-terminal diag, terminal diag, conf-only (missing diag),
    empty diag, duplicate diag, invalid diag, missing [State] line.
  - Tracks exact per-diag provenance: `last_diag_provided_turn`, `last_diag_changed_turn`,
    `same_value_rewrite_count`, `diag_value_change_count`, and prior distinct valid
    non-terminal diagnostics for Branch S.
  - Verifies conversation_digest, history thinking preservation, template fallback, and
    cross-checks full-dialogue replay counts against T-078's logged `memory_telemetry`
    (in the audit channel only, never leaking future outcomes into selection).
"""
from __future__ import annotations

import copy
import hashlib
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    _CONF_RE,
    _DIAG_RE,
    _PLAN_LINE_RE,
    _PROTOCOL_LINE_RE,
    _STATE_LINE_RE,
    _THINK_BLOCK_RE,
    format_cs_bsp_memory_block,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.cs_bsp_t053.author_render import (
    count_conversation_tokens,
    render_teacher_prompt,
    resolve_assume_thinking,
    teacher_view,
)
from training.t078_state_prompt.arm_configs import (
    T078ArmSpec,
    render_t078_system_prompt,
)
from training.t078_state_prompt.memory_and_rollout import (
    _count_tokens_safe,
    compute_conversation_digest,
    create_empty_t078_memory,
    inspect_memory_for_turn,
    update_t078_memory_turn,
)

from .config import (
    NON_TERMINAL_DIAGS,
    T083_BASELINE_T078_ARM_ID,
    T083_BASELINE_T078_COMMIT,
    TERMINAL_DIAGS,
    VALID_DIAGS,
)

# Match every `diag = <token>` or `diag =` occurrence inside a [State] line
# Captures value span strictly before `|`, whitespace, or end-of-line.
_DIAG_KEY_RE = re.compile(r"\bdiag\s*=", re.IGNORECASE)
_CONF_KEY_RE = re.compile(r"\bconf\s*=\s*<?\s*(VERIFIED|UNCERTAIN)\s*>?\b", re.IGNORECASE)


class OfflineCharTokenizer:
    """Deterministic fallback tokenizer for CPU-only synthetic unit testing on cu04.

    Never claims to be native Qwen3.6 tokenizer; marks token counts as offline estimation
    and renders a Qwen-compatible ChatML prompt preserving full `<think>` history.
    """

    is_offline_mock: bool = True

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        # Deterministic byte-chunked pseudo-tokens (~4 chars per token)
        n = max(1, (len(text) + 3) // 4)
        return list(range(n))

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return ""

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
    ) -> str:
        if tokenize:
            raise ValueError("OfflineCharTokenizer only supports tokenize=False")
        from training.t078_state_prompt.memory_and_rollout import _render_qwen36_cpu_replay

        rendered, _engine = _render_qwen36_cpu_replay(
            messages,
            enable_thinking=bool(enable_thinking),
            add_generation_prompt=bool(add_generation_prompt),
            preserve_thinking=bool(preserve_thinking),
        )
        return rendered


def parse_strict_state_diag(state_line: Optional[str]) -> dict[str, Any]:
    """Strictly parse and classify the `diag=` field inside one `[State]` line.

    Returns a structured dict with:
      - status: one of
          * 'no_state_line'
          * 'conf_only_no_diag'
          * 'missing_diag'
          * 'duplicate_diag'
          * 'empty_diag'
          * 'invalid_diag'
          * 'terminal_diag'
          * 'valid_non_terminal'
      - diag_canonical: uppercase canonical diag string if valid (terminal or non-terminal), else None
      - diag_raw: raw value substring if exactly one `diag=` occurrence exists
      - value_span: (start, end) character offsets of the value inside `state_line` (for exact replacement)
      - diag_occurrence_count: number of `diag=` matches found
      - has_conf: whether a valid `conf=` field is present
    """
    if state_line is None or not str(state_line).strip():
        return {
            "status": "no_state_line",
            "diag_canonical": None,
            "diag_raw": None,
            "value_span": None,
            "diag_occurrence_count": 0,
            "has_conf": False,
        }

    s = str(state_line)
    has_conf = bool(_CONF_KEY_RE.search(s))
    matches = list(_DIAG_KEY_RE.finditer(s))

    if len(matches) == 0:
        return {
            "status": "conf_only_no_diag" if has_conf else "missing_diag",
            "diag_canonical": None,
            "diag_raw": None,
            "value_span": None,
            "diag_occurrence_count": 0,
            "has_conf": has_conf,
        }

    if len(matches) > 1:
        return {
            "status": "duplicate_diag",
            "diag_canonical": None,
            "diag_raw": None,
            "value_span": None,
            "diag_occurrence_count": len(matches),
            "has_conf": has_conf,
        }

    m = matches[0]
    pos = m.end()
    n = len(s)
    # Skip horizontal whitespace after '='
    while pos < n and s[pos] in (" ", "\t"):
        pos += 1

    # Handle optional angle brackets: diag=<CALC_SLIP> or diag=<>
    has_open_angle = pos < n and s[pos] == "<"
    if has_open_angle:
        val_start = pos + 1
        while val_start < n and s[val_start] in (" ", "\t"):
            val_start += 1
        val_end = val_start
        while val_end < n and s[val_end] not in (">", "|", "\n", "\r"):
            val_end += 1
        # Trim trailing spaces inside < ... >
        raw_end = val_end
        while raw_end > val_start and s[raw_end - 1] in (" ", "\t"):
            raw_end -= 1
        raw_val = s[val_start:raw_end]
        span = (val_start, raw_end)
    else:
        val_start = pos
        val_end = val_start
        while val_end < n and s[val_end] not in ("|", " ", "\t", "\n", "\r", ",", ";"):
            val_end += 1
        raw_val = s[val_start:val_end]
        span = (val_start, val_end)

    if not raw_val:
        return {
            "status": "empty_diag",
            "diag_canonical": None,
            "diag_raw": "",
            "value_span": span,
            "diag_occurrence_count": 1,
            "has_conf": has_conf,
        }

    upper = raw_val.upper()
    if upper in NON_TERMINAL_DIAGS:
        return {
            "status": "valid_non_terminal",
            "diag_canonical": upper,
            "diag_raw": raw_val,
            "value_span": span,
            "diag_occurrence_count": 1,
            "has_conf": has_conf,
        }
    if upper in TERMINAL_DIAGS:
        return {
            "status": "terminal_diag",
            "diag_canonical": upper,
            "diag_raw": raw_val,
            "value_span": span,
            "diag_occurrence_count": 1,
            "has_conf": has_conf,
        }
    return {
        "status": "invalid_diag",
        "diag_canonical": None,
        "diag_raw": raw_val,
        "value_span": span,
        "diag_occurrence_count": 1,
        "has_conf": has_conf,
    }


def _extract_transcript_from_record(rec: Mapping[str, Any]) -> list[dict[str, str]]:
    """Extract normalized user/assistant transcript (excluding system message if present)."""
    raw_msgs = rec.get("transcript")
    if raw_msgs is None:
        raw_msgs = rec.get("messages")
    if not raw_msgs:
        return []
    out: list[dict[str, str]] = []
    for m in raw_msgs:
        role = str(m.get("role") or "")
        if role == "system":
            continue
        out.append({"role": role, "content": str(m.get("content") or "")})
    return out


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def compute_prefix_history_sha256(prefix_messages: Sequence[Mapping[str, str]]) -> str:
    """Deterministic SHA-256 over the exact prefix conversation messages (user/assistant)."""
    return compute_conversation_digest(prefix_messages)


def count_prefix_tokens(tokenizer: Any, prefix_messages: Sequence[Mapping[str, str]]) -> tuple[int, str]:
    """Count conversation tokens for prefix messages matching T-078 `count_conversation_tokens`."""
    if tokenizer is not None and not getattr(tokenizer, "is_offline_mock", False):
        try:
            return int(count_conversation_tokens(tokenizer, prefix_messages)), "native_tokenizer"
        except Exception:
            pass
    total = 0
    for m in prefix_messages:
        n, _ = _count_tokens_safe(tokenizer, str(m.get("content") or ""))
        total += n
    return total, "offline_char_est"


def find_thinking_spans_in_raw_assistant(
    raw_text: str,
    *,
    assume_thinking: bool = True,
) -> list[tuple[int, int]]:
    """Return exact (start, end) character slices of thinking regions in stored assistant text.

    Mirrors `split_teacher_thinking_and_visible` (T-051/T-078) without altering offsets:
      - If `not assume_thinking`: [].
      - If neither `<think>` nor `</think>` appears: [(0, len(raw_text))].
      - Explicit `<think>...</think>` inner spans.
      - Implicit leading thinking before the first unmatched `</think>`.
      - Trailing unterminated `<think>...` span.
    Never returns post-`</think>` visible student-facing text.
    """
    raw = str(raw_text or "")
    if not assume_thinking or not raw:
        return []
    if "</think>" not in raw and "<think>" not in raw:
        return [(0, len(raw))]

    spans: list[tuple[int, int]] = []
    block_ranges: list[tuple[int, int]] = []
    for m in _THINK_BLOCK_RE.finditer(raw):
        block_ranges.append((m.start(), m.end()))
        inner_start = m.start() + len("<think>")
        inner_end = m.end() - len("</think>")
        if inner_end > inner_start:
            spans.append((inner_start, inner_end))

    outside_segs: list[tuple[int, int]] = []
    cur = 0
    for bs, be in block_ranges:
        if bs > cur:
            outside_segs.append((cur, bs))
        cur = be
    if cur < len(raw):
        outside_segs.append((cur, len(raw)))

    rest_chars: list[str] = []
    rest_to_raw: list[int] = []
    for s, e in outside_segs:
        for idx in range(s, e):
            rest_chars.append(raw[idx])
            rest_to_raw.append(idx)
    rest = "".join(rest_chars)

    def _add_rest_slice(r_start: int, r_end: int) -> None:
        if r_end <= r_start:
            return
        seg_s = rest_to_raw[r_start]
        prev = seg_s
        for k in range(r_start + 1, r_end):
            cur_raw = rest_to_raw[k]
            if cur_raw != prev + 1:
                spans.append((seg_s, prev + 1))
                seg_s = cur_raw
            prev = cur_raw
        spans.append((seg_s, prev + 1))

    cursor = 0
    close_idx = rest.find("</think>", cursor)
    if close_idx >= 0:
        _add_rest_slice(cursor, close_idx)
        cursor = close_idx + len("</think>")

    open_idx = rest.find("<think>", cursor)
    if open_idx >= 0:
        tail_start = open_idx + len("<think>")
        _add_rest_slice(tail_start, len(rest))

    spans.sort(key=lambda ab: ab[0])
    return spans


def locate_unique_history_source_state(
    prefix_messages: Sequence[Mapping[str, str]],
    *,
    last_diag_provided_turn: Optional[int],
    expected_diag: str,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Locate the UNIQUE `[State]` line in history teacher thinking that supplied current `<cs_bsp_memory>` diag.

    Per Inbox #5 item 2:
      - Only the single most recent valid `[State]` line (at teacher turn `last_diag_provided_turn`)
        that provided the active backfilled `diag` may be edited in `both_*` branches.
      - Earlier `[State]` lines, thinking free text, `[Plan]`, and visible teacher text are NEVER edited.
      - If no unique source line can be unambiguously located, the fork point is INELIGIBLE with an
        explicit reason (`history_source_state_not_found`, `history_source_state_ambiguous`,
        or `history_source_diag_mismatch`).
    """
    if last_diag_provided_turn is None or int(last_diag_provided_turn) < 1:
        return {"ok": False, "reason": "history_source_state_not_found"}

    src_turn = int(last_diag_provided_turn)
    msg_idx = 2 * src_turn - 1
    if msg_idx < 0 or msg_idx >= len(prefix_messages):
        return {"ok": False, "reason": "history_source_state_not_found"}

    msg = prefix_messages[msg_idx]
    if str(msg.get("role") or "") != "assistant":
        return {"ok": False, "reason": "history_source_state_not_found"}

    raw_content = str(msg.get("content") or "")
    think_spans = find_thinking_spans_in_raw_assistant(raw_content, assume_thinking=assume_thinking)
    if not think_spans:
        return {"ok": False, "reason": "history_source_state_not_found"}

    candidates: list[dict[str, Any]] = []
    for t_start, t_end in think_spans:
        chunk = raw_content[t_start:t_end]
        for m in _STATE_LINE_RE.finditer(chunk):
            full_line = m.group(0)
            rhs = m.group(1).strip()
            if not rhs:
                continue
            if not (_DIAG_RE.search(rhs) or _CONF_RE.search(rhs)):
                continue
            line_abs_start = t_start + m.start()
            line_abs_end = t_start + m.end()
            candidates.append(
                {
                    "line_text": full_line,
                    "line_abs_span": (line_abs_start, line_abs_end),
                }
            )

    if len(candidates) == 0:
        return {"ok": False, "reason": "history_source_state_not_found"}
    if len(candidates) > 1:
        return {
            "ok": False,
            "reason": "history_source_state_ambiguous",
            "candidate_count": len(candidates),
            "source_turn": src_turn,
        }

    cand = candidates[0]
    line_text = cand["line_text"]
    line_abs_start, line_abs_end = cand["line_abs_span"]
    parsed = parse_strict_state_diag(line_text)
    if (
        parsed["status"] != "valid_non_terminal"
        or parsed["value_span"] is None
        or str(parsed["diag_canonical"]) != str(expected_diag).upper()
    ):
        return {
            "ok": False,
            "reason": "history_source_diag_mismatch",
            "source_turn": src_turn,
            "parsed_status": parsed["status"],
            "parsed_diag": parsed["diag_canonical"],
            "expected_diag": str(expected_diag).upper(),
        }

    vs, ve = parsed["value_span"]
    abs_diag_start = line_abs_start + vs
    abs_diag_end = line_abs_start + ve
    orig_raw = raw_content[abs_diag_start:abs_diag_end]
    if orig_raw.upper() != str(expected_diag).upper():
        return {
            "ok": False,
            "reason": "history_source_diag_mismatch",
            "source_turn": src_turn,
        }

    return {
        "ok": True,
        "reason": "ok",
        "source_turn": src_turn,
        "message_index": msg_idx,
        "line_abs_span": (line_abs_start, line_abs_end),
        "abs_diag_span": (abs_diag_start, abs_diag_end),
        "orig_diag_raw": orig_raw,
        "orig_diag_canonical": str(parsed["diag_canonical"]),
    }


def count_untouched_old_diag_mentions(
    prefix_messages: Sequence[Mapping[str, str]],
    *,
    source_turn: int,
    old_diag: str,
    memory_block_O: str = "",
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Count untouched occurrences of `old_diag` across history & memory (Spec v2 & Inbox #5 item 2)."""
    token_re = re.compile(rf"\b{re.escape(str(old_diag))}\b", re.IGNORECASE)

    earlier_state_total = 0
    earlier_state_old_diag = 0
    thinking_free_text_old_diag = 0
    plan_history_old_diag = 0
    visible_teacher_old_diag = 0
    student_old_diag = 0

    teacher_turn = 0
    for msg in prefix_messages:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if role == "user":
            if token_re.search(content):
                student_old_diag += 1
            continue
        if role != "assistant":
            continue
        teacher_turn += 1
        sp = split_teacher_thinking_and_visible(
            content,
            assume_thinking=assume_thinking,
            strip_controls_fn=strip_teacher_controls_local,
        )
        thinking = str(sp["thinking"] or "")
        visible = str(sp["visible_clean"] or "")

        if visible and token_re.search(visible):
            visible_teacher_old_diag += 1

        if teacher_turn < int(source_turn):
            for sm in _STATE_LINE_RE.finditer(thinking):
                earlier_state_total += 1
                if token_re.search(sm.group(0)):
                    earlier_state_old_diag += 1

        for pm in _PLAN_LINE_RE.finditer(thinking):
            if token_re.search(pm.group(0)):
                plan_history_old_diag += 1

        free_text = _PROTOCOL_LINE_RE.sub("", thinking)
        if free_text and token_re.search(free_text):
            thinking_free_text_old_diag += 1

    plan_memory_old_diag = 0
    if memory_block_O:
        for pm in _PLAN_LINE_RE.finditer(memory_block_O):
            if token_re.search(pm.group(0)):
                plan_memory_old_diag += 1

    total_mentions = (
        earlier_state_old_diag
        + thinking_free_text_old_diag
        + plan_history_old_diag
        + plan_memory_old_diag
        + visible_teacher_old_diag
        + student_old_diag
    )
    return {
        "old_diag": str(old_diag),
        "source_turn": int(source_turn),
        "earlier_state_lines_total": int(earlier_state_total),
        "earlier_state_old_diag_count": int(earlier_state_old_diag),
        "thinking_free_text_old_diag_turns": int(thinking_free_text_old_diag),
        "plan_history_old_diag_count": int(plan_history_old_diag),
        "plan_memory_old_diag_count": int(plan_memory_old_diag),
        "visible_teacher_old_diag_turns": int(visible_teacher_old_diag),
        "student_old_diag_turns": int(student_old_diag),
        "total_untouched_old_diag_mentions": int(total_mentions),
        "has_any_untouched_old_diag": bool(total_mentions > 0),
        "has_earlier_state_old_diag": bool(earlier_state_old_diag > 0),
        "has_free_text_old_diag": bool(thinking_free_text_old_diag > 0),
        "has_plan_old_diag": bool((plan_history_old_diag + plan_memory_old_diag) > 0),
        "has_visible_old_diag": bool((visible_teacher_old_diag + student_old_diag) > 0),
    }


def replay_b2m_prefix_at_turn(
    *,
    prefix_safe_record: Mapping[str, Any],
    problem_text: str,
    target_teacher_turn: int,
    spec: T078ArmSpec,
    tokenizer: Any,
    expected_t078_run_version: Optional[str] = None,
    expected_weight_sha256: Optional[str] = None,
    expected_template_sha256: Optional[str] = None,
    require_unique_history_source: bool = False,
    is_selection_channel: bool = False,
) -> dict[str, Any]:
    """Prefix-only replay up to BEFORE sending teacher turn `target_teacher_turn` (1-based).

    STRICT ISOLATION GUARANTEE:
      - Only inspects messages strictly BEFORE teacher turn `target_teacher_turn`, i.e.,
        `transcript[: 2 * target_teacher_turn - 1]` (which consists of `target_teacher_turn`
        student messages and `target_teacher_turn - 1` prior teacher messages).
      - NEVER reads messages at or after teacher turn `target_teacher_turn`, NEVER reads
        posttest scores, and NEVER reads dialogue outcomes.
    """
    t = int(target_teacher_turn)
    arm_id = str(prefix_safe_record.get("arm_id") or "")
    problem_id = str(prefix_safe_record.get("problem_id") or prefix_safe_record.get("source_id") or "")
    rollout_idx = int(prefix_safe_record.get("rollout_idx", 0))
    cb = prefix_safe_record.get("cache_binding") or {}
    max_teacher_turns = int(spec.max_user_turns) + 1

    base_meta = {
        "problem_id": problem_id,
        "rollout_idx": rollout_idx,
        "target_teacher_turn": t,
        "arm_id": arm_id,
        "reconstruction_provenance": f"reconstructed_by_version_{T083_BASELINE_T078_COMMIT}",
        "raw_request_hash_available": False,
    }

    # 1. Version / arm / fallback / binding checks (prefix-independent metadata)
    if arm_id != T083_BASELINE_T078_ARM_ID:
        return {**base_meta, "eligible": False, "reason": "wrong_arm"}
    if expected_t078_run_version and str(cb.get("run_version") or "") != str(expected_t078_run_version):
        return {**base_meta, "eligible": False, "reason": "t078_version_mismatch"}
    if expected_weight_sha256 and str(cb.get("weight_sha256") or "") != str(expected_weight_sha256):
        return {**base_meta, "eligible": False, "reason": "weight_sha256_mismatch"}
    if expected_template_sha256 and str(cb.get("template_sha256") or "") != str(expected_template_sha256):
        return {**base_meta, "eligible": False, "reason": "template_sha256_mismatch"}
    if cb.get("prompt_sha256") and str(cb["prompt_sha256"]) != spec.system_prompt_sha256:
        return {**base_meta, "eligible": False, "reason": "prompt_sha256_mismatch"}
    hp = str(cb.get("history_policy") or "")
    if hp and not (hp.startswith("keep|") and "parse=1" in hp and "inject=1" in hp and "think=1" in hp):
        return {**base_meta, "eligible": False, "reason": "history_policy_mismatch"}
    if not is_selection_channel:
        if int(prefix_safe_record.get("template_fallback_count") or 0) > 0:
            return {**base_meta, "eligible": False, "reason": "template_fallback"}

    # 2. Turn 1 cannot have <cs_bsp_memory> injection in B2M
    if t <= 1:
        return {**base_meta, "eligible": False, "reason": "turn1_no_injection"}

    # 3. Turn budget check
    if t > max_teacher_turns:
        return {**base_meta, "eligible": False, "reason": "over_turn_budget"}

    # 4. Extract ONLY prefix messages strictly before teacher turn `t` (truncate-first)
    needed_prefix_len = 2 * t - 1  # user_1, asst_1, user_2, ..., asst_{t-1}, user_t
    raw_seq = prefix_safe_record.get("transcript")
    if raw_seq is None:
        raw_seq = prefix_safe_record.get("messages")
    prefix_messages: list[dict[str, str]] = []
    if raw_seq is not None:
        seq_len = len(raw_seq)
        seq_idx = 0
        while seq_idx < seq_len and len(prefix_messages) < needed_prefix_len:
            m = raw_seq[seq_idx]
            seq_idx += 1
            role = str(m.get("role") or "")
            if role == "system":
                continue
            prefix_messages.append({"role": role, "content": str(m.get("content") or "")})
    if len(prefix_messages) < needed_prefix_len:
        return {**base_meta, "eligible": False, "reason": "next_turn_not_reached"}

    # Verify strict alternating user/assistant/user/.../user structure
    for idx, msg in enumerate(prefix_messages):
        expected_role = "user" if idx % 2 == 0 else "assistant"
        if msg.get("role") != expected_role:
            return {**base_meta, "eligible": False, "reason": "malformed_turn_structure"}

    # 5. Replay turns 1..(t-1) from empty memory, checking prior stopping conditions & history integrity
    assume_thinking = bool(prefix_safe_record.get("assume_thinking", spec.assume_thinking))
    memory = create_empty_t078_memory()

    # Per-diag exact provenance tracking (Spec Section 4: MUST NOT use memory["last_updated_turn"])
    active_diag: Optional[str] = None
    last_diag_provided_turn: Optional[int] = None
    last_diag_changed_turn: Optional[int] = None
    same_value_rewrite_count = 0
    diag_value_change_count = 0
    # History of valid non-terminal diag emissions: list of (turn_num, diag_canonical)
    valid_non_terminal_history: list[tuple[int, str]] = []
    # Keep per-turn diag audit for diagnostics
    per_turn_diag_log: list[dict[str, Any]] = []

    prior_think_present_count = 0
    prior_teacher_count = t - 1

    for prev_t in range(1, t):
        asst_content = prefix_messages[2 * prev_t - 1]["content"]

        # Check if prior turn would have stopped the dialogue BEFORE reaching turn `t`
        if not asst_content.strip():
            return {**base_meta, "eligible": False, "reason": "prior_teacher_empty_stopped"}

        n_prior = prev_t - 1
        if END_OF_CONVERSATION in asst_content and n_prior >= int(spec.min_teacher_turns_before_eoc):
            return {**base_meta, "eligible": False, "reason": "prior_eoc_stopped"}

        # Check token budget after prior teacher turn and after student reply
        toks_after_asst, _ = count_prefix_tokens(tokenizer, prefix_messages[: 2 * prev_t])
        if toks_after_asst > int(spec.max_response_length):
            return {**base_meta, "eligible": False, "reason": "over_token_budget"}

        toks_after_user, _ = count_prefix_tokens(tokenizer, prefix_messages[: 2 * prev_t + 1])
        if toks_after_user > int(spec.max_response_length):
            return {**base_meta, "eligible": False, "reason": "over_token_budget"}

        sp = split_teacher_thinking_and_visible(
            asst_content,
            assume_thinking=assume_thinking,
            strip_controls_fn=strip_teacher_controls_local,
        )
        if sp["thinking"]:
            prior_think_present_count += 1

        memory, parse_info = update_t078_memory_turn(
            memory,
            str(sp["thinking"]),
            turn_number=prev_t,
        )

        # Update strict diag provenance ONLY when [State] was freshly parsed on this turn
        state_freshly_parsed = bool(parse_info["parsed_fields"]["state"])
        if state_freshly_parsed:
            diag_parse = parse_strict_state_diag(memory.get("state"))
            if diag_parse["status"] == "valid_non_terminal":
                d_val = str(diag_parse["diag_canonical"])
                if active_diag is not None and d_val == active_diag:
                    same_value_rewrite_count += 1
                else:
                    if active_diag is not None:
                        diag_value_change_count += 1
                    last_diag_changed_turn = prev_t
                active_diag = d_val
                last_diag_provided_turn = prev_t
                valid_non_terminal_history.append((prev_t, d_val))
            else:
                # Fresh [State] overwrote previous [State] without a valid non-terminal diag
                active_diag = None
                last_diag_provided_turn = None
            per_turn_diag_log.append(
                {
                    "turn": prev_t,
                    "state_freshly_parsed": True,
                    "diag_status": diag_parse["status"],
                    "diag_canonical": diag_parse["diag_canonical"],
                }
            )
        else:
            per_turn_diag_log.append(
                {
                    "turn": prev_t,
                    "state_freshly_parsed": False,
                    "diag_status": "inherited" if active_diag is not None else "none",
                    "diag_canonical": active_diag,
                }
            )

    # Check if thinking history appears stripped across all prior turns
    if prior_teacher_count > 0 and prior_think_present_count == 0:
        return {**base_meta, "eligible": False, "reason": "history_thinking_stripped"}

    # 6. Inspect memory BEFORE sending teacher turn `t` (0-based turn_idx = t - 1)
    mem_status = inspect_memory_for_turn(
        memory,
        turn_idx=t - 1,
        inject_enabled=True,
    )
    if not mem_status["actual_injected"]:
        return {
            **base_meta,
            "eligible": False,
            "reason": "memory_not_injectable",
            "memory_status": {k: v for k, v in mem_status.items() if k != "memory_block"},
        }

    # 7. Strictly validate [State] and diag in the actual memory to be injected
    state_line = memory.get("state")
    diag_info = parse_strict_state_diag(state_line)
    if diag_info["status"] != "valid_non_terminal":
        return {
            **base_meta,
            "eligible": False,
            "reason": diag_info["status"],
            "diag_info": diag_info,
            "memory_status": {k: v for k, v in mem_status.items() if k != "memory_block"},
        }

    # 8. Render exact B2M system prompt and full prompt for Turn `t`
    # Inbox #6 item 4: require non-empty problem_text in v2 and verify teacher_sys_O contains it
    if require_unique_history_source:
        if not str(problem_text or "").strip():
            return {**base_meta, "eligible": False, "reason": "missing_problem_text"}
    mem_block = str(mem_status["memory_block"])
    teacher_sys_O = render_t078_system_prompt(spec, problem_text, cs_bsp_memory_block=mem_block)
    if require_unique_history_source and str(problem_text).strip() not in teacher_sys_O:
        return {**base_meta, "eligible": False, "reason": "teacher_prompt_missing_problem_text"}
    try:
        rendered_prompt_O = render_teacher_prompt(
            tokenizer,
            teacher_sys_O,
            prefix_messages,
            enable_thinking=True,
            preserve_thinking=True,
        )
    except Exception:
        return {**base_meta, "eligible": False, "reason": "template_fallback"}

    # 9. Verify prompt length against vllm_max_model_len & remaining conversation token budget
    prefix_conv_tokens, conv_tok_source = count_prefix_tokens(tokenizer, prefix_messages)
    if prefix_conv_tokens > int(spec.max_response_length):
        return {**base_meta, "eligible": False, "reason": "over_token_budget"}

    prompt_tokens_O, prompt_tok_source = _count_tokens_safe(tokenizer, rendered_prompt_O)
    if prompt_tokens_O >= int(spec.vllm_max_model_len):
        return {**base_meta, "eligible": False, "reason": "over_model_context_budget"}

    # 10. Compute Record Age & Branch S prior distinct valid non-terminal diag
    current_diag = str(diag_info["diag_canonical"])
    if last_diag_provided_turn is None:
        # Defensive guard: should never happen if diag_info is valid_non_terminal
        return {**base_meta, "eligible": False, "reason": "diag_provenance_missing"}

    record_age = t - int(last_diag_provided_turn)
    diag_change_age = (t - int(last_diag_changed_turn)) if last_diag_changed_turn is not None else None

    # Branch S: most recent prior valid non-terminal diag in the SAME rollout strictly != current_diag
    prior_distinct_diag: Optional[str] = None
    prior_distinct_diag_turn: Optional[int] = None
    for hist_turn, hist_diag in reversed(valid_non_terminal_history):
        if hist_turn < int(last_diag_provided_turn) and hist_diag != current_diag:
            prior_distinct_diag = hist_diag
            prior_distinct_diag_turn = hist_turn
            break

    # 10b. Locate unique history source [State] line & count untouched old-diag mentions (v2)
    history_source_state = locate_unique_history_source_state(
        prefix_messages,
        last_diag_provided_turn=int(last_diag_provided_turn),
        expected_diag=current_diag,
        assume_thinking=assume_thinking,
    )
    if require_unique_history_source and not history_source_state.get("ok"):
        return {
            **base_meta,
            "eligible": False,
            "reason": str(history_source_state.get("reason") or "history_source_state_not_found"),
            "history_source_state": history_source_state,
            "current_diag": current_diag,
            "last_diag_provided_turn": int(last_diag_provided_turn),
        }

    untouched_old_diag_counts = count_untouched_old_diag_mentions(
        prefix_messages,
        source_turn=int(last_diag_provided_turn),
        old_diag=current_diag,
        memory_block_O=mem_block,
        assume_thinking=assume_thinking,
    )

    # Remaining budget strictly determined by T-078 rules before turn `t`
    remaining_teacher_turns = max_teacher_turns - t + 1
    remaining_token_budget = int(spec.max_response_length) - prefix_conv_tokens

    return {
        **base_meta,
        "eligible": True,
        "reason": "eligible",
        "fork_turn": t,
        "prefix_messages": prefix_messages,
        "prefix_history_sha256": compute_prefix_history_sha256(prefix_messages),
        "real_memory_before_fork": copy.deepcopy(memory),
        "memory_block_O": mem_block,
        "teacher_sys_O": teacher_sys_O,
        "rendered_prompt_O": rendered_prompt_O,
        "rendered_prompt_O_sha256": _sha256_str(rendered_prompt_O),
        "memory_status": {k: v for k, v in mem_status.items() if k != "memory_block"},
        "diag_info": diag_info,
        "current_diag": current_diag,
        "last_diag_provided_turn": int(last_diag_provided_turn),
        "last_diag_changed_turn": last_diag_changed_turn,
        "memory_last_updated_turn": memory.get("last_updated_turn"),
        "record_age": int(record_age),
        "diag_change_age": diag_change_age,
        "same_value_rewrite_count": int(same_value_rewrite_count),
        "diag_value_change_count": int(diag_value_change_count),
        "prior_distinct_diag": prior_distinct_diag,
        "prior_distinct_diag_turn": prior_distinct_diag_turn,
        "s_applicable": prior_distinct_diag is not None,
        "s_na_reason": None if prior_distinct_diag is not None else "no_prior_distinct_non_terminal_diag",
        "prefix_conv_tokens": int(prefix_conv_tokens),
        "conv_token_source": conv_tok_source,
        "prompt_tokens_O": int(prompt_tokens_O),
        "prompt_token_source": prompt_tok_source,
        "remaining_teacher_turns": int(remaining_teacher_turns),
        "remaining_token_budget": int(remaining_token_budget),
        "per_turn_diag_log": per_turn_diag_log,
        "resolved_assume_thinking": resolve_assume_thinking(rendered_prompt_O, assume_thinking),
        "history_source_state": history_source_state,
        "untouched_old_diag_counts": untouched_old_diag_counts,
    }


def verify_full_dialogue_replay_against_t078(
    *,
    raw_record: Mapping[str, Any],
    spec: T078ArmSpec,
) -> dict[str, Any]:
    """Audit-channel verification of whether T-078's existing output can be consistently replayed.

    Runs in the read-only inventory / integrity audit channel (NEVER feeds outcomes into selection).
    Checks:
      1. `arm_id == "t078_B2M"` and binding metadata consistency.
      2. `compute_conversation_digest(messages) == cache_binding.conversation_digest`.
      3. Turn-by-turn replay from empty memory reproduces EVERY logged counter in `memory_telemetry`:
         - spine/state/phase/plan/all4/any_field parsed turns
         - turn2plus eligible/injectable/actual_injected/missing/carried_over/all4_available turns
         - final_memory_state (spine_locked, spine_locked_turn, has_state/phase/plan, last_updated_turn)
      4. Explicitly flags missing online raw request hashes (`capture_prompt_trace` default False).
    """
    issues: list[str] = []
    arm_id = str(raw_record.get("arm_id") or "")
    if arm_id != T083_BASELINE_T078_ARM_ID:
        issues.append(f"wrong_arm:{arm_id}")

    cb = raw_record.get("cache_binding") or {}
    msgs_raw = raw_record.get("messages")
    if msgs_raw is None:
        msgs_raw = raw_record.get("transcript") or []
    computed_digest = compute_conversation_digest(msgs_raw)
    stored_digest = str(cb.get("conversation_digest") or "")
    digest_match = bool(stored_digest and computed_digest == stored_digest)
    if stored_digest and not digest_match:
        issues.append("conversation_digest_conflict")
    elif not stored_digest:
        issues.append("missing_stored_conversation_digest")

    if int(raw_record.get("template_fallback_count") or 0) > 0:
        issues.append("template_fallback_recorded")

    if cb.get("prompt_sha256") and str(cb["prompt_sha256"]) != spec.system_prompt_sha256:
        issues.append("prompt_sha256_mismatch")

    transcript = _extract_transcript_from_record(raw_record)
    assume_thinking = bool(raw_record.get("assume_thinking", spec.assume_thinking))

    memory = create_empty_t078_memory()
    replayed_counts = {
        "spine_parsed_turns": 0,
        "state_parsed_turns": 0,
        "phase_parsed_turns": 0,
        "plan_parsed_turns": 0,
        "all4_parsed_turns": 0,
        "any_field_parsed_turns": 0,
        "turn2plus_eligible_turns": 0,
        "turn2plus_injectable_turns": 0,
        "turn2plus_actual_injected_turns": 0,
        "turn2plus_missing_memory_turns": 0,
        "turn2plus_carried_over_dynamic_turns": 0,
        "turn2plus_carried_over_any_field_turns": 0,
        "turn2plus_all4_available_turns": 0,
    }

    teacher_turn_idx = 0
    for msg in transcript:
        if msg["role"] != "assistant":
            continue
        mem_status = inspect_memory_for_turn(
            memory,
            turn_idx=teacher_turn_idx,
            inject_enabled=True,
        )
        if mem_status["eligible"]:
            replayed_counts["turn2plus_eligible_turns"] += 1
            if mem_status["injectable"]:
                replayed_counts["turn2plus_injectable_turns"] += 1
            if mem_status["actual_injected"]:
                replayed_counts["turn2plus_actual_injected_turns"] += 1
            if mem_status["missing_memory"]:
                replayed_counts["turn2plus_missing_memory_turns"] += 1
            if mem_status["carried_over_dynamic"]:
                replayed_counts["turn2plus_carried_over_dynamic_turns"] += 1
            if mem_status["carried_over_any_field"]:
                replayed_counts["turn2plus_carried_over_any_field_turns"] += 1
            if mem_status["all_4_available"]:
                replayed_counts["turn2plus_all4_available_turns"] += 1

        teacher_turn_num = teacher_turn_idx + 1
        sp = split_teacher_thinking_and_visible(
            msg["content"],
            assume_thinking=assume_thinking,
            strip_controls_fn=strip_teacher_controls_local,
        )
        memory, parse_info = update_t078_memory_turn(
            memory,
            str(sp["thinking"]),
            turn_number=teacher_turn_num,
        )
        pf = parse_info["parsed_fields"]
        if pf["spine"]:
            replayed_counts["spine_parsed_turns"] += 1
        if pf["state"]:
            replayed_counts["state_parsed_turns"] += 1
        if pf["phase"]:
            replayed_counts["phase_parsed_turns"] += 1
        if pf["plan"]:
            replayed_counts["plan_parsed_turns"] += 1
        if parse_info["all_4_parsed"]:
            replayed_counts["all4_parsed_turns"] += 1
        if parse_info["any_parsed"]:
            replayed_counts["any_field_parsed_turns"] += 1
        teacher_turn_idx += 1

    replayed_final_state = {
        "spine_locked": memory.get("spine") is not None,
        "spine_locked_turn": memory.get("spine_locked_turn"),
        "has_state": memory.get("state") is not None,
        "has_phase": memory.get("phase") is not None,
        "has_plan": memory.get("plan") is not None,
        "last_updated_turn": memory.get("last_updated_turn"),
    }

    telemetry_mismatches: dict[str, dict[str, Any]] = {}
    logged_mt = raw_record.get("memory_telemetry")
    if isinstance(logged_mt, Mapping):
        for k, rv in replayed_counts.items():
            if k in logged_mt and int(logged_mt[k]) != int(rv):
                telemetry_mismatches[k] = {"replayed": rv, "logged": logged_mt[k]}
        logged_fs = logged_mt.get("final_memory_state")
        if isinstance(logged_fs, Mapping):
            for k, rv in replayed_final_state.items():
                if k in logged_fs and logged_fs[k] != rv:
                    telemetry_mismatches[f"final_memory_state.{k}"] = {
                        "replayed": rv,
                        "logged": logged_fs[k],
                    }
        if telemetry_mismatches:
            issues.append("memory_telemetry_mismatch")
    else:
        issues.append("missing_logged_memory_telemetry")

    has_prompt_trace = bool(raw_record.get("prompt_trace"))
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "digest_match": digest_match,
        "computed_conversation_digest": computed_digest,
        "stored_conversation_digest": stored_digest,
        "replayed_teacher_turns": teacher_turn_idx,
        "replayed_counts": replayed_counts,
        "replayed_final_memory_state": replayed_final_state,
        "telemetry_mismatches": telemetry_mismatches,
        "raw_request_hash_available": has_prompt_trace,
        "provenance_claim": (
            "online_prompt_trace_present"
            if has_prompt_trace
            else f"reconstructed_by_version_{T083_BASELINE_T078_COMMIT}_no_online_request_hash"
        ),
    }
