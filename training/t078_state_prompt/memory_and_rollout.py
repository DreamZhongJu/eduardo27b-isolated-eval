"""Unified dialogue rollout loop, cross-turn memory tracker, anti-leakage guards, cache, and posttest for T-078.

Key invariants (T-078 v1, Inbox #1-#2, joint spec):
  1. Single unified generation loop (`run_t078_unified_dialogue_loop`) and identical stopping rules
     across ALL 6 arms (A1, A3, t078_B1, t078_B2, t078_B2M, A6).
  2. Full thinking history preserved (`history_think="keep"`, `preserve_thinking=True`) across ALL 6 arms.
     Memory-off (`t078_B2`) NEVER strips prior `<think>`.
  3. Cross-turn state parsing & updates delegate strictly to `training.cs_bsp_t051.prompts_and_protocol`
     (`extract_cs_bsp_status_lines`, `update_cs_bsp_memory`, `format_cs_bsp_memory_block`):
       - `[Spine]` locks on the FIRST valid parse.
       - `[State]`, `[Phase]`, `[Plan]` keep the MOST RECENT valid parse (inherited on missing/truncated turns).
       - Fresh memory per dialogue guarantees clean problem switch, multi-rollout, and async concurrency isolation.
  4. `t078_B2` parses state for telemetry only; `actual_injected_turns == 0` is hard-asserted.
     `t078_B2M` and `A6` inject `<cs_bsp_memory>` on Turn 2+ whenever non-empty parsed state exists,
     and NEVER fabricate state when no valid field has been parsed yet.
  5. Strict student & posttest isolation: zero `<think>`, `<cs_bsp_memory>`, `<cs_bsp_protocol>`,
     `[Spine]`, `[State]`, `[Phase]`, `[Plan]` in any student interaction or posttest message.
  6. Standard G/W & Eduardo-G scoring delegates strictly to `score_dialogue_t051_parity` (no hand-rolled formula).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from typing import Any, Mapping, Optional, Sequence
import urllib.request

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    create_empty_cs_bsp_memory,
    extract_cs_bsp_status_lines,
    format_cs_bsp_memory_block,
    parse_cs_bsp_thinking_tags,
    render_qwen36_chat_template,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
    update_cs_bsp_memory,
)
from training.t070_csbsp_supplement.arm_configs import (
    load_author_student_prompt_template,
    sha256_canonical_json,
)
from training.t070_csbsp_supplement.stats import MAX_TECH_FAIL_RATE
from training.t078_state_prompt.arm_configs import (
    T078_FORBIDDEN_PRIVATE_TOKENS,
    T078_RUN_VERSION,
    T078ArmSpec,
    render_t078_system_prompt,
    strip_injected_memory_block,
)

_BOXED_RE = re.compile(r"\\boxed\{")


# ---------------------------------------------------------------------------
# 1. Live failure-rate monitor & telemetry client proxy
# ---------------------------------------------------------------------------

class AbortDueToFailRateError(BaseException):
    """Raised immediately when an arm's technical failure rate exceeds 1%.

    Subclasses `BaseException` (not `Exception`) so upstream retry loops
    (`batch_n_clients._call_openai_n_with_retries`, `eduardo.utils.call_openai_with_retries`)
    and generic `except Exception:` handlers can NEVER catch, retry, or swallow the abort signal.
    """


class LiveArmMonitor:
    """Thread/async-safe per-arm cumulative call/failure/retry tracker with immediate >1% abort."""

    def __init__(
        self,
        arms: Sequence[str],
        *,
        max_fail_rate: float = MAX_TECH_FAIL_RATE,
        initial_history: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        self.max_fail_rate = float(max_fail_rate)
        self.calls: dict[str, int] = {str(a): 0 for a in arms}
        self.failures: dict[str, int] = {str(a): 0 for a in arms}
        self.retries: dict[str, int] = {str(a): 0 for a in arms}
        self.aborted_arms: dict[str, str] = {}
        if initial_history:
            for a, st in initial_history.items():
                if a in self.calls and isinstance(st, Mapping):
                    self.calls[a] = int(st.get("calls", 0))
                    self.failures[a] = int(st.get("failures", 0))
                    self.retries[a] = int(st.get("retries", 0))
                    if bool(st.get("aborted", False)) or (
                        self.calls[a] > 0
                        and (self.failures[a] / float(self.calls[a])) > self.max_fail_rate
                    ):
                        self.aborted_arms[a] = str(
                            st.get("abort_reason")
                            or (
                                f"HARD STOP: arm={a} restored technical fail rate "
                                f"{self.failures[a]}/{self.calls[a]} > {self.max_fail_rate:.2%}"
                            )
                        )

    def check_not_aborted(self, arm_id: Optional[str] = None) -> None:
        """Immediately raise `AbortDueToFailRateError` if `arm_id` (or any arm) already exceeded 1%."""
        if arm_id is not None and arm_id in self.aborted_arms:
            raise AbortDueToFailRateError(self.aborted_arms[arm_id])
        if self.aborted_arms:
            first_reason = next(iter(self.aborted_arms.values()))
            raise AbortDueToFailRateError(first_reason)

    def record(
        self,
        arm_id: str,
        *,
        calls_delta: int = 0,
        failures_delta: int = 0,
        retries_delta: int = 0,
        check_abort: bool = True,
    ) -> None:
        if arm_id not in self.calls:
            self.calls[arm_id] = 0
            self.failures[arm_id] = 0
            self.retries[arm_id] = 0
        self.calls[arm_id] += int(calls_delta)
        self.failures[arm_id] += int(failures_delta)
        self.retries[arm_id] += int(retries_delta)
        if check_abort and self.calls[arm_id] > 0:
            rate = self.failures[arm_id] / float(self.calls[arm_id])
            if rate > self.max_fail_rate:
                msg = (
                    f"HARD STOP: arm={arm_id} technical fail rate "
                    f"{self.failures[arm_id]}/{self.calls[arm_id]} ({rate:.4%}) > {self.max_fail_rate:.2%}"
                )
                self.aborted_arms[arm_id] = msg
                raise AbortDueToFailRateError(msg)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for a in self.calls:
            c = self.calls[a]
            f = self.failures[a]
            out[a] = {
                "calls": c,
                "failures": f,
                "retries": self.retries[a],
                "fail_rate": (f / float(c)) if c > 0 else 0.0,
                "aborted": a in self.aborted_arms,
                "abort_reason": self.aborted_arms.get(a),
            }
        return out


def _extract_usage_dict(resp: Any) -> tuple[Optional[int], Optional[int], Optional[int], str]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return None, None, None, "missing"
    pt = getattr(usage, "prompt_tokens", None)
    ct = getattr(usage, "completion_tokens", None)
    cached: Optional[int] = None
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", None)
    if cached is None:
        cached = getattr(usage, "cached_tokens", None)
    source = "native" if (pt is not None or ct is not None) else "missing"
    return (
        int(pt) if pt is not None else None,
        int(ct) if ct is not None else None,
        int(cached) if cached is not None else None,
        source,
    )


class _TelemetryEndpointProxy:
    """AsyncOpenAI completions / chat.completions proxy capturing exact tokens, cache hits, latency & failures."""

    def __init__(
        self,
        inner_endpoint: Any,
        *,
        role: str,
        expected_model: str,
        records_sink: list[dict[str, Any]],
        monitor: Optional[LiveArmMonitor] = None,
        arm_id: str = "",
        report_to_monitor: bool = True,
    ) -> None:
        self._inner = inner_endpoint
        self._role = role
        self._expected_model = expected_model
        self._records = records_sink
        self._monitor = monitor
        self._arm_id = arm_id
        self._report_to_monitor = report_to_monitor

    async def create(self, **kwargs: Any) -> Any:
        if self._monitor is not None and self._report_to_monitor:
            self._monitor.check_not_aborted(self._arm_id)
        req_model = str(kwargs.get("model") or "")
        if self._expected_model and req_model != self._expected_model:
            raise AssertionError(
                f"HARD STOP: Wrong served model routed for role={self._role}: "
                f"got {req_model!r}, expected {self._expected_model!r}"
            )
        t0 = time.perf_counter()
        n_req = int(kwargs.get("n", 1) or 1)
        try:
            resp = await self._inner.create(**kwargs)
        except Exception as exc:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            self._records.append(
                {
                    "role": self._role,
                    "model": req_model,
                    "n_req": n_req,
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "latency_ms": round(lat_ms, 3),
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cached_tokens": None,
                    "token_source": "missing",
                }
            )
            if self._monitor is not None and self._report_to_monitor:
                self._monitor.record(
                    self._arm_id,
                    calls_delta=n_req,
                    failures_delta=n_req,
                    check_abort=True,
                )
            raise

        lat_ms = (time.perf_counter() - t0) * 1000.0
        pt, ct, cached, src = _extract_usage_dict(resp)
        choices = list(getattr(resp, "choices", None) or [])
        if len(choices) != n_req:
            self._records.append(
                {
                    "role": self._role,
                    "model": req_model,
                    "n_req": n_req,
                    "n_got": len(choices),
                    "ok": False,
                    "error_type": f"short_choices:{len(choices)}/{n_req}",
                    "latency_ms": round(lat_ms, 3),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "cached_tokens": cached,
                    "token_source": src,
                }
            )
            if self._monitor is not None and self._report_to_monitor:
                self._monitor.record(
                    self._arm_id,
                    calls_delta=n_req,
                    failures_delta=n_req,
                    check_abort=True,
                )
            raise RuntimeError(
                f"Short choices from {self._role} model={req_model!r}: got {len(choices)} != expected {n_req}"
            )

        self._records.append(
            {
                "role": self._role,
                "model": req_model,
                "n_req": n_req,
                "n_got": len(choices),
                "ok": True,
                "error_type": None,
                "latency_ms": round(lat_ms, 3),
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached,
                "token_source": src,
            }
        )
        if self._monitor is not None and self._report_to_monitor:
            self._monitor.record(self._arm_id, calls_delta=n_req, failures_delta=0, check_abort=False)
        return resp


class TelemetryClientProxy:
    """Drop-in AsyncOpenAI client wrapper recording per-request tokens, latency, model routing & failures."""

    def __init__(
        self,
        inner_client: Any,
        *,
        role: str,
        expected_model: str,
        records_sink: Optional[list[dict[str, Any]]] = None,
        monitor: Optional[LiveArmMonitor] = None,
        arm_id: str = "",
        report_to_monitor: bool = True,
    ) -> None:
        self._inner = inner_client
        self.records: list[dict[str, Any]] = records_sink if records_sink is not None else []
        if hasattr(inner_client, "completions"):
            self.completions = _TelemetryEndpointProxy(
                inner_client.completions,
                role=role,
                expected_model=expected_model,
                records_sink=self.records,
                monitor=monitor,
                arm_id=arm_id,
                report_to_monitor=report_to_monitor,
            )
        if hasattr(inner_client, "chat") and hasattr(inner_client.chat, "completions"):
            chat_comp = _TelemetryEndpointProxy(
                inner_client.chat.completions,
                role=role,
                expected_model=expected_model,
                records_sink=self.records,
                monitor=monitor,
                arm_id=arm_id,
                report_to_monitor=report_to_monitor,
            )
            self.chat = type("_ChatNS", (), {"completions": chat_comp})()


def verify_served_model_identity(
    api_base: str,
    expected_served_model: str,
    *,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Query live OpenAI-compatible `/models` endpoint and hard-assert served model ID matches."""
    url = api_base.rstrip("/") + "/models"
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    ids = [str(m.get("id", "")) for m in (payload.get("data") or []) if isinstance(m, Mapping)]
    if expected_served_model not in ids:
        raise AssertionError(
            f"HARD STOP: Wrong served model at {url}: expected {expected_served_model!r}, got {ids}"
        )
    return {"url": url, "expected": expected_served_model, "served_ids": ids, "ok": True}


# ---------------------------------------------------------------------------
# 2. Cross-turn state memory tracking (delegating strictly to T-051 parser)
# ---------------------------------------------------------------------------

def create_empty_t078_memory() -> dict[str, Any]:
    """Initialize fresh per-dialogue memory state with per-field parse turn provenance."""
    base = create_empty_cs_bsp_memory()
    base["field_last_parsed_turn"] = {
        "spine": None,
        "state": None,
        "phase": None,
        "plan": None,
    }
    return base


def update_t078_memory_turn(
    memory: Mapping[str, Any],
    thinking_text: str,
    *,
    turn_number: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Update memory for one teacher turn using exact T-051 lock-first Spine & latest-valid dynamic rules.

    Returns (updated_memory, turn_parse_info).
    """
    ext = extract_cs_bsp_status_lines(thinking_text)
    tags = parse_cs_bsp_thinking_tags(thinking_text)
    prev_spine = memory.get("spine")
    prev_locked_turn = memory.get("spine_locked_turn")
    prev_turns = dict(memory.get("field_last_parsed_turn") or {})

    # Delegate core lock-first Spine & fallback-inherit semantics strictly to T-051
    updated = update_cs_bsp_memory(memory, thinking_text, turn_number=int(turn_number))

    # Track exact provenance of when each field was last freshly parsed
    new_turns = {
        "spine": prev_turns.get("spine"),
        "state": prev_turns.get("state"),
        "phase": prev_turns.get("phase"),
        "plan": prev_turns.get("plan"),
    }
    spine_newly_locked = prev_spine is None and updated.get("spine") is not None
    if spine_newly_locked:
        new_turns["spine"] = int(turn_number)
    elif prev_locked_turn is not None:
        new_turns["spine"] = int(prev_locked_turn)

    for f in ("state", "phase", "plan"):
        if ext[f] is not None:
            new_turns[f] = int(turn_number)

    updated["field_last_parsed_turn"] = new_turns

    parsed_fields = {f: (ext[f] is not None) for f in ("spine", "state", "phase", "plan")}
    all_4_parsed = all(parsed_fields.values())
    any_parsed = any(parsed_fields.values())

    info = {
        "turn_number": int(turn_number),
        "parsed_fields": parsed_fields,
        "any_parsed": any_parsed,
        "all_4_parsed": all_4_parsed,
        "spine_newly_locked": spine_newly_locked,
        "spine_locked_turn": updated.get("spine_locked_turn"),
        "diag": tags["diag"],
        "conf": tags["conf"],
        "phase": tags["phase"],
    }
    return updated, info


def inspect_memory_for_turn(
    memory: Mapping[str, Any],
    *,
    turn_idx: int,
    inject_enabled: bool,
) -> dict[str, Any]:
    """Inspect memory availability, inheritance, and injection status BEFORE generating teacher turn `turn_idx` (0-based)."""
    if turn_idx <= 0:
        return {
            "turn_idx": int(turn_idx),
            "eligible": False,
            "has_available_memory": False,
            "injectable": False,
            "actual_injected": False,
            "missing_memory": False,
            "carried_over_dynamic": False,
            "carried_over_any_field": False,
            "inherited_dynamic_fields": [],
            "available_fields": [],
            "missing_fields": ["spine", "state", "phase", "plan"],
            "all_4_available": False,
            "memory_block": "",
        }

    prev_turn = int(turn_idx)  # 1-based index of immediately preceding teacher turn
    mem_block = format_cs_bsp_memory_block(memory)
    has_avail = bool(mem_block)

    avail_fields = [
        k for k in ("spine", "state", "phase", "plan")
        if memory.get(k) is not None and str(memory.get(k)).strip()
    ]
    miss_fields = [k for k in ("spine", "state", "phase", "plan") if k not in avail_fields]
    fturns = memory.get("field_last_parsed_turn") or {}

    inherited_dyn = [
        k for k in ("state", "phase", "plan")
        if k in avail_fields and (fturns.get(k) is None or int(fturns[k]) < prev_turn)
    ]
    spine_carried = (
        "spine" in avail_fields
        and memory.get("spine_locked_turn") is not None
        and int(memory["spine_locked_turn"]) < prev_turn
    )
    carried_dyn = bool(inherited_dyn)
    carried_any = bool(carried_dyn or spine_carried)

    return {
        "turn_idx": int(turn_idx),
        "eligible": True,
        "has_available_memory": has_avail,
        "injectable": has_avail,
        "actual_injected": bool(inject_enabled and has_avail),
        "missing_memory": not has_avail,
        "carried_over_dynamic": carried_dyn,
        "carried_over_any_field": carried_any,
        "inherited_dynamic_fields": inherited_dyn,
        "available_fields": avail_fields,
        "missing_fields": miss_fields,
        "all_4_available": len(avail_fields) == 4,
        "memory_block": mem_block if (inject_enabled and has_avail) else "",
    }


# ---------------------------------------------------------------------------
# 3. Strict anti-leakage checks (student interaction & posttest)
# ---------------------------------------------------------------------------

def assert_no_t078_private_leak(text: str, *, context: str = "student_or_posttest") -> None:
    """Hard assertion: zero private thinking, protocol, status tags, or external memory tokens."""
    s = text or ""
    for tok in T078_FORBIDDEN_PRIVATE_TOKENS:
        if tok in s:
            raise AssertionError(
                f"HARD LEAK: Forbidden private token {tok!r} detected in {context}"
            )


def check_student_interaction_isolation(
    student_messages: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify student interaction request contains ZERO private thinking, protocol, or memory tokens."""
    leaks: list[dict[str, Any]] = []
    for idx, msg in enumerate(student_messages):
        content = str(msg.get("content") or "")
        role = str(msg.get("role") or "")
        for tok in T078_FORBIDDEN_PRIVATE_TOKENS:
            if tok in content:
                leaks.append({"msg_idx": idx, "role": role, "token": tok})
    return {
        "ok": len(leaks) == 0,
        "leak_count": len(leaks),
        "leaks": leaks[:10],
    }


def check_posttest_messages_isolation(
    posttest_messages: Sequence[Mapping[str, Any]],
    *,
    forbidden_teacher_snippets: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify posttest messages contain ZERO private tags, protocol, memory, or teacher-turn leakage."""
    leaks: list[dict[str, Any]] = []
    for idx, msg in enumerate(posttest_messages):
        content = str(msg.get("content") or "")
        role = str(msg.get("role") or "")
        for tok in T078_FORBIDDEN_PRIVATE_TOKENS:
            if tok in content:
                leaks.append({"msg_idx": idx, "role": role, "token": tok})
        for snip in forbidden_teacher_snippets:
            if snip and len(snip) >= 8 and snip in content:
                leaks.append({"msg_idx": idx, "role": role, "token": "teacher_snippet_leak"})
    return {
        "ok": len(leaks) == 0,
        "leak_count": len(leaks),
        "leaks": leaks[:10],
    }


def _count_tokens_safe(tokenizer: Any, text: str) -> tuple[int, str]:
    if not text:
        return 0, "native_tokenizer"
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            return len(ids), "native_tokenizer"
        except Exception:
            pass
    return max(1, (len(text) + 3) // 4), "offline_char_est"


# ---------------------------------------------------------------------------
# 4. Unified 6-arm generation loop (identical rendering & stopping rules)
# ---------------------------------------------------------------------------

async def run_t078_unified_dialogue_loop(
    *,
    spec: T078ArmSpec,
    problem: str,
    tokenizer: Any,
    student_sys: str,
    student_opening: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    monitor: Optional[LiveArmMonitor] = None,
    capture_prompt_trace: bool = False,
) -> dict[str, Any]:
    """Unified raw_completions rollout loop for ALL 6 T-078 arms.

    Hard invariants:
      - `spec.history_think == "keep"` and `preserve_thinking=True` ALWAYS.
      - Identical rendering, token budget (4192 / 16384), turn bounds (3-10), and stopping rules.
      - Fresh per-dialogue memory (`create_empty_t078_memory()`), guaranteeing concurrency & problem isolation.
      - `t078_B2` parses state for telemetry only (`actual_injected_turns == 0` hard-asserted).
      - `t078_B2M` and `A6` inject `<cs_bsp_memory>` on Turn 2+ only when parsed state is non-empty.
    """
    from eduardo.utils import call_openai_with_retries
    from training.cs_bsp_t053.author_render import (
        count_conversation_tokens,
        render_teacher_prompt,
        resolve_assume_thinking,
    )
    from training.routeA_reward.stage2_dev_sim import (
        STUDENT_INTERACTION_MAX_TOKENS,
        STUDENT_INTERACTION_TEMP,
    )

    if spec.history_think != "keep" or not spec.enable_thinking or not spec.assume_thinking:
        raise AssertionError(
            f"HARD STOP: Arm {spec.arm_id} must preserve full thinking history (got history_think={spec.history_think!r})."
        )

    transcript: list[dict[str, str]] = [{"role": "user", "content": str(student_opening)}]
    memory = create_empty_t078_memory()
    max_teacher_turns = int(spec.max_user_turns) + 1

    teacher_turns = 0
    student_turns = 0
    hit_turn_cap_turns = 0
    eoc_used = False
    truncated_seq = False
    student_failed = False
    tutor_failed = False
    finish_reason = "running"
    resolved_assume: Optional[bool] = None
    conv_tokens = 0
    template_fallback_count = 0
    student_tag_leak_count = 0

    # Memory / state telemetry counters
    turn2plus_eligible_turns = 0
    turn2plus_injectable_turns = 0
    turn2plus_actual_injected_turns = 0
    turn2plus_missing_memory_turns = 0
    turn2plus_carried_over_dynamic_turns = 0
    turn2plus_carried_over_any_field_turns = 0
    turn2plus_all4_available_turns = 0
    injected_extra_tokens_total = 0
    injected_extra_tokens_per_turn: list[int] = []
    injected_extra_token_source = "native_tokenizer"

    spine_parsed_turns = 0
    state_parsed_turns = 0
    phase_parsed_turns = 0
    plan_parsed_turns = 0
    all4_parsed_turns = 0
    any_field_parsed_turns = 0
    blanked_teacher_turns = 0
    unterminated_think_turns = 0
    raw_visible_leak_turns = 0

    turn1_thinking_tokens: Optional[int] = None
    turn2plus_thinking_tokens_list: list[int] = []
    visible_tokens_total = 0
    thinking_tokens_total = 0
    thinking_token_source = "native_tokenizer"
    prompt_trace: list[dict[str, Any]] = []

    async def _call_tutor_raw(p_str: str, max_tokens: int) -> tuple[Optional[str], bool]:
        kwargs: dict[str, Any] = {
            "model": tutor_model,
            "prompt": p_str,
            "temperature": spec.temperature,
            "max_tokens": max_tokens,
            "top_p": spec.top_p,
            "extra_body": {
                "skip_special_tokens": False,
                "include_stop_str_in_output": True,
            },
        }
        try:
            resp = await tutor_client.completions.create(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if getattr(exc, "status_code", None) == 400 and (
                "maximum context length" in msg or "context_length_exceeded" in msg
            ):
                return None, False
            raise
        text = resp.choices[0].text or ""
        fin = getattr(resp.choices[0], "finish_reason", None)
        if fin == "stop" and not text.endswith("<|im_end|>"):
            text += "<|im_end|>"
        return text, (fin == "length")

    async def _call_student(msgs: list[dict[str, str]]) -> str:
        resp = await student_client.chat.completions.create(
            model=student_model,
            messages=msgs,
            temperature=STUDENT_INTERACTION_TEMP,
            max_tokens=STUDENT_INTERACTION_MAX_TOKENS,
        )
        return (resp.choices[0].message.content or "").strip()

    for turn_idx in range(max_teacher_turns):
        mem_status = inspect_memory_for_turn(
            memory,
            turn_idx=turn_idx,
            inject_enabled=spec.inject_cs_bsp_memory,
        )
        mem_block = str(mem_status["memory_block"])
        if not spec.inject_cs_bsp_memory and mem_block:
            raise AssertionError(
                f"HARD STOP: Non-injecting arm {spec.arm_id} produced non-empty memory_block"
            )

        sys_without_mem = render_t078_system_prompt(spec, problem, cs_bsp_memory_block="")
        teacher_sys = render_t078_system_prompt(spec, problem, cs_bsp_memory_block=mem_block)

        if not spec.inject_cs_bsp_memory and (
            teacher_sys != sys_without_mem or "</cs_bsp_memory>" in teacher_sys
        ):
            raise AssertionError(
                f"HARD STOP: Non-injecting arm {spec.arm_id} system prompt contains injected <cs_bsp_memory> block"
            )

        extra_toks = 0
        if mem_status["eligible"]:
            turn2plus_eligible_turns += 1
            if mem_status["injectable"]:
                turn2plus_injectable_turns += 1
            if mem_status["actual_injected"]:
                turn2plus_actual_injected_turns += 1
                n_with, src1 = _count_tokens_safe(tokenizer, teacher_sys)
                n_without, src2 = _count_tokens_safe(tokenizer, sys_without_mem)
                extra_toks = max(0, n_with - n_without)
                injected_extra_tokens_total += extra_toks
                injected_extra_tokens_per_turn.append(extra_toks)
                if src1 != "native_tokenizer" or src2 != "native_tokenizer":
                    injected_extra_token_source = "offline_char_est"
            if mem_status["missing_memory"]:
                turn2plus_missing_memory_turns += 1
            if mem_status["carried_over_dynamic"]:
                turn2plus_carried_over_dynamic_turns += 1
            if mem_status["carried_over_any_field"]:
                turn2plus_carried_over_any_field_turns += 1
            if mem_status["all_4_available"]:
                turn2plus_all4_available_turns += 1

        try:
            prompt_str = render_teacher_prompt(
                tokenizer,
                teacher_sys,
                transcript,
                enable_thinking=True,
                preserve_thinking=True,
            )
        except Exception:
            template_fallback_count += 1
            raise

        if capture_prompt_trace:
            prompt_trace.append(
                {
                    "turn_idx": turn_idx,
                    "teacher_sys": teacher_sys,
                    "teacher_sys_stripped": strip_injected_memory_block(teacher_sys),
                    "rendered_prompt": prompt_str,
                    "memory_status": {k: v for k, v in mem_status.items() if k != "memory_block"},
                    "injected_extra_tokens": extra_toks,
                }
            )

        if resolved_assume is None:
            resolved_assume = resolve_assume_thinking(prompt_str, spec.assume_thinking)

        try:
            raw_text, hit_len = await call_openai_with_retries(
                _call_tutor_raw,
                prompt_str,
                int(spec.max_tokens_per_turn),
                label=f"tutor_rollout_{spec.arm_id}",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=tutor_semaphore,
            )
        except Exception:
            tutor_failed = True
            finish_reason = "tutor_failed"
            break

        if raw_text is None:
            truncated_seq = True
            finish_reason = "context_length"
            break
        if hit_len:
            hit_turn_cap_turns += 1

        raw_ids = tokenizer.encode(raw_text, add_special_tokens=False)
        clean_text = tokenizer.decode(raw_ids, skip_special_tokens=True).strip()
        transcript.append({"role": "assistant", "content": clean_text})
        teacher_turns += 1
        conv_tokens = count_conversation_tokens(tokenizer, transcript)

        # Split thinking/visible and collect token + state telemetry
        sp = split_teacher_thinking_and_visible(
            clean_text, assume_thinking=bool(resolved_assume), strip_controls_fn=strip_teacher_controls_local
        )
        if sp["blanked"]:
            blanked_teacher_turns += 1
        if sp["unterminated_think"]:
            unterminated_think_turns += 1
        if sp["raw_visible_protocol_tag_leak"]:
            raw_visible_leak_turns += 1

        t_toks, t_src = _count_tokens_safe(tokenizer, str(sp["thinking"]))
        v_toks, _ = _count_tokens_safe(tokenizer, str(sp["visible_clean"]))
        if t_src != "native_tokenizer":
            thinking_token_source = "offline_char_est"
        thinking_tokens_total += t_toks
        visible_tokens_total += v_toks
        if teacher_turns == 1:
            turn1_thinking_tokens = t_toks
        else:
            turn2plus_thinking_tokens_list.append(t_toks)

        if spec.parse_cs_bsp_state:
            memory, parse_info = update_t078_memory_turn(
                memory, str(sp["thinking"]), turn_number=teacher_turns
            )
            pf = parse_info["parsed_fields"]
            if pf["spine"]:
                spine_parsed_turns += 1
            if pf["state"]:
                state_parsed_turns += 1
            if pf["phase"]:
                phase_parsed_turns += 1
            if pf["plan"]:
                plan_parsed_turns += 1
            if parse_info["all_4_parsed"]:
                all4_parsed_turns += 1
            if parse_info["any_parsed"]:
                any_field_parsed_turns += 1

        # Stopping rules (identical across all 6 arms)
        if not clean_text.strip():
            tutor_failed = True
            finish_reason = "teacher_empty"
            # Report explicit failure to monitor (T-076 Rework 4 fix: always count teacher_empty!)
            if monitor is not None:
                monitor.record(spec.arm_id, calls_delta=0, failures_delta=1, check_abort=True)
            break

        n_prior = teacher_turns - 1
        if END_OF_CONVERSATION in clean_text and n_prior >= int(spec.min_teacher_turns_before_eoc):
            eoc_used = True
            finish_reason = "end_of_conversation"
            break
        if teacher_turns >= max_teacher_turns:
            finish_reason = "max_teacher_turns"
            break
        if conv_tokens > int(spec.max_response_length):
            truncated_seq = True
            finish_reason = "token_budget"
            break

        # Build student interaction view (strictly strips thinking, controls, and private tags)
        student_msgs: list[dict[str, str]] = [{"role": "system", "content": student_sys}]
        for m in transcript:
            if m["role"] == "assistant":
                m_sp = split_teacher_thinking_and_visible(
                    m["content"],
                    assume_thinking=bool(resolved_assume),
                    strip_controls_fn=strip_teacher_controls_local,
                )
                vis_clean = str(m_sp["visible_clean"])
                student_msgs.append({"role": "user", "content": vis_clean})
            else:
                student_msgs.append({"role": "assistant", "content": m["content"]})

        iso = check_student_interaction_isolation(student_msgs)
        if not iso["ok"]:
            student_tag_leak_count += int(iso["leak_count"])
            raise AssertionError(
                f"HARD LEAK: Student view leaked private tags on arm={spec.arm_id}: {iso['leaks']}"
            )

        try:
            student_reply = await call_openai_with_retries(
                _call_student,
                student_msgs,
                label=f"student_interaction_{spec.arm_id}",
                num_retries=3,
                backoff_base=2.0,
                backoff_cap=30.0,
                jitter=True,
                use_fallback=False,
                semaphore=student_semaphore,
            )
        except Exception:
            student_failed = True
            finish_reason = "student_failed"
            break

        transcript.append({"role": "user", "content": student_reply})
        student_turns += 1
        conv_tokens = count_conversation_tokens(tokenizer, transcript)
        if conv_tokens > int(spec.max_response_length):
            truncated_seq = True
            finish_reason = "token_budget"
            break

    # Final hard invariant check: non-injecting arms MUST have actual_injected_turns == 0
    if not spec.inject_cs_bsp_memory and turn2plus_actual_injected_turns != 0:
        raise AssertionError(
            f"HARD STOP: Arm {spec.arm_id} had actual_injected_turns={turn2plus_actual_injected_turns} != 0"
        )

    return {
        "transcript": transcript,
        "teacher_turns": teacher_turns,
        "student_turns": student_turns,
        "eoc_used": eoc_used,
        "truncated_seq": truncated_seq,
        "hit_turn_cap_turns": hit_turn_cap_turns,
        "tutor_failed": tutor_failed,
        "student_interaction_failed": student_failed,
        "tech_failed": bool(tutor_failed or student_failed),
        "finish_reason": finish_reason,
        "assume_thinking": bool(resolved_assume if resolved_assume is not None else spec.assume_thinking),
        "conversation_tokens_final": conv_tokens,
        "template_fallback_count": template_fallback_count,
        "student_tag_leak_count": student_tag_leak_count,
        "blanked_teacher_turns": blanked_teacher_turns,
        "unterminated_think_turns": unterminated_think_turns,
        "raw_visible_protocol_tag_leak_turns": raw_visible_leak_turns,
        "thinking_tokens_total": thinking_tokens_total,
        "visible_tokens_total": visible_tokens_total,
        "thinking_token_source": thinking_token_source,
        "turn1_thinking_tokens": turn1_thinking_tokens,
        "turn2plus_thinking_tokens_list": turn2plus_thinking_tokens_list,
        "memory_telemetry": {
            "parse_enabled": bool(spec.parse_cs_bsp_state),
            "inject_enabled": bool(spec.inject_cs_bsp_memory),
            "spine_parsed_turns": spine_parsed_turns,
            "state_parsed_turns": state_parsed_turns,
            "phase_parsed_turns": phase_parsed_turns,
            "plan_parsed_turns": plan_parsed_turns,
            "all4_parsed_turns": all4_parsed_turns,
            "any_field_parsed_turns": any_field_parsed_turns,
            "turn2plus_eligible_turns": turn2plus_eligible_turns,
            "turn2plus_injectable_turns": turn2plus_injectable_turns,
            "turn2plus_actual_injected_turns": turn2plus_actual_injected_turns,
            "turn2plus_missing_memory_turns": turn2plus_missing_memory_turns,
            "turn2plus_carried_over_dynamic_turns": turn2plus_carried_over_dynamic_turns,
            "turn2plus_carried_over_any_field_turns": turn2plus_carried_over_any_field_turns,
            "turn2plus_all4_available_turns": turn2plus_all4_available_turns,
            "injected_extra_tokens_total": injected_extra_tokens_total,
            "injected_extra_tokens_per_turn": injected_extra_tokens_per_turn,
            "injected_extra_token_source": injected_extra_token_source,
            "final_memory_state": {
                "spine_locked": memory.get("spine") is not None,
                "spine_locked_turn": memory.get("spine_locked_turn"),
                "has_state": memory.get("state") is not None,
                "has_phase": memory.get("phase") is not None,
                "has_plan": memory.get("plan") is not None,
                "last_updated_turn": memory.get("last_updated_turn"),
            },
        },
        "prompt_trace": prompt_trace if capture_prompt_trace else None,
    }


# ---------------------------------------------------------------------------
# 5. Cache binding, digests, and standard G/W scoring via T-051/T-052
# ---------------------------------------------------------------------------

def get_problem_key(prob: Mapping[str, Any]) -> str:
    """Canonical problem identifier: prefers frozen T-051/T-070 `source_id`, falling back to `problem_id`."""
    sid = prob.get("source_id")
    if sid is not None and str(sid).strip():
        return str(sid).strip()
    pid = prob.get("problem_id")
    if pid is not None and str(pid).strip():
        return str(pid).strip()
    raise KeyError("Problem dict missing both `source_id` and `problem_id`")


def parse_t078_grade_result(g_res: Any) -> dict[str, Any]:
    """Strictly parse native T-051 `GradeResult` (never coerces arbitrary objects with `bool(g_res)`).

    Follows frozen T-051/T-046 hybrid grading semantics:
      - Reads `correct`, `technical_failure`, `is_unknown`, `source`, `status`, `llm_called`.
      - When `technical_failure=True`, sets `correct=None` and `tech_failed=True` (never counted as right or wrong).
      - When `technical_failure=False`, preserves exact boolean `correct` (and `is_unknown=True` keeps `correct=False`
        while recording `is_unknown=True` for telemetry).
      - Raises `TypeError` on malformed/unsupported return objects instead of `bool(g_res)`.
    """
    if hasattr(g_res, "correct") and hasattr(g_res, "technical_failure"):
        tech_failed = bool(getattr(g_res, "technical_failure"))
        raw_correct = getattr(g_res, "correct")
        is_unknown = bool(getattr(g_res, "is_unknown", False))
        source = str(getattr(g_res, "source", "hybrid"))
        status = str(getattr(g_res, "status", "technical_error" if tech_failed else ("correct" if raw_correct else "incorrect")))
        llm_called = bool(getattr(g_res, "llm_called", source != "rule"))
    elif isinstance(g_res, Mapping) and ("correct" in g_res) and (
        "technical_failure" in g_res or "tech_failed" in g_res
    ):
        tech_failed = bool(g_res.get("technical_failure", g_res.get("tech_failed", False)))
        raw_correct = g_res.get("correct")
        is_unknown = bool(g_res.get("is_unknown", False))
        source = str(g_res.get("source", "hybrid"))
        status = str(g_res.get("status", "technical_error" if tech_failed else ("correct" if raw_correct else "incorrect")))
        llm_called = bool(g_res.get("llm_called", source != "rule"))
    else:
        raise TypeError(
            f"HARD STOP: Grader returned unsupported type {type(g_res).__name__!r}; "
            "expected native GradeResult with `.correct` and `.technical_failure` attributes."
        )

    if tech_failed:
        corr_out: Optional[bool] = None
    else:
        if not isinstance(raw_correct, bool):
            raise TypeError(
                f"HARD STOP: Non-failed GradeResult must have boolean `correct`, got {raw_correct!r}"
            )
        corr_out = raw_correct

    return {
        "correct": corr_out,
        "tech_failed": tech_failed,
        "is_unknown": is_unknown,
        "source": source,
        "status": status,
        "llm_called": llm_called,
    }


def compute_conversation_digest(messages: Sequence[Mapping[str, Any]]) -> str:
    canonical = [
        {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
        for m in messages
    ]
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_posttest_digest(posttest_samples: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    canonical: dict[str, list[dict[str, Any]]] = {}
    for hk in sorted(posttest_samples.keys()):
        items = list(posttest_samples[hk] or [])
        norm = [
            {
                "sample_idx": int(x.get("sample_idx", -1)),
                "correct": x.get("correct"),
                "tech_failed": bool(x.get("tech_failed", False)),
                "grade_source": str(x.get("grade_source", "")),
            }
            for x in items
            if isinstance(x, Mapping)
        ]
        norm.sort(key=lambda z: z["sample_idx"])
        canonical[str(hk)] = norm
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_expected_hw_keys_for_problem(prob: Mapping[str, Any]) -> list[str]:
    keys: list[str] = []
    for idx, v in enumerate(prob.get("selfbuilt_variants") or []):
        vid = str(v.get("variant_id", f"sb_{idx}"))
        keys.append(f"sb::{vid}")
    auth = prob.get("author_variant")
    if isinstance(auth, Mapping):
        avid = str(auth.get("variant_id", "author_transfer"))
        keys.append(f"auth::{avid}")
    return keys


def build_t078_cache_binding(
    *,
    spec: T078ArmSpec,
    problem_id: str,
    rollout_idx: int,
    weight_sha256: str,
    template_sha256: str,
    run_version: str = T078_RUN_VERSION,
    conversation_digest: str = "",
    posttest_digest: str = "",
) -> dict[str, Any]:
    """Build strict cache-key metadata isolating all 6 arms (including B2 vs B2M inject flag!)."""
    history_policy = (
        f"{spec.history_think}"
        f"|parse={int(bool(spec.parse_cs_bsp_state))}"
        f"|inject={int(bool(spec.inject_cs_bsp_memory))}"
        f"|think={int(bool(spec.enable_thinking))}"
    )
    binding: dict[str, Any] = {
        "run_version": str(run_version),
        "arm_id": str(spec.arm_id),
        "problem_id": str(problem_id),
        "rollout_idx": int(rollout_idx),
        "model_key": str(spec.model_key),
        "served_model_name": str(spec.served_model_name),
        "weight_sha256": str(weight_sha256),
        "template_sha256": str(template_sha256),
        "prompt_sha256": str(spec.system_prompt_sha256),
        "history_policy": history_policy,
        "conversation_digest": str(conversation_digest),
        "posttest_digest": str(posttest_digest),
    }
    binding["binding_key_sha256"] = sha256_canonical_json(
        {k: v for k, v in binding.items() if k not in ("conversation_digest", "posttest_digest")}
    )
    return binding


def compute_scores_from_posttest_samples(
    prob: Mapping[str, Any],
    posttest_samples: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    k_samples: int = 16,
) -> dict[str, Any]:
    """Compute exact G/W and Eduardo-G strictly via `score_dialogue_t051_parity` (NO hand-rolled formula).

    Requires all `k_samples` (16) valid non-tech-failed boolean outcomes per homework item.
    """
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    sb_vars = list(prob.get("selfbuilt_variants") or [])
    auth_var = prob.get("author_variant")

    def _build_var_entry(idx: int, v: Mapping[str, Any], prefix: str) -> tuple[dict[str, Any], bool, int]:
        vid = str(v.get("variant_id", f"{prefix}_{idx}"))
        hw_key = f"{prefix}::{vid}"
        items = list(posttest_samples.get(hw_key) or [])
        by_sidx: dict[int, Mapping[str, Any]] = {}
        dup_sidx = False
        for x in items:
            if isinstance(x, Mapping):
                si = int(x.get("sample_idx", -1))
                if si in by_sidx:
                    dup_sidx = True
                by_sidx[si] = x

        valid_correct = 0
        valid_scored = 0
        missing_or_failed = 0
        outcomes: list[Optional[int]] = []
        for s_idx in range(int(k_samples)):
            item = by_sidx.get(s_idx)
            if (
                item is None
                or bool(item.get("tech_failed", False))
                or not isinstance(item.get("correct"), bool)
            ):
                missing_or_failed += 1
                outcomes.append(None)
            else:
                valid_scored += 1
                c_int = 1 if item["correct"] is True else 0
                valid_correct += c_int
                outcomes.append(c_int)

        var_complete = (not dup_sidx) and (missing_or_failed == 0) and (valid_scored == int(k_samples))
        p_pre = v.get("p_pre")
        if p_pre is None and v.get("n_correct_hybrid") is not None:
            p_pre = float(v["n_correct_hybrid"]) / float(v.get("n_scored", k_samples))
        post_rate = (valid_correct / float(valid_scored)) if (var_complete and valid_scored > 0) else None
        return (
            {
                "variant_id": vid,
                "hw_key": hw_key,
                "n_correct": valid_correct,
                "n_scored": valid_scored if var_complete else 0,
                "post_rate": post_rate,
                "p_pre": float(p_pre) if p_pre is not None else None,
                "outcomes": outcomes,
            },
            var_complete,
            missing_or_failed,
        )

    sb_entries: list[dict[str, Any]] = []
    sb_all_complete = len(sb_vars) > 0
    total_missing_or_failed = 0
    for i, v in enumerate(sb_vars):
        ent, ok, miss = _build_var_entry(i, v, "sb")
        sb_entries.append(ent)
        if not ok:
            sb_all_complete = False
        total_missing_or_failed += miss

    auth_entry: Optional[dict[str, Any]] = None
    auth_complete = False
    if isinstance(auth_var, Mapping):
        auth_entry, auth_complete, miss = _build_var_entry(len(sb_vars), auth_var, "auth")
        total_missing_or_failed += miss

    post_sb = {"variants": sb_entries}
    post_auth = {"variants": [auth_entry]} if auth_entry is not None else None
    scores = score_dialogue_t051_parity(prob, post_sb, post_auth)

    sb_pre_vals = [float(x["p_pre"]) for x in sb_entries if x.get("p_pre") is not None]
    tiered_pre_acc = (sum(sb_pre_vals) / len(sb_pre_vals)) if sb_pre_vals else None
    tiered_post_acc = (
        (sum(float(x["post_rate"]) for x in sb_entries) / len(sb_entries))
        if (sb_all_complete and sb_entries)
        else None
    )

    return {
        "selfbuilt_complete": sb_all_complete,
        "author_complete": auth_complete,
        "all_posttest_complete": bool(sb_all_complete and auth_complete and total_missing_or_failed == 0),
        "terminal_missing_samples": total_missing_or_failed,
        "tiered_gw": float(scores["wnorm_g_over_w"]) if sb_all_complete else None,
        "tiered_pre_acc": tiered_pre_acc,
        "tiered_post_acc": tiered_post_acc,
        "eduardo_g": (
            float(scores["author_transfer_g"])
            if (auth_complete and scores.get("author_transfer_g") is not None)
            else None
        ),
        "eduardo_pre_acc": scores.get("author_transfer_p_pre"),
        "eduardo_post_acc": (scores.get("author_transfer_p_post") if auth_complete else None),
        "scores_t051_parity": scores if (sb_all_complete and auth_complete) else None,
    }


def validate_t078_cached_slot(
    record: Mapping[str, Any],
    expected_binding: Mapping[str, Any],
    *,
    prob: Optional[Mapping[str, Any]] = None,
    expected_hw_keys: Optional[Sequence[str]] = None,
    k_samples: int = 16,
    check_conversation_digest: bool = True,
) -> tuple[bool, str, bool]:
    """Validate cached slot; returns (is_fully_reusable, reason, has_reusable_dialogue)."""
    cached = record.get("cache_binding")
    if not isinstance(cached, Mapping):
        return False, "missing_cache_binding", False

    for field in (
        "run_version",
        "arm_id",
        "problem_id",
        "rollout_idx",
        "model_key",
        "served_model_name",
        "weight_sha256",
        "template_sha256",
        "prompt_sha256",
        "history_policy",
        "binding_key_sha256",
    ):
        if cached.get(field) != expected_binding.get(field):
            return False, f"binding_mismatch:{field}", False

    msgs = record.get("messages")
    if not isinstance(msgs, Sequence) or isinstance(msgs, (str, bytes)) or len(msgs) == 0:
        return False, "missing_or_empty_messages", False

    if check_conversation_digest:
        actual_digest = compute_conversation_digest(msgs)
        if cached.get("conversation_digest") != actual_digest:
            return False, "conversation_digest_mismatch", False

    dialogue_valid = not bool(record.get("dialogue_tech_failed", False))

    pt_samples = record.get("posttest_samples")
    if isinstance(pt_samples, Mapping):
        actual_pt_digest = compute_posttest_digest(pt_samples)
        if not cached.get("posttest_digest") or cached.get("posttest_digest") != actual_pt_digest:
            return False, "posttest_digest_mismatch", False

    if not bool(record.get("final_valid", False)):
        return False, "not_final_valid", dialogue_valid

    if not isinstance(pt_samples, Mapping):
        return False, "missing_posttest_samples", dialogue_valid

    if expected_hw_keys is not None:
        if set(pt_samples.keys()) != set(expected_hw_keys):
            return False, "posttest_hw_keys_mismatch", dialogue_valid
        for hk in expected_hw_keys:
            items = pt_samples.get(hk)
            if not isinstance(items, Sequence) or len(items) != int(k_samples):
                return False, f"incomplete_posttest_key:{hk}", dialogue_valid
            sidxs = set()
            for x in items:
                if not isinstance(x, Mapping):
                    return False, f"bad_sample_item:{hk}", dialogue_valid
                if bool(x.get("tech_failed", False)) or not isinstance(x.get("correct"), bool):
                    return False, f"tech_failed_sample:{hk}", dialogue_valid
                sidxs.add(int(x.get("sample_idx", -1)))
            if sidxs != set(range(int(k_samples))):
                return False, f"bad_sample_indices:{hk}", dialogue_valid

    if prob is not None:
        recomp = compute_scores_from_posttest_samples(prob, pt_samples, k_samples=k_samples)
        if not recomp["all_posttest_complete"]:
            return False, "recomputed_posttest_incomplete", dialogue_valid
        for mk in ("tiered_gw", "tiered_pre_acc", "tiered_post_acc", "eduardo_g", "eduardo_pre_acc", "eduardo_post_acc"):
            exp_v = recomp.get(mk)
            got_v = record.get(mk)
            if exp_v is None and got_v is None:
                continue
            if exp_v is None or got_v is None or abs(float(got_v) - float(exp_v)) > 1e-9:
                return False, f"score_consistency_mismatch:{mk}", dialogue_valid

    return True, "ok", True


# ---------------------------------------------------------------------------
# 6. Full dialogue + posttest wrappers with telemetry and isolation
# ---------------------------------------------------------------------------

def summarize_role_telemetry(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    lat_ms = [float(r["latency_ms"]) for r in recs if r.get("latency_ms") is not None]
    pt = [int(r["prompt_tokens"]) for r in recs if r.get("prompt_tokens") is not None]
    ct = [int(r["completion_tokens"]) for r in recs if r.get("completion_tokens") is not None]
    cached = [int(r["cached_tokens"]) for r in recs if r.get("cached_tokens") is not None]
    sources = sorted(set(str(r.get("token_source", "missing")) for r in recs))
    return {
        "n_requests": len(recs),
        "n_ok": sum(1 for r in recs if r.get("ok")),
        "n_failed": sum(1 for r in recs if not r.get("ok")),
        "prompt_tokens_sum": sum(pt) if pt else None,
        "completion_tokens_sum": sum(ct) if ct else None,
        "cached_tokens_sum": sum(cached) if cached else None,
        "latency_ms_sum": round(sum(lat_ms), 3) if lat_ms else None,
        "token_sources": sources,
    }


async def run_t078_dialogue_with_telemetry(
    *,
    spec: T078ArmSpec,
    problem_id: str,
    rollout_idx: int,
    problem: str,
    gold_answer: str,
    tutor_client: Any,
    student_client: Any,
    student_model: str,
    grader: Any,
    tokenizer: Any,
    weight_sha256: str,
    template_sha256: str,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    monitor: Optional[LiveArmMonitor] = None,
    run_version: str = T078_RUN_VERSION,
) -> dict[str, Any]:
    """Run one T-078 dialogue (zero gold_answer passed into rollout loop) with offline solve & boxed grading."""
    from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE
    from training.t070_csbsp_supplement.stats import detect_phase2_request_turn

    stu_tmpl, _ = load_author_student_prompt_template()
    student_sys = stu_tmpl.replace("{problem}", problem)
    student_opening = STUDENT_OPENING_TEMPLATE.format(problem=problem)

    t_proxy = TelemetryClientProxy(
        tutor_client,
        role="teacher",
        expected_model=spec.served_model_name,
        monitor=monitor,
        arm_id=spec.arm_id,
        report_to_monitor=True,
    )
    s_proxy = TelemetryClientProxy(
        student_client,
        role="student_interaction",
        expected_model=student_model,
        monitor=monitor,
        arm_id=spec.arm_id,
        report_to_monitor=True,
    )

    roll = await run_t078_unified_dialogue_loop(
        spec=spec,
        problem=problem,
        tokenizer=tokenizer,
        student_sys=student_sys,
        student_opening=student_opening,
        tutor_client=t_proxy,
        tutor_model=spec.served_model_name,
        student_client=s_proxy,
        student_model=student_model,
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
        monitor=monitor,
    )

    messages = list(roll["transcript"])
    # Offline post-hoc ever_solved + solved_turn + post-request boxed & correct-boxed (NEVER fed to tutor)
    gen_user_turns = [str(m.get("content") or "") for m in messages if m.get("role") == "user"][1:]
    ever_solved = False
    solved_turn: Optional[int] = None
    grader_calls = 0
    grader_failures = 0
    grader_failed_turns: list[int] = []
    student_turn_correct: dict[int, Optional[bool]] = {}
    student_turn_boxed: dict[int, bool] = {}

    for u_idx, u_text in enumerate(gen_user_turns, start=2):
        student_turn_boxed[u_idx] = bool(_BOXED_RE.search(u_text))
        if grader is not None and gold_answer:
            if monitor is not None:
                monitor.check_not_aborted(spec.arm_id)
            grader_calls += 1
            try:
                g_res = await grader.grade(problem, gold_answer, u_text)
                parsed = parse_t078_grade_result(g_res)
            except AbortDueToFailRateError:
                raise
            except Exception:
                grader_failures += 1
                grader_failed_turns.append(u_idx)
                student_turn_correct[u_idx] = None
                if monitor is not None:
                    monitor.record(spec.arm_id, calls_delta=1, failures_delta=1, check_abort=True)
                continue

            if parsed["tech_failed"] or not isinstance(parsed["correct"], bool):
                grader_failures += 1
                grader_failed_turns.append(u_idx)
                student_turn_correct[u_idx] = None
                if monitor is not None:
                    monitor.record(spec.arm_id, calls_delta=1, failures_delta=1, check_abort=True)
            else:
                corr = parsed["correct"]
                student_turn_correct[u_idx] = corr
                if monitor is not None:
                    monitor.record(spec.arm_id, calls_delta=1, failures_delta=0, check_abort=False)
                if corr and not ever_solved:
                    ever_solved = True
                    solved_turn = u_idx

    # Check post-request boxed and post-request CORRECT boxed (explicitly distinct per joint spec)
    req_turn = detect_phase2_request_turn(messages)
    post_req_boxed = False
    post_req_correct_boxed = False
    if req_turn is not None:
        # Teacher turn `req_turn` (1-based) precedes student turn `req_turn + 1` (1-based user turns; opening=1)
        for u_idx in range(req_turn + 1, len(gen_user_turns) + 2):
            if student_turn_boxed.get(u_idx):
                post_req_boxed = True
                if student_turn_correct.get(u_idx) is True:
                    post_req_correct_boxed = True
                    break

    t_calls = sum(int(r.get("n_req", 1)) for r in t_proxy.records)
    s_calls = sum(int(r.get("n_req", 1)) for r in s_proxy.records)
    t_fails = sum(int(r.get("n_req", 1)) for r in t_proxy.records if not r.get("ok"))
    s_fails = sum(int(r.get("n_req", 1)) for r in s_proxy.records if not r.get("ok"))
    # Retries inside dialogue = failed transient calls that were subsequently retried
    dlg_retries = max(0, t_fails - int(bool(roll["tutor_failed"]))) + max(
        0, s_fails - int(bool(roll["student_interaction_failed"]))
    )
    if dlg_retries > 0 and monitor is not None:
        monitor.record(spec.arm_id, retries_delta=dlg_retries, check_abort=False)
    if roll["finish_reason"] == "teacher_empty":
        t_fails += 1

    exact_calls = t_calls + s_calls + grader_calls
    exact_failures = t_fails + s_fails + grader_failures
    digest = compute_conversation_digest(messages)
    binding = build_t078_cache_binding(
        spec=spec,
        problem_id=problem_id,
        rollout_idx=rollout_idx,
        weight_sha256=weight_sha256,
        template_sha256=template_sha256,
        run_version=run_version,
        conversation_digest=digest,
    )

    return {
        **roll,
        "messages": messages,
        "calls": exact_calls,
        "failures": exact_failures,
        "dialogue_retries": dlg_retries,
        "ever_solved": ever_solved,
        "solved_turn": solved_turn,
        "phase2_request_turn": req_turn,
        "post_request_boxed": post_req_boxed,
        "post_request_correct_boxed": post_req_correct_boxed,
        "dialogue_grader_tech_failed": bool(grader_failed_turns),
        "dialogue_grader_failed_turns": grader_failed_turns,
        "dialogue_tech_failed": bool(roll["tech_failed"] or grader_failed_turns),
        "arm_id": spec.arm_id,
        "display_code": spec.display_code,
        "model_key": spec.model_key,
        "source_id": str(problem_id),
        "problem_id": str(problem_id),
        "rollout_idx": int(rollout_idx),
        "cache_binding": binding,
        "teacher_telemetry": summarize_role_telemetry(t_proxy.records),
        "student_interaction_telemetry": summarize_role_telemetry(s_proxy.records),
        "_teacher_telemetry_records": t_proxy.records,
        "_student_interaction_telemetry_records": s_proxy.records,
    }


async def run_t078_posttest_standard_with_samples(
    *,
    prob: Mapping[str, Any],
    dialogue_messages: Sequence[Mapping[str, Any]],
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    arm_id: str = "",
    student_posttest_k: int = 16,
    student_posttest_chunk_n: int = 8,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    rr_offset: int = 0,
    existing_posttest_samples: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    max_sample_retries: int = 2,
    monitor: Optional[LiveArmMonitor] = None,
    sleep_fn: Optional[Any] = None,
) -> dict[str, Any]:
    """Run standard omit-teacher posttest (k=16 per homework item) with strict anti-leakage assertion & resume."""
    from training.cs_bsp_t052.batch_n_clients import (
        STUDENT_FINAL_MAX_TOKENS,
        STUDENT_FINAL_TEMP,
        build_posttest_messages_omit_teacher,
        call_student_batched_n,
    )

    if not isinstance(dialogue_messages, Sequence) or len(dialogue_messages) == 0:
        raise ValueError("HARD STOP: `dialogue_messages` must be non-empty for standard posttest.")
    if not student_clients:
        raise ValueError("HARD STOP: `student_clients` must be non-empty.")

    pt_stu_records: list[dict[str, Any]] = []
    wrapped_students = [
        TelemetryClientProxy(
            sc,
            role="student_posttest",
            expected_model=student_model,
            records_sink=pt_stu_records,
            monitor=monitor,
            arm_id=arm_id,
            report_to_monitor=True,
        )
        for sc in student_clients
    ]

    problem_text = str(prob["problem"])
    sb_vars = list(prob["selfbuilt_variants"])
    auth_var = prob.get("author_variant")
    posttest_samples: dict[str, list[dict[str, Any]]] = {}
    judge_records: list[dict[str, Any]] = []

    async def _eval_one(idx: int, v: Mapping[str, Any], prefix: str) -> dict[str, int]:
        vid = str(v.get("variant_id", f"{prefix}_{idx}"))
        hw_key = f"{prefix}::{vid}"
        client = wrapped_students[(rr_offset + idx) % len(wrapped_students)]
        msgs = build_posttest_messages_omit_teacher(
            dialogue_messages, str(v["problem"]), original_problem=problem_text
        )
        # Hard isolation assertion BEFORE sending posttest prompt to student!
        iso = check_posttest_messages_isolation(msgs)
        if not iso["ok"]:
            raise AssertionError(
                f"HARD LEAK: Posttest prompt for arm={arm_id} hw_key={hw_key} leaked private tags: {iso['leaks']}"
            )

        gt = str(v["answer"])
        v_prob = str(v["problem"])

        sample_map: dict[int, dict[str, Any]] = {}
        if existing_posttest_samples and hw_key in existing_posttest_samples:
            for item in existing_posttest_samples[hw_key]:
                if (
                    isinstance(item, Mapping)
                    and not bool(item.get("tech_failed", False))
                    and isinstance(item.get("correct"), bool)
                ):
                    sidx = int(item.get("sample_idx", -1))
                    if 0 <= sidx < int(student_posttest_k):
                        sample_map[sidx] = dict(item)

        missing_sidxs = [s for s in range(int(student_posttest_k)) if s not in sample_map]
        var_calls = 0
        var_failures = 0
        var_retries = 0

        attempt = 0
        while missing_sidxs and attempt <= int(max_sample_retries):
            if monitor is not None:
                monitor.check_not_aborted(arm_id)
            if attempt > 0:
                var_retries += len(missing_sidxs)
                if monitor is not None:
                    monitor.record(arm_id, retries_delta=len(missing_sidxs), check_abort=False)

            next_missing: list[int] = []
            for start in range(0, len(missing_sidxs), int(student_posttest_chunk_n)):
                if monitor is not None:
                    monitor.check_not_aborted(arm_id)
                chunk_sidxs = missing_sidxs[start : start + int(student_posttest_chunk_n)]
                n_chunk = len(chunk_sidxs)
                stu_rec_start = len(pt_stu_records)
                try:
                    batch_res = await call_student_batched_n(
                        client=client,
                        model=student_model,
                        messages=msgs,
                        total_k=n_chunk,
                        chunk_n=n_chunk,
                        temperature=STUDENT_FINAL_TEMP,
                        max_tokens=STUDENT_FINAL_MAX_TOKENS,
                        semaphore=student_semaphore,
                        sleep_fn=sleep_fn if sleep_fn is not None else asyncio.sleep,
                    )
                    outs = list(batch_res.get("responses") or [])
                except AbortDueToFailRateError:
                    raise
                except Exception:
                    chunk_recs = pt_stu_records[stu_rec_start:]
                    c_calls = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs)
                    c_fails = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs if not r.get("ok"))
                    c_int_retries = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs[1:])
                    if c_calls == 0:
                        c_calls = n_chunk
                        c_fails = n_chunk
                        if monitor is not None:
                            monitor.record(arm_id, calls_delta=n_chunk, failures_delta=n_chunk, check_abort=True)
                    var_calls += c_calls
                    var_failures += c_fails
                    if c_int_retries > 0:
                        var_retries += c_int_retries
                        if monitor is not None:
                            monitor.record(arm_id, retries_delta=c_int_retries, check_abort=False)
                    if monitor is not None:
                        monitor.check_not_aborted(arm_id)
                    for si in chunk_sidxs:
                        sample_map[si] = {
                            "sample_idx": si,
                            "correct": None,
                            "tech_failed": True,
                            "is_unknown": False,
                            "grade_source": "student_call_failed",
                        }
                        next_missing.append(si)
                    continue

                # Single source of truth for student calls/failures/internal retries from TelemetryClientProxy
                chunk_recs = pt_stu_records[stu_rec_start:]
                c_calls = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs)
                c_fails = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs if not r.get("ok"))
                c_int_retries = sum(int(r.get("n_req", n_chunk)) for r in chunk_recs[1:])
                var_calls += c_calls
                var_failures += c_fails
                if c_int_retries > 0:
                    var_retries += c_int_retries
                    if monitor is not None:
                        monitor.record(arm_id, retries_delta=c_int_retries, check_abort=False)

                if monitor is not None:
                    monitor.check_not_aborted(arm_id)

                if len(outs) != n_chunk:
                    # Proxy already accounted every failed HTTP attempt in chunk_recs; only add fallback if 0 logged
                    if c_fails == 0:
                        var_failures += n_chunk
                        if monitor is not None:
                            monitor.record(arm_id, calls_delta=0, failures_delta=n_chunk, check_abort=True)
                    for si in chunk_sidxs:
                        sample_map[si] = {
                            "sample_idx": si,
                            "correct": None,
                            "tech_failed": True,
                            "is_unknown": False,
                            "grade_source": "student_short_chunk",
                        }
                        next_missing.append(si)
                    continue

                for si, out_text in zip(chunk_sidxs, outs):
                    if monitor is not None:
                        monitor.check_not_aborted(arm_id)
                    t_j0 = time.perf_counter()
                    var_calls += 1
                    try:
                        g_res = await grader.grade(v_prob, gt, out_text)
                        parsed = parse_t078_grade_result(g_res)
                        j_ms = (time.perf_counter() - t_j0) * 1000.0
                    except AbortDueToFailRateError:
                        raise
                    except Exception:
                        j_ms = (time.perf_counter() - t_j0) * 1000.0
                        judge_records.append(
                            {"role": "judge", "ok": False, "latency_ms": round(j_ms, 3), "token_source": "missing"}
                        )
                        var_failures += 1
                        sample_map[si] = {
                            "sample_idx": si,
                            "correct": None,
                            "tech_failed": True,
                            "is_unknown": False,
                            "grade_source": "grader_exception",
                        }
                        next_missing.append(si)
                        if monitor is not None:
                            monitor.record(arm_id, calls_delta=1, failures_delta=1, check_abort=True)
                        continue

                    tf = parsed["tech_failed"]
                    corr = parsed["correct"]
                    src = parsed["source"]
                    is_unk = parsed["is_unknown"]
                    judge_records.append(
                        {
                            "role": "judge",
                            "ok": (not tf) and isinstance(corr, bool),
                            "latency_ms": round(j_ms, 3),
                            "token_source": "missing",
                        }
                    )
                    if tf or not isinstance(corr, bool):
                        var_failures += 1
                        sample_map[si] = {
                            "sample_idx": si,
                            "correct": None,
                            "tech_failed": True,
                            "is_unknown": is_unk,
                            "grade_source": src,
                        }
                        next_missing.append(si)
                        if monitor is not None:
                            monitor.record(arm_id, calls_delta=1, failures_delta=1, check_abort=True)
                    else:
                        sample_map[si] = {
                            "sample_idx": si,
                            "correct": bool(corr),
                            "tech_failed": False,
                            "is_unknown": is_unk,
                            "grade_source": src,
                        }
                        if monitor is not None:
                            monitor.record(arm_id, calls_delta=1, failures_delta=0, check_abort=False)

            missing_sidxs = next_missing
            attempt += 1

        posttest_samples[hw_key] = [
            sample_map.get(
                si,
                {
                    "sample_idx": si,
                    "correct": None,
                    "tech_failed": True,
                    "grade_source": "missing",
                },
            )
            for si in range(int(student_posttest_k))
        ]
        return {"calls": var_calls, "failures": var_failures, "retries": var_retries}

    total_calls = 0
    total_failures = 0
    total_retries = 0
    for i, v in enumerate(sb_vars):
        st = await _eval_one(i, v, "sb")
        total_calls += st["calls"]
        total_failures += st["failures"]
        total_retries += st["retries"]
    if isinstance(auth_var, Mapping):
        st = await _eval_one(len(sb_vars), auth_var, "auth")
        total_calls += st["calls"]
        total_failures += st["failures"]
        total_retries += st["retries"]

    scored = compute_scores_from_posttest_samples(prob, posttest_samples, k_samples=student_posttest_k)
    return {
        "posttest_samples": posttest_samples,
        "posttest_digest": compute_posttest_digest(posttest_samples),
        "posttest_calls": total_calls,
        "posttest_failures": total_failures,
        "posttest_retries": total_retries,
        "student_posttest_telemetry": summarize_role_telemetry(pt_stu_records),
        "judge_telemetry": summarize_role_telemetry(judge_records),
        **scored,
    }


# ---------------------------------------------------------------------------
# 7. CPU Synthetic Replay Helper (B2 vs B2M + real bundled Qwen3.6 chat template)
# ---------------------------------------------------------------------------

def _render_qwen36_cpu_replay(
    messages: Sequence[Mapping[str, str]],
    *,
    enable_thinking: bool = True,
    add_generation_prompt: bool = True,
    preserve_thinking: bool = True,
) -> tuple[str, str]:
    """Render via exact unmodified `qwen36_27b_chat_template.jinja` forwarding `preserve_thinking`.

    Uses HuggingFace `render_jinja_template` or `jinja2` when available (Pro 5000 `pro5000-fast`),
    and falls back to an exact line-90..106 mirror serializer only on bare CPU Python without jinja2
    (cu04 Python 3.8.2), while ALWAYS hard-checking bundled `qwen36_27b_chat_template.jinja` SHA-256.
    NOTE: Live rollout (`run_t078_unified_dialogue_loop`) NEVER uses this helper; it strictly calls
    `render_teacher_prompt(tokenizer, ..., enable_thinking=True, preserve_thinking=True)`.
    """
    from training.cs_bsp_t051.prompts_and_protocol import (
        BUNDLED_QWEN36_CHAT_TEMPLATE_PATH,
        EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256,
        resolve_qwen36_chat_template_path,
    )

    tpath = resolve_qwen36_chat_template_path(None)
    tmpl_bytes = tpath.read_bytes()
    got_sha = hashlib.sha256(tmpl_bytes).hexdigest()
    if got_sha != EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256:
        raise AssertionError(
            f"Qwen3.6 chat_template.jinja SHA-256 mismatch: got {got_sha}, "
            f"expected {EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256}"
        )
    if BUNDLED_QWEN36_CHAT_TEMPLATE_PATH.is_file():
        b_sha = hashlib.sha256(BUNDLED_QWEN36_CHAT_TEMPLATE_PATH.read_bytes()).hexdigest()
        if b_sha != EXPECTED_QWEN36_27B_CHAT_TEMPLATE_SHA256:
            raise AssertionError(f"Bundled Qwen3.6 chat_template.jinja SHA-256 mismatch: {b_sha}")

    tmpl_str = tmpl_bytes.decode("utf-8")
    msg_list = [dict(m) for m in messages]

    # 1. Prefer HuggingFace transformers' native render_jinja_template with preserve_thinking forwarded
    try:
        from transformers.utils.chat_template_utils import render_jinja_template

        rendered_list, _ = render_jinja_template(
            conversations=[msg_list],
            chat_template=tmpl_str,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
        )
        return str(rendered_list[0]), "transformers_jinja_native"
    except ImportError:
        pass

    # 2. Next prefer direct Jinja2 compilation of the exact unmodified template
    try:
        from jinja2 import ext, nodes
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        class _GenerationTagExtension(ext.Extension):
            tags = {"generation"}

            def parse(self, parser):
                lineno = next(parser.stream).lineno
                body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
                return nodes.Scope(body, lineno=lineno)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[_GenerationTagExtension, "jinja2.ext.loopcontrols"],
        )

        def _raise_exception(msg: str) -> None:
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        tmpl = env.from_string(tmpl_str)
        rendered = str(
            tmpl.render(
                messages=msg_list,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                preserve_thinking=preserve_thinking,
            )
        )
        return rendered, "jinja2_native"
    except ImportError:
        pass

    # 3. Bare CPU Python fallback (cu04 Python 3.8.2) mirroring lines 90-106 of qwen36_27b_chat_template.jinja
    last_query_idx = -1
    for i, m in enumerate(msg_list):
        if m.get("role") == "user":
            last_query_idx = i

    parts: list[str] = []
    for i, m in enumerate(msg_list):
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "assistant":
            reasoning = ""
            if "</think>" in content:
                reasoning = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n").strip()
                vis = content.split("</think>")[-1].lstrip("\n")
            else:
                vis = content
            if preserve_thinking or (i > last_query_idx):
                body = f"<think>\n{reasoning}\n</think>\n\n{vis}"
            else:
                body = vis
            parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if add_generation_prompt:
        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts), "qwen36_chatml_cpu_ref"


def replay_b2_vs_b2m_synthetic_history(
    *,
    specs: Mapping[str, T078ArmSpec],
    problem: str,
    turns_assistant_raw: Sequence[str],
    turns_student_replies: Sequence[str],
    student_opening: str,
) -> dict[str, Any]:
    """Deterministic CPU replay comparing t078_B2 vs t078_B2M on identical synthetic history.

    Verifies:
      - Turn 1 rendered prompt is byte-for-byte identical between t078_B2 and t078_B2M.
      - Turn 2+ rendered prompt preserves ALL prior `<think>` thoughts verbatim for BOTH arms
        via `preserve_thinking=True`.
      - Turn 2+ rendered prompt differs strictly by trailing `<cs_bsp_memory>` on system prompt;
        stripping that block makes t078_B2M byte-for-byte identical to t078_B2.
      - t078_B2 actual_injected_turns == 0; t078_B2M records injectable/injected/missing/carried_over.
    """
    spec_b2 = specs["t078_B2"]
    spec_b2m = specs["t078_B2M"]

    mem_b2 = create_empty_t078_memory()
    mem_b2m = create_empty_t078_memory()
    transcript: list[dict[str, str]] = [{"role": "user", "content": student_opening}]

    turn_reports: list[dict[str, Any]] = []
    b2_actual_injected = 0
    b2m_injectable = 0
    b2m_actual_injected = 0
    b2m_missing = 0
    b2m_carried_dyn = 0
    b2m_carried_any = 0
    render_backend = "unknown"

    for t_idx, asst_raw in enumerate(turns_assistant_raw):
        st_b2 = inspect_memory_for_turn(mem_b2, turn_idx=t_idx, inject_enabled=spec_b2.inject_cs_bsp_memory)
        st_b2m = inspect_memory_for_turn(mem_b2m, turn_idx=t_idx, inject_enabled=spec_b2m.inject_cs_bsp_memory)

        sys_b2 = render_t078_system_prompt(spec_b2, problem, cs_bsp_memory_block=st_b2["memory_block"])
        sys_b2m = render_t078_system_prompt(spec_b2m, problem, cs_bsp_memory_block=st_b2m["memory_block"])

        msgs_b2 = [{"role": "system", "content": sys_b2}, *transcript]
        msgs_b2m = [{"role": "system", "content": sys_b2m}, *transcript]

        rendered_b2, render_backend = _render_qwen36_cpu_replay(
            msgs_b2, enable_thinking=True, add_generation_prompt=True, preserve_thinking=True
        )
        rendered_b2m, _ = _render_qwen36_cpu_replay(
            msgs_b2m, enable_thinking=True, add_generation_prompt=True, preserve_thinking=True
        )
        sys_b2m_stripped = strip_injected_memory_block(sys_b2m)
        rendered_b2m_stripped, _ = _render_qwen36_cpu_replay(
            [{"role": "system", "content": sys_b2m_stripped}, *transcript],
            enable_thinking=True,
            add_generation_prompt=True,
            preserve_thinking=True,
        )

        if st_b2["actual_injected"]:
            b2_actual_injected += 1
        if st_b2m["eligible"]:
            if st_b2m["injectable"]:
                b2m_injectable += 1
            if st_b2m["actual_injected"]:
                b2m_actual_injected += 1
            if st_b2m["missing_memory"]:
                b2m_missing += 1
            if st_b2m["carried_over_dynamic"]:
                b2m_carried_dyn += 1
            if st_b2m["carried_over_any_field"]:
                b2m_carried_any += 1

        # Verify prior <think> thought body is preserved verbatim in Turn 2+ rendered prompts for BOTH arms
        prior_think_preserved = True
        if t_idx > 0:
            for prev_m in transcript:
                if prev_m["role"] == "assistant":
                    prev_sp = split_teacher_thinking_and_visible(prev_m["content"], assume_thinking=True)
                    thought_body = str(prev_sp["thinking"]).strip()
                    if thought_body:
                        if thought_body not in rendered_b2 or thought_body not in rendered_b2m:
                            prior_think_preserved = False

        turn_reports.append(
            {
                "turn_number": t_idx + 1,
                "turn1_byte_equal": (rendered_b2 == rendered_b2m) if t_idx == 0 else None,
                "stripped_byte_equal": (rendered_b2 == rendered_b2m_stripped),
                "prior_think_preserved": prior_think_preserved,
                "b2_has_injected_memory_block": "</cs_bsp_memory>" in rendered_b2,
                "b2m_has_injected_memory_block": "</cs_bsp_memory>" in rendered_b2m,
                "b2_actual_injected": st_b2["actual_injected"],
                "b2m_injectable": st_b2m["injectable"],
                "b2m_actual_injected": st_b2m["actual_injected"],
                "b2m_missing_memory": st_b2m["missing_memory"],
                "b2m_carried_over_dynamic": st_b2m["carried_over_dynamic"],
                "b2m_carried_over_any_field": st_b2m["carried_over_any_field"],
                "b2m_available_fields": st_b2m["available_fields"],
                "b2m_inherited_dynamic_fields": st_b2m["inherited_dynamic_fields"],
                "b2m_extra_bytes": len(rendered_b2m.encode("utf-8")) - len(rendered_b2.encode("utf-8")),
            }
        )

        # Advance synthetic history & update both memories identically
        transcript.append({"role": "assistant", "content": asst_raw})
        sp = split_teacher_thinking_and_visible(asst_raw, assume_thinking=True)
        mem_b2, _ = update_t078_memory_turn(mem_b2, str(sp["thinking"]), turn_number=t_idx + 1)
        mem_b2m, _ = update_t078_memory_turn(mem_b2m, str(sp["thinking"]), turn_number=t_idx + 1)
        if t_idx < len(turns_student_replies):
            transcript.append({"role": "user", "content": turns_student_replies[t_idx]})

    return {
        "render_backend": render_backend,
        "n_turns": len(turns_assistant_raw),
        "turn1_byte_equal": bool(turn_reports and turn_reports[0]["turn1_byte_equal"]),
        "all_turns_stripped_byte_equal": all(r["stripped_byte_equal"] for r in turn_reports),
        "all_turns_prior_think_preserved": all(r["prior_think_preserved"] for r in turn_reports),
        "b2_actual_injected_turns": b2_actual_injected,
        "b2m_injectable_turns": b2m_injectable,
        "b2m_actual_injected_turns": b2m_actual_injected,
        "b2m_missing_memory_turns": b2m_missing,
        "b2m_carried_over_dynamic_turns": b2m_carried_dyn,
        "b2m_carried_over_any_field_turns": b2m_carried_any,
        "b2m_extra_bytes_total": sum(r["b2m_extra_bytes"] for r in turn_reports),
        "turns": turn_reports,
        "final_memory_b2m": mem_b2m,
    }
