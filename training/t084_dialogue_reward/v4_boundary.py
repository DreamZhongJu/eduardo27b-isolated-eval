"""Model-call boundary instrumentation, T-039 v2 request coalescing, and disk replay client.

Attaches solely at eduardo.utils._CLIENT_CACHE so unmodified upstream:
- eduardo.eduardo_interaction.EduardoInteraction
- eduardo.reward_function.eduardo_reward_func
- eduardo.metrics.judge_quality.majority_vote
- eduardo.metrics.correctness.compute_fraction
- eduardo.utils.grade_math_answer
run directly with zero re-implementation of teaching, prompting, judging, grading, or reward math.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Any, Callable

from .v4_config import DEFAULT_JUDGE_SERVED_MODEL

CURRENT_LESSON_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "t084_v4_lesson_ctx", default=None
)

CLASSROOM_STUDENT_API = "http://t084.v4.local/student_interaction/v1"
_CLASSROOM_SESSION: list[dict[str, Any]] = []


async def _route_to_lesson_client(**kwargs: Any) -> Any:
    """Forward a student-interaction call to the client of the lesson that issued it."""
    ctx = CURRENT_LESSON_CTX.get()
    if ctx is None or ctx.get("student_client") is None:
        raise RuntimeError("student_interaction call outside a classroom lesson")
    return await ctx["student_client"].chat.completions.create(**kwargs)


def assert_no_classroom_session(what: str) -> None:
    if _CLASSROOM_SESSION:
        raise RuntimeError(f"{what} must not overlap a running classroom_session")


def current_classroom_session(student_api_key_env: str) -> dict[str, Any]:
    if not _CLASSROOM_SESSION:
        raise RuntimeError("run_fixed_teacher_classroom requires an open classroom_session")
    if _CLASSROOM_SESSION[0]["key_env"] != student_api_key_env:
        raise RuntimeError("student_api_key_env differs from the open classroom_session")
    return _CLASSROOM_SESSION[0]


@contextlib.contextmanager
def classroom_session(student_api_key_env: str = "SERVING_API_KEY"):
    """Register ONE routing student client and ONE student semaphore for a whole batch of lessons.

    Lessons never touch eduardo.utils globals. The session must outlive all of its lessons.
    """
    import eduardo.utils as eu

    assert_no_classroom_session("classroom_session")
    key = f"{CLASSROOM_STUDENT_API}::{student_api_key_env}"
    if key in eu._CLIENT_CACHE:
        raise RuntimeError(f"student client already registered: {key}")
    state = {"key_env": student_api_key_env, "running": 0}
    eu._CONCURRENCY_SEMAPHORES.pop("student", None)  # rebuilt lazily in the current event loop
    eu._CLIENT_CACHE[key] = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_route_to_lesson_client))
    )
    _CLASSROOM_SESSION.append(state)
    try:
        yield state
        if state["running"]:
            raise RuntimeError(f"classroom_session closed with {state['running']} lessons still running")
    finally:
        _CLASSROOM_SESSION.clear()
        eu._CLIENT_CACHE.pop(key, None)
        eu._CONCURRENCY_SEMAPHORES.pop("student", None)


_LEAKAGE_PROMPT_MARKER = "checking a tutor-student conversation for answer leakage"
_TEACHING_PROMPT_MARKER = "checking a tutor-student conversation for disqualifying tutor errors"
_EXPECTED_VLLM_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


class StopGateTriggered(RuntimeError):
    """Raised before dispatching post-tests when judge technical failure rate exceeds threshold."""

    def __init__(self, reason: str, failure_rate: float) -> None:
        super().__init__(f"{reason} (failure_rate={failure_rate:.6f})")
        self.reason = reason
        self.failure_rate = failure_rate


def canonical_request_sha256(
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int | None,
    extra_body: dict[str, Any] | None,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "extra_body": extra_body,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _detect_judge_criterion(messages: list[dict[str, Any]]) -> str:
    txt = str(messages[0].get("content") or "") if messages else ""
    if _LEAKAGE_PROMPT_MARKER in txt:
        return "judge_no_leak"
    if _TEACHING_PROMPT_MARKER in txt:
        return "judge_teaching"
    raise ValueError(f"Unrecognized judge prompt header (cannot classify criterion): {txt[:120]!r}")


def _make_openai_response(text: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=SimpleNamespace(content=text))]
    )


@dataclass
class BoundaryCallRecord:
    """Exact telemetry for one logical model call (1 vote, 1 post-test attempt, or 1 student turn)."""

    lesson_key: tuple[str, int, int, str, int]
    role: str  # student_interaction | judge_no_leak | judge_teaching | student_posttest
    logical_slot: int
    request_model: str
    request_messages: list[dict[str, Any]]
    request_temperature: float | None
    request_max_tokens: int | None
    request_extra_body: dict[str, Any] | None
    input_sha256: str
    physical_request_id: int
    batch_n: int
    choice_index: int
    raw_response: str | None
    attempts: int
    retries: int
    tech_failed: bool
    error_message: str | None = None

    def to_disk_dict(self, *, include_messages: bool = False) -> dict[str, Any]:
        d = asdict(self)
        d["lesson_key"] = list(self.lesson_key)
        if not include_messages:
            d.pop("request_messages", None)
        return d


class RoleTransportMetrics:
    """Tracks physical requests, logical slots, n-histogram, retries, and final failures."""

    def __init__(self) -> None:
        self.physical_requests: int = 0
        self.logical_dispatches: int = 0
        self.n_histogram: dict[int, int] = {}
        self.retry_events: int = 0
        self.failed_slot_events: int = 0
        self.slot_records: dict[tuple[tuple[str, int, int, str, int], str, int], BoundaryCallRecord] = {}

    def record_physical(self, n: int) -> int:
        self.physical_requests += 1
        self.logical_dispatches += n
        self.n_histogram[n] = self.n_histogram.get(n, 0) + 1
        return self.physical_requests

    @property
    def logical_slots(self) -> int:
        return len(self.slot_records)

    @property
    def final_failures(self) -> int:
        return sum(1 for rec in self.slot_records.values() if rec.tech_failed)

    @property
    def final_failure_rate(self) -> float:
        total = self.logical_slots
        return (self.final_failures / total) if total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_slots": self.logical_slots,
            "physical_requests": self.physical_requests,
            "logical_dispatches": self.logical_dispatches,
            "n_histogram": {str(k): v for k, v in sorted(self.n_histogram.items())},
            "retry_events": self.retry_events,
            "failed_slot_events": self.failed_slot_events,
            "final_failures": self.final_failures,
            "final_failure_rate": self.final_failure_rate,
        }


class ChunkJudgeBarrier:
    """Synchronizes a chunk of lessons between judge completion and student post-test dispatch.

    Every lesson in the chunk finishes judging (or is marked judge-done if gated) before
    ANY student post-test request in that chunk is sent. If judge failure rate exceeds
    the 1% stop gate (cumulative OR within chunk), all waiters raise StopGateTriggered
    so ZERO post-tests are sent after judge threshold breach.
    """

    def __init__(
        self,
        *,
        chunk_size: int,
        judge_metrics: RoleTransportMetrics,
        threshold: float,
        chunk_start_slots: int,
        chunk_start_failures: int,
    ) -> None:
        self.chunk_size = chunk_size
        self.judge_metrics = judge_metrics
        self.threshold = threshold
        self.chunk_start_slots = chunk_start_slots
        self.chunk_start_failures = chunk_start_failures
        self._done_lessons: set[tuple[str, int, int, str, int]] = set()
        self._all_judged = asyncio.Event()
        self.stop_triggered: bool = False
        self.stop_reason: str | None = None
        self.stop_rate: float = 0.0
        if chunk_size <= 0:
            self._all_judged.set()

    def mark_lesson_judge_done(self, lesson_key: tuple[str, int, int, str, int]) -> None:
        if lesson_key in self._done_lessons:
            return
        self._done_lessons.add(lesson_key)
        if len(self._done_lessons) >= self.chunk_size:
            self._evaluate_gate()
            self._all_judged.set()

    def _evaluate_gate(self) -> None:
        cum_rate = self.judge_metrics.final_failure_rate
        chunk_slots = self.judge_metrics.logical_slots - self.chunk_start_slots
        chunk_fails = self.judge_metrics.final_failures - self.chunk_start_failures
        chunk_rate = (chunk_fails / chunk_slots) if chunk_slots > 0 else 0.0
        effective_rate = max(cum_rate, chunk_rate)
        if effective_rate > self.threshold:
            self.stop_triggered = True
            self.stop_reason = "judge_failure_rate_exceeded"
            self.stop_rate = effective_rate

    async def wait_before_posttest(self, lesson_key: tuple[str, int, int, str, int]) -> None:
        self.mark_lesson_judge_done(lesson_key)
        await self._all_judged.wait()
        if self.stop_triggered:
            raise StopGateTriggered(self.stop_reason or "judge_failure_rate_exceeded", self.stop_rate)


def _normalize_transport_choices(raw_result: Any, expected_n: int) -> dict[int, str | None]:
    """Validate and index choices returned by transport(payload) for n=expected_n.

    Accepts list of (index, text_or_none) tuples or dicts {'index': i, 'text': ...}.
    Handles out-of-order / reversed choices cleanly; strictly rejects missing or duplicate indices!
    """
    if raw_result is None:
        raise asyncio.TimeoutError("Transport returned None (whole-batch failure)")
    if not isinstance(raw_result, (list, tuple)):
        raise asyncio.TimeoutError(f"Transport returned invalid response type: {type(raw_result).__name__}")

    by_idx: dict[int, str | None] = {}
    for entry in raw_result:
        if isinstance(entry, tuple) and len(entry) == 2:
            idx, text = entry
        elif isinstance(entry, dict) and "index" in entry:
            idx = entry["index"]
            text = entry.get("text", entry.get("content"))
        else:
            raise asyncio.TimeoutError(f"Invalid choice entry format: {entry!r}")
        if not isinstance(idx, int):
            raise asyncio.TimeoutError(f"Non-integer choice index: {idx!r}")
        if idx in by_idx:
            raise asyncio.TimeoutError(f"Duplicate choice index {idx} in batch n={expected_n}")
        by_idx[idx] = None if text is None else str(text)

    if sorted(by_idx.keys()) != list(range(expected_n)):
        raise asyncio.TimeoutError(
            f"Choice indices mismatch for n={expected_n}: got {sorted(by_idx.keys())}"
        )
    return by_idx


class _Waiter:
    def __init__(self, future: asyncio.Future, task_id: int) -> None:
        self.future = future
        self.task_id = task_id


class BoundaryAsyncClient:
    """Drop-in openai.AsyncClient replacement installed at eduardo.utils._CLIENT_CACHE.

    Handles:
    - Exact request capture (model, messages, temperature, max_tokens, extra_body, input_sha256)
    - Strict Qwen4 judge model & enable_thinking=False assertion
    - speedup='off' (n=1 pass-through) vs speedup='v2' (identical concurrent request n-coalescing)
    - Exact logical slot attribution via asyncio.current_task() across upstream retries
    - Optional ChunkJudgeBarrier gate before student_posttest dispatch
    """

    def __init__(
        self,
        *,
        endpoint_kind: str,  # "judge" | "student_posttest" | "student_interaction"
        transport: Callable[[dict[str, Any]], Any],
        speedup: str = "off",
        expected_batch_n: int = 1,
        metrics: RoleTransportMetrics | None = None,
        expected_judge_model: str = DEFAULT_JUDGE_SERVED_MODEL,
        barrier_getter: Callable[[], ChunkJudgeBarrier | None] | None = None,
        max_attempts: int = 4,
        expected_judge_slots_per_lesson: int = 6,
    ) -> None:
        if endpoint_kind not in ("judge", "student_posttest", "student_interaction"):
            raise ValueError(f"Invalid endpoint_kind: {endpoint_kind!r}")
        if speedup not in ("off", "v2"):
            raise ValueError(f"Invalid speedup: {speedup!r}")
        self.endpoint_kind = endpoint_kind
        self.transport = transport
        self.speedup = speedup
        self.expected_batch_n = int(expected_batch_n)
        self.metrics = metrics if metrics is not None else RoleTransportMetrics()
        self.expected_judge_model = expected_judge_model
        self.barrier_getter = barrier_getter
        self.max_attempts = int(max_attempts)
        self.expected_judge_slots_per_lesson = int(expected_judge_slots_per_lesson)
        self._final_judge_slots_by_lesson: dict[tuple[str, int, int, str, int], set[tuple[str, int]]] = {}

        self._task_to_slot: dict[tuple[tuple[str, int, int, str, int], str, int], int] = {}
        self._next_slot: dict[tuple[tuple[str, int, int, str, int], str], int] = {}
        self._pending_batches: dict[tuple[Any, ...], dict[str, Any]] = {}

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _resolve_role_and_validate(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        extra_body: dict[str, Any] | None,
    ) -> str:
        if self.endpoint_kind == "judge":
            role = _detect_judge_criterion(messages)
            if model != self.expected_judge_model:
                raise ValueError(
                    f"Judge request model mismatch: got {model!r}, required {self.expected_judge_model!r}"
                )
            if extra_body != _EXPECTED_VLLM_NO_THINKING:
                raise ValueError(
                    f"Judge extra_body must disable thinking ({_EXPECTED_VLLM_NO_THINKING!r}), got {extra_body!r}"
                )
            return role
        return self.endpoint_kind

    def _get_or_create_slot(
        self,
        *,
        lesson_key: tuple[str, int, int, str, int],
        role: str,
        task_id: int,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        extra_body: dict[str, Any] | None,
        input_sha256: str,
    ) -> BoundaryCallRecord:
        tkey = (lesson_key, role, task_id)
        if tkey not in self._task_to_slot:
            skey = (lesson_key, role)
            slot_idx = self._next_slot.get(skey, 0)
            self._next_slot[skey] = slot_idx + 1
            self._task_to_slot[tkey] = slot_idx
            rec = BoundaryCallRecord(
                lesson_key=lesson_key,
                role=role,
                logical_slot=slot_idx,
                request_model=model,
                request_messages=[dict(m) for m in messages],
                request_temperature=temperature,
                request_max_tokens=max_tokens,
                request_extra_body=dict(extra_body) if isinstance(extra_body, dict) else extra_body,
                input_sha256=input_sha256,
                physical_request_id=0,
                batch_n=1,
                choice_index=0,
                raw_response=None,
                attempts=0,
                retries=0,
                tech_failed=True,
                error_message=None,
            )
            self.metrics.slot_records[(lesson_key, role, slot_idx)] = rec
        else:
            slot_idx = self._task_to_slot[tkey]
            rec = self.metrics.slot_records[(lesson_key, role, slot_idx)]
        return rec

    async def _invoke_transport(self, payload: dict[str, Any]) -> Any:
        res = self.transport(payload)
        if asyncio.iscoroutine(res):
            res = await res
        return res

    def _maybe_mark_judge_slot_final(self, rec: BoundaryCallRecord) -> None:
        if self.endpoint_kind != "judge" or self.barrier_getter is None:
            return
        if (not rec.tech_failed) or (rec.attempts >= self.max_attempts):
            s = self._final_judge_slots_by_lesson.setdefault(rec.lesson_key, set())
            s.add((rec.role, rec.logical_slot))
            if len(s) >= self.expected_judge_slots_per_lesson:
                barrier = self.barrier_getter()
                if barrier is not None:
                    barrier.mark_lesson_judge_done(rec.lesson_key)

    async def _create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        ctx = CURRENT_LESSON_CTX.get()
        if ctx is None:
            lesson_key = ("unknown", 0, 0, "unknown", 0)
        else:
            lesson_key = tuple(ctx["lesson_key"])

        role = self._resolve_role_and_validate(model=model, messages=messages, extra_body=extra_body)

        # If this is student_posttest and a ChunkJudgeBarrier is active, wait until all lessons
        # in the chunk finish judging and check the 1% judge failure stop gate BEFORE dispatching!
        if self.endpoint_kind == "student_posttest" and self.barrier_getter is not None:
            barrier = self.barrier_getter()
            if barrier is not None:
                await barrier.wait_before_posttest(lesson_key)

        input_sha = canonical_request_sha256(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        task = asyncio.current_task()
        task_id = id(task) if task is not None else 0
        rec = self._get_or_create_slot(
            lesson_key=lesson_key,
            role=role,
            task_id=task_id,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
            input_sha256=input_sha,
        )
        rec.attempts += 1
        if rec.attempts > 1:
            rec.retries += 1
            self.metrics.retry_events += 1

        if self.speedup == "off" or self.endpoint_kind == "student_interaction" or self.expected_batch_n <= 1:
            phys_id = self.metrics.record_physical(1)
            payload = {
                "physical_request_id": phys_id,
                "endpoint_kind": self.endpoint_kind,
                "role": role,
                "lesson_key": lesson_key,
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "extra_body": extra_body,
                "n": 1,
                "input_sha256": input_sha,
                "attempt": rec.attempts,
            }
            try:
                raw_res = await self._invoke_transport(payload)
                indexed = _normalize_transport_choices(raw_res, 1)
                text = indexed[0]
            except Exception as exc:
                self.metrics.failed_slot_events += 1
                rec.physical_request_id = phys_id
                rec.batch_n = 1
                rec.choice_index = 0
                rec.raw_response = None
                rec.tech_failed = True
                rec.error_message = f"{type(exc).__name__}: {exc}"
                self._maybe_mark_judge_slot_final(rec)
                if isinstance(exc, asyncio.TimeoutError):
                    raise
                raise asyncio.TimeoutError(str(exc)) from exc

            rec.physical_request_id = phys_id
            rec.batch_n = 1
            rec.choice_index = 0
            if text is None:
                self.metrics.failed_slot_events += 1
                rec.raw_response = None
                rec.tech_failed = True
                rec.error_message = "choice_0_returned_none"
                self._maybe_mark_judge_slot_final(rec)
                raise asyncio.TimeoutError("choice 0 returned None")
            rec.raw_response = text
            rec.tech_failed = False
            rec.error_message = None
            self._maybe_mark_judge_slot_final(rec)
            return _make_openai_response(text)

        # speedup == "v2": coalesce concurrent identical n=1 calls in the same tick
        batch_key = (lesson_key, role, input_sha, rec.attempts)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        waiter = _Waiter(fut, task_id)

        entry = self._pending_batches.get(batch_key)
        if entry is None:
            entry = {
                "waiters": [waiter],
                "records": [rec],
                "payload_base": {
                    "endpoint_kind": self.endpoint_kind,
                    "role": role,
                    "lesson_key": lesson_key,
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "extra_body": extra_body,
                    "input_sha256": input_sha,
                    "attempt": rec.attempts,
                },
                "flushed": False,
            }
            self._pending_batches[batch_key] = entry
            asyncio.create_task(self._schedule_flush(batch_key))
        else:
            entry["waiters"].append(waiter)
            entry["records"].append(rec)

        if len(entry["waiters"]) >= self.expected_batch_n and not entry["flushed"]:
            await self._flush_batch(batch_key)

        return await fut

    async def _schedule_flush(self, batch_key: tuple[Any, ...]) -> None:
        # Two event-loop yields let all sibling asyncio.gather tasks enqueue before flushing.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        await self._flush_batch(batch_key)

    async def _flush_batch(self, batch_key: tuple[Any, ...]) -> None:
        entry = self._pending_batches.pop(batch_key, None)
        if entry is None or entry["flushed"]:
            return
        entry["flushed"] = True
        waiters: list[_Waiter] = entry["waiters"]
        records: list[BoundaryCallRecord] = entry["records"]
        k = len(waiters)
        phys_id = self.metrics.record_physical(k)
        payload = dict(entry["payload_base"], physical_request_id=phys_id, n=k)

        try:
            raw_res = await self._invoke_transport(payload)
            indexed = _normalize_transport_choices(raw_res, k)
        except Exception as exc:
            # Merged batch failure counts as k failed logical slots (per Worker Guide #23 / deviations #7).
            self.metrics.failed_slot_events += k
            err_msg = f"{type(exc).__name__}: {exc}"
            for i, (w, rec) in enumerate(zip(waiters, records)):
                rec.physical_request_id = phys_id
                rec.batch_n = k
                rec.choice_index = i
                rec.raw_response = None
                rec.tech_failed = True
                rec.error_message = err_msg
                self._maybe_mark_judge_slot_final(rec)
                if not w.future.done():
                    w.future.set_exception(asyncio.TimeoutError(err_msg))
            return

        for i, (w, rec) in enumerate(zip(waiters, records)):
            text = indexed[i]
            rec.physical_request_id = phys_id
            rec.batch_n = k
            rec.choice_index = i
            if text is None:
                self.metrics.failed_slot_events += 1
                rec.raw_response = None
                rec.tech_failed = True
                rec.error_message = f"choice_{i}_returned_none"
                self._maybe_mark_judge_slot_final(rec)
                if not w.future.done():
                    w.future.set_exception(asyncio.TimeoutError(f"choice {i} returned None"))
            else:
                rec.raw_response = text
                rec.tech_failed = False
                rec.error_message = None
                self._maybe_mark_judge_slot_final(rec)
                if not w.future.done():
                    w.future.set_result(_make_openai_response(text))


class DiskReplayAsyncClient:
    """Replays verbatim persisted raw_response records from disk directly into upstream eduardo_reward_func.

    Zero external model calls. Verifies exact model name, thinking-off extra_body, and input_sha256.
    """

    def __init__(
        self,
        *,
        endpoint_kind: str,  # "judge" | "student_posttest"
        records_by_key: dict[tuple[tuple[str, int, int, str, int], str], list[dict[str, Any]]],
        expected_judge_model: str = DEFAULT_JUDGE_SERVED_MODEL,
    ) -> None:
        self.endpoint_kind = endpoint_kind
        self.records_by_key = {k: list(v) for k, v in records_by_key.items()}
        self.expected_judge_model = expected_judge_model
        self._cursors: dict[tuple[tuple[str, int, int, str, int], str], int] = {}
        self.mismatches: list[str] = []
        self.checked_calls: int = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        ctx = CURRENT_LESSON_CTX.get()
        assert ctx is not None, "CURRENT_LESSON_CTX must be set during disk replay"
        lesson_key = tuple(ctx["lesson_key"])
        if self.endpoint_kind == "judge":
            role = _detect_judge_criterion(messages)
            if model != self.expected_judge_model:
                self.mismatches.append(f"{lesson_key}:{role}:model={model!r}")
            if extra_body != _EXPECTED_VLLM_NO_THINKING:
                self.mismatches.append(f"{lesson_key}:{role}:extra_body={extra_body!r}")
        else:
            role = "student_posttest"

        k = (lesson_key, role)
        recs = self.records_by_key.get(k, [])
        idx = self._cursors.get(k, 0)
        if idx >= len(recs):
            self.mismatches.append(f"{lesson_key}:{role}:missing_disk_record_at_slot_{idx}")
            raise asyncio.TimeoutError(f"Missing disk record for {lesson_key} {role} slot {idx}")
        self._cursors[k] = idx + 1
        rec = recs[idx]
        self.checked_calls += 1

        actual_sha = canonical_request_sha256(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        if rec.get("input_sha256") != actual_sha:
            self.mismatches.append(
                f"{lesson_key}:{role}:slot_{idx}:input_sha256_mismatch:{actual_sha}!={rec.get('input_sha256')}"
            )
        if rec.get("request_model") != model:
            self.mismatches.append(
                f"{lesson_key}:{role}:slot_{idx}:model_mismatch:{model}!={rec.get('request_model')}"
            )

        raw = rec.get("raw_response")
        if raw is None or rec.get("tech_failed"):
            # Raising non-retriable? Actually replay runs with num_retries=0 so TimeoutError triggers fallback=None immediately.
            raise asyncio.TimeoutError(f"Replayed failed slot {lesson_key}:{role}:{idx}")
        return _make_openai_response(str(raw))
