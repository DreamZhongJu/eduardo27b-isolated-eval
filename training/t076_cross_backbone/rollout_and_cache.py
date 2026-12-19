"""T-076 rollout wrapper, service-routing guard, cache-key binding, and token/latency telemetry.

Reuses T-070's verified `rollout_t070_dialogue` and `evaluate_dialogue_posttest_mode` read-only.
Adds:
  1. Strict served-model identity check against /v1/models (hard-stop on wrong service/model).
  2. Cache binding to (run_version, arm_id, problem_id, rollout_idx, model_key, weight_sha256,
     template_sha256, prompt_sha256, history_policy, conversation_digest).
  3. Per-request actual token (prompt/completion/visible/thinking/cached) & latency telemetry,
     distinguishing native vLLM counts, offline tokenizer estimates, and missing counts.
  4. Turn 1 / Turn 2+ sentinel memory & student-isolation verification helpers.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any, Mapping, Optional, Sequence
import urllib.request

from training.t070_csbsp_supplement.arm_configs import (
    T070ArmSpec,
    sha256_canonical_json,
)
from training.t070_csbsp_supplement.live_rollout import (
    evaluate_dialogue_posttest_mode,
    rollout_t070_dialogue,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_private_tags,
    split_teacher_thinking_and_visible,
)
from training.t076_cross_backbone.arm_configs import (
    T076_MEMORY_ARMS,
    T076_RUN_VERSION,
    T076_SERVED_MODEL_NAMES,
)


def compute_conversation_digest(transcript: Sequence[Mapping[str, Any]]) -> str:
    """Canonical SHA-256 digest of a dialogue transcript."""
    canon = [
        {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
        for m in transcript
    ]
    return hashlib.sha256(
        json.dumps(canon, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_cache_binding(
    *,
    spec: T070ArmSpec,
    problem_id: str,
    rollout_idx: int,
    weight_sha256: str,
    template_sha256: str,
    run_version: str = T076_RUN_VERSION,
    conversation_digest: str = "",
) -> dict[str, Any]:
    """Build strict cache-key metadata for one (arm, problem, rollout) slot."""
    history_policy = f"{spec.history_think}|mem={int(bool(spec.use_cs_bsp_memory))}|think={int(bool(spec.enable_thinking))}"
    binding: dict[str, Any] = {
        "run_version": str(run_version),
        "arm_id": str(spec.arm_id),
        "problem_id": str(problem_id),
        "rollout_idx": int(rollout_idx),
        "model_key": str(spec.model_key),
        "served_model_name": T076_SERVED_MODEL_NAMES[spec.model_key],
        "weight_sha256": str(weight_sha256),
        "template_sha256": str(template_sha256),
        "prompt_sha256": str(spec.system_prompt_sha256),
        "history_policy": history_policy,
        "conversation_digest": str(conversation_digest),
    }
    binding["binding_key_sha256"] = sha256_canonical_json(
        {k: v for k, v in binding.items() if k != "conversation_digest"}
    )
    return binding


def validate_cached_slot(
    record: Mapping[str, Any],
    expected_binding: Mapping[str, Any],
    *,
    check_conversation_digest: bool = True,
) -> tuple[bool, str]:
    """Validate that a cached slot matches the exact run/weight/template/prompt/history binding."""
    cached = record.get("cache_binding")
    if not isinstance(cached, Mapping):
        return False, "missing_cache_binding"

    required_fields = (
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
    )
    for field in required_fields:
        if cached.get(field) != expected_binding.get(field):
            return False, f"binding_mismatch:{field}"

    if check_conversation_digest:
        transcript = record.get("transcript")
        if not isinstance(transcript, Sequence):
            return False, "missing_transcript"
        actual_digest = compute_conversation_digest(transcript)
        if cached.get("conversation_digest") != actual_digest:
            return False, "conversation_digest_mismatch"

    return True, "ok"


def verify_served_model_identity(
    api_base: str,
    expected_served_model: str,
    *,
    timeout_s: float = 10.0,
    models_response_override: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Query /v1/models (or synthetic response) and hard-stop if expected served model is absent."""
    if models_response_override is not None:
        payload = dict(models_response_override)
    else:
        url = api_base.rstrip("/") + "/models"
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

    model_ids = [str(item.get("id", "")) for item in (payload.get("data") or []) if isinstance(item, Mapping)]
    if expected_served_model not in model_ids:
        raise RuntimeError(
            f"HARD STOP: Service routing mismatch at {api_base}: "
            f"expected served model {expected_served_model!r}, got {model_ids!r}"
        )
    return {
        "ok": True,
        "api_base": api_base,
        "expected_served_model": expected_served_model,
        "available_models": model_ids,
    }


def _extract_usage_dict(resp: Any) -> tuple[Optional[int], Optional[int], Optional[int], str]:
    """Extract (prompt_tokens, completion_tokens, cached_tokens, source) from OpenAI/vLLM response."""
    usage = getattr(resp, "usage", None)
    if usage is None and isinstance(resp, Mapping):
        usage = resp.get("usage")
    if usage is None:
        return None, None, None, "missing"

    def _get(obj: Any, key: str) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key)
        return getattr(obj, key, None)

    pt = _get(usage, "prompt_tokens")
    ct = _get(usage, "completion_tokens")
    details = _get(usage, "prompt_tokens_details")
    cached = _get(details, "cached_tokens") if details is not None else _get(usage, "cached_tokens")

    if isinstance(pt, int) and isinstance(ct, int):
        return pt, ct, (int(cached) if isinstance(cached, int) else None), "native"
    return None, None, None, "missing"


class _TelemetryCompletionsProxy:
    def __init__(
        self,
        inner_fn: Any,
        role: str,
        expected_model: Optional[str],
        records: list[dict[str, Any]],
        tokenizer: Any = None,
    ) -> None:
        self._inner_fn = inner_fn
        self._role = role
        self._expected_model = expected_model
        self._records = records
        self._tokenizer = tokenizer

    async def create(self, **kwargs: Any) -> Any:
        req_model = str(kwargs.get("model", ""))
        if self._expected_model and req_model != self._expected_model:
            raise RuntimeError(
                f"HARD STOP: Wrong model requested on {self._role} client: "
                f"got {req_model!r}, expected {self._expected_model!r}"
            )
        t0 = time.monotonic()
        resp = await self._inner_fn(**kwargs)
        dt = time.monotonic() - t0

        pt, ct, cached, src = _extract_usage_dict(resp)
        if src == "missing" and self._tokenizer is not None:
            # Offline tokenizer estimate fallback (explicitly labeled)
            prompt_text = kwargs.get("prompt")
            if isinstance(prompt_text, str):
                pt = len(self._tokenizer.encode(prompt_text, add_special_tokens=False))
                choices = getattr(resp, "choices", None) or []
                comp_text = (getattr(choices[0], "text", "") or "") if choices else ""
                ct = len(self._tokenizer.encode(comp_text, add_special_tokens=False))
                src = "offline_estimate"

        self._records.append(
            {
                "role": self._role,
                "model": req_model,
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "cached_tokens": cached,
                "count_source": src,
                "latency_s": round(dt, 6),
            }
        )
        return resp


class TelemetryClientProxy:
    """Transparent async proxy around AsyncOpenAI recording per-request tokens & latency."""

    def __init__(
        self,
        inner: Any,
        *,
        role: str,
        expected_model: Optional[str] = None,
        tokenizer: Any = None,
    ) -> None:
        self._inner = inner
        self.role = role
        self.expected_model = expected_model
        self.records: list[dict[str, Any]] = []
        if hasattr(inner, "completions"):
            self.completions = _TelemetryCompletionsProxy(
                inner.completions.create, role, expected_model, self.records, tokenizer=tokenizer
            )
        if hasattr(inner, "chat") and hasattr(inner.chat, "completions"):
            self.chat = type(
                "_ChatNS",
                (),
                {
                    "completions": _TelemetryCompletionsProxy(
                        inner.chat.completions.create, role, expected_model, self.records, tokenizer=tokenizer
                    )
                },
            )()


def summarize_classroom_telemetry(
    *,
    teacher_records: Sequence[Mapping[str, Any]],
    student_records: Sequence[Mapping[str, Any]],
    judge_records: Sequence[Mapping[str, Any]],
    transcript: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Aggregate per-classroom token counts (prompt/completion/visible/thinking/cached) & latencies."""

    def _agg_role(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        prompts = [int(r["prompt_tokens"]) for r in recs if isinstance(r.get("prompt_tokens"), int)]
        comps = [int(r["completion_tokens"]) for r in recs if isinstance(r.get("completion_tokens"), int)]
        cached = [int(r["cached_tokens"]) for r in recs if isinstance(r.get("cached_tokens"), int)]
        lats = [float(r["latency_s"]) for r in recs if isinstance(r.get("latency_s"), (int, float))]
        sources = {"native": 0, "offline_estimate": 0, "missing": 0}
        for r in recs:
            s = str(r.get("count_source", "missing"))
            sources[s] = sources.get(s, 0) + 1
        return {
            "n_requests": len(recs),
            "prompt_tokens_sum": sum(prompts) if prompts else None,
            "completion_tokens_sum": sum(comps) if comps else None,
            "cached_tokens_sum": sum(cached) if cached else None,
            "latency_s_sum": round(sum(lats), 6) if lats else None,
            "count_sources": sources,
        }

    # Split visible vs thinking tokens across teacher turns via tokenizer (offline_estimate)
    vis_tok = 0
    think_tok = 0
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        sp = split_teacher_thinking_and_visible(
            str(m.get("content") or ""), assume_thinking=assume_thinking
        )
        t_txt = str(sp.get("thinking") or "")
        v_txt = str(sp.get("visible_clean") or "")
        if tokenizer is not None:
            think_tok += len(tokenizer.encode(t_txt, add_special_tokens=False)) if t_txt else 0
            vis_tok += len(tokenizer.encode(v_txt, add_special_tokens=False)) if v_txt else 0

    t_agg = _agg_role(teacher_records)
    s_agg = _agg_role(student_records)
    j_agg = _agg_role(judge_records)
    return {
        "teacher": t_agg,
        "student": s_agg,
        "judge": j_agg,
        "teacher_visible_tokens": vis_tok,
        "teacher_thinking_tokens": think_tok,
        "teacher_vis_think_source": "offline_estimate" if tokenizer is not None else "missing",
    }


def check_student_view_isolation(
    transcript: Sequence[Mapping[str, Any]],
    *,
    arm_id: str,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Verify no private tags (<think>, <cs_bsp_memory>, [Spine], [State], etc.) leak to student.

    Inspects BOTH raw visible text (after </think>, before sanitization) and sanitized visible_clean
    so that any model-emitted private tag leak in the visible channel is caught immediately.
    """
    leaks: list[dict[str, Any]] = []
    for idx, m in enumerate(transcript):
        if m.get("role") != "assistant":
            continue
        raw_content = str(m.get("content") or "")
        sp = split_teacher_thinking_and_visible(raw_content, assume_thinking=assume_thinking)
        raw_visible = raw_content.split("</think>", 1)[1] if "</think>" in raw_content else ""
        for chan, txt in (("visible_raw", raw_visible), ("visible_clean", str(sp.get("visible_clean") or ""))):
            if not txt:
                continue
            try:
                assert_no_private_tags(txt, context=f"{arm_id}_turn_{idx}_{chan}")
            except AssertionError as exc:
                leaks.append({"turn_idx": idx, "channel": chan, "error": str(exc)})
    return {
        "arm_id": arm_id,
        "isolated_ok": len(leaks) == 0,
        "leak_count": len(leaks),
        "leaks": leaks,
    }


async def run_t076_dialogue_with_telemetry(
    *,
    spec: T070ArmSpec,
    problem_id: str,
    rollout_idx: int,
    problem: str,
    gold_answer: str,
    tutor_client: Any,
    tutor_model: str,
    student_client: Any,
    student_model: str,
    grader: Any,
    tokenizer: Any,
    weight_sha256: str,
    template_sha256: str,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    run_version: str = T076_RUN_VERSION,
) -> dict[str, Any]:
    """Run one T-076 dialogue via T-070's verified rollout + per-request telemetry & cache binding."""
    expected_tutor_model = T076_SERVED_MODEL_NAMES[spec.model_key]
    if tutor_model != expected_tutor_model:
        raise RuntimeError(
            f"HARD STOP: Arm {spec.arm_id} ({spec.model_key}) routed to wrong tutor model "
            f"{tutor_model!r}; expected {expected_tutor_model!r}"
        )

    t_proxy = TelemetryClientProxy(
        tutor_client, role="teacher", expected_model=expected_tutor_model, tokenizer=tokenizer
    )
    s_proxy = TelemetryClientProxy(
        student_client, role="student", expected_model=student_model, tokenizer=None
    )

    roll = await rollout_t070_dialogue(
        spec=spec,
        problem=problem,
        gold_answer=gold_answer,
        tutor_client=t_proxy,
        tutor_model=tutor_model,
        student_client=s_proxy,
        student_model=student_model,
        grader=grader,
        tokenizer=tokenizer,
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
    )

    transcript = list(roll.get("transcript") or [])
    iso = check_student_view_isolation(
        transcript, arm_id=spec.arm_id, assume_thinking=bool(roll.get("assume_thinking", True))
    )
    if not iso["isolated_ok"]:
        raise AssertionError(f"HARD STOP: Private state leaked to student in {spec.arm_id}: {iso['leaks']}")

    digest = compute_conversation_digest(transcript)
    binding = build_cache_binding(
        spec=spec,
        problem_id=problem_id,
        rollout_idx=rollout_idx,
        weight_sha256=weight_sha256,
        template_sha256=template_sha256,
        run_version=run_version,
        conversation_digest=digest,
    )
    telemetry = summarize_classroom_telemetry(
        teacher_records=t_proxy.records,
        student_records=s_proxy.records,
        judge_records=[],
        transcript=transcript,
        tokenizer=tokenizer,
        assume_thinking=bool(roll.get("assume_thinking", True)),
    )

    return {
        **roll,
        "arm_id": spec.arm_id,
        "model_key": spec.model_key,
        "interleave_group": spec.interleave_group,
        "problem_id": str(problem_id),
        "rollout_idx": int(rollout_idx),
        "cache_binding": binding,
        "telemetry": telemetry,
        "student_view_isolation": iso,
    }
