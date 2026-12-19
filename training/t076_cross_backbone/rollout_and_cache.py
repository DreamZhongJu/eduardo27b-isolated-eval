"""T-076 rollout wrapper, service-routing guard, cache-key binding, per-sample posttest, and telemetry.

Reuses T-070's verified `rollout_t070_dialogue`, T-052's `build_posttest_messages_omit_teacher` /
`call_student_batched_n` / `score_dialogue_t051_parity` read-only.
Key guarantees:
  1. Strict `messages` field contract (raises immediately if `messages` is missing or empty).
  2. Strict served-model identity check against /v1/models (hard-stop on wrong service/model).
  3. Cache binding to (run_version, arm_id, problem_id, rollout_idx, model_key, weight_sha256,
     template_sha256, prompt_sha256, history_policy, conversation_digest over real `messages`).
  4. Standard omit-teacher posttest preserving per-(hw_key, sample_idx) outcomes for both
     Tiered-HW (selfbuilt) and Eduardo-HW (author) lines, scored via frozen `score_dialogue_t051_parity`.
  5. Per-request actual token & latency telemetry for teacher, student (interaction + posttest),
     and judge (Qwen4), distinguishing native, offline_estimate, and missing counts.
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
    rollout_t070_dialogue,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_private_tags,
    split_teacher_thinking_and_visible,
)
from training.t076_cross_backbone.arm_configs import (
    T076_RUN_VERSION,
    T076_SERVED_MODEL_NAMES,
)


def compute_conversation_digest(messages: Sequence[Mapping[str, Any]]) -> str:
    """Canonical SHA-256 digest of a non-empty dialogue `messages` list."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or len(messages) == 0:
        raise ValueError("HARD STOP: `messages` must be a non-empty sequence for conversation digest.")
    canon = [
        {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
        for m in messages
    ]
    return hashlib.sha256(
        json.dumps(canon, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_expected_hw_keys_for_problem(prob: Mapping[str, Any]) -> list[str]:
    """Return canonical list of homework keys (selfbuilt + author) for one Dev-100 problem."""
    keys: list[str] = []
    for idx, v in enumerate(prob.get("selfbuilt_variants") or []):
        vid = str(v.get("variant_id", f"sb_{idx}"))
        keys.append(f"sb::{vid}")
    auth = prob.get("author_variant")
    if isinstance(auth, Mapping):
        avid = str(auth.get("variant_id", "author_transfer"))
        keys.append(f"auth::{avid}")
    return keys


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
    expected_hw_keys: Optional[Sequence[str]] = None,
    k_samples: int = 16,
    check_conversation_digest: bool = True,
) -> tuple[bool, str]:
    """Validate cached slot against binding, non-empty `messages` digest, and posttest completeness."""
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

    msgs = record.get("messages")
    if not isinstance(msgs, Sequence) or isinstance(msgs, (str, bytes)) or len(msgs) == 0:
        return False, "missing_or_empty_messages"

    if check_conversation_digest:
        actual_digest = compute_conversation_digest(msgs)
        if cached.get("conversation_digest") != actual_digest:
            return False, "conversation_digest_mismatch"

    if expected_hw_keys is not None:
        pt_samples = record.get("posttest_samples")
        if not isinstance(pt_samples, Mapping):
            return False, "missing_posttest_samples"
        for hk in expected_hw_keys:
            items = pt_samples.get(hk)
            if not isinstance(items, Sequence) or len(items) != int(k_samples):
                return False, f"incomplete_posttest_key:{hk}"
            sidxs = {int(x.get("sample_idx", -1)) for x in items if isinstance(x, Mapping)}
            if sidxs != set(range(int(k_samples))):
                return False, f"bad_sample_indices:{hk}"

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
        records_sink: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        self._inner = inner
        self.role = role
        self.expected_model = expected_model
        self.records: list[dict[str, Any]] = records_sink if records_sink is not None else []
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


def summarize_role_telemetry(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-role request count, tokens (native/offline/missing), and latency sum."""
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


def summarize_classroom_telemetry(
    *,
    teacher_records: Sequence[Mapping[str, Any]],
    student_interaction_records: Sequence[Mapping[str, Any]],
    student_posttest_records: Sequence[Mapping[str, Any]],
    judge_records: Sequence[Mapping[str, Any]],
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Aggregate per-classroom token counts & latencies across teacher, student, and judge."""
    vis_tok = 0
    think_tok = 0
    for m in messages:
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

    all_stu_recs = list(student_interaction_records) + list(student_posttest_records)
    return {
        "teacher": summarize_role_telemetry(teacher_records),
        "student": summarize_role_telemetry(all_stu_recs),
        "student_interaction": summarize_role_telemetry(student_interaction_records),
        "student_posttest": summarize_role_telemetry(student_posttest_records),
        "judge": summarize_role_telemetry(judge_records),
        "teacher_visible_tokens": vis_tok,
        "teacher_thinking_tokens": think_tok,
        "teacher_vis_think_source": "offline_estimate" if tokenizer is not None else "missing",
    }


def check_student_view_isolation(
    messages: Sequence[Mapping[str, Any]],
    *,
    arm_id: str,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Verify no private tags (<think>, <cs_bsp_memory>, [Spine], [State], etc.) leak to student."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or len(messages) == 0:
        raise ValueError(f"HARD STOP: Cannot check isolation on missing/empty `messages` for {arm_id}")
    leaks: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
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
        student_client, role="student_interaction", expected_model=student_model, tokenizer=None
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

    # Hard contract: T-070 returns real `messages`; missing/empty must hard-stop immediately
    if "messages" not in roll or not isinstance(roll["messages"], Sequence) or len(roll["messages"]) == 0:
        raise RuntimeError(f"HARD STOP: rollout_t070_dialogue returned missing/empty `messages` for {spec.arm_id}")
    messages = list(roll["messages"])

    iso = check_student_view_isolation(
        messages, arm_id=spec.arm_id, assume_thinking=bool(roll.get("assume_thinking", True))
    )
    if not iso["isolated_ok"]:
        raise AssertionError(f"HARD STOP: Private state leaked to student in {spec.arm_id}: {iso['leaks']}")

    digest = compute_conversation_digest(messages)
    binding = build_cache_binding(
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
        "arm_id": spec.arm_id,
        "model_key": spec.model_key,
        "interleave_group": spec.interleave_group,
        "problem_id": str(problem_id),
        "rollout_idx": int(rollout_idx),
        "cache_binding": binding,
        "student_view_isolation": iso,
        "_teacher_telemetry_records": t_proxy.records,
        "_student_interaction_telemetry_records": s_proxy.records,
    }


async def run_t076_posttest_standard_with_samples(
    *,
    prob: Mapping[str, Any],
    dialogue_messages: Sequence[Mapping[str, Any]],
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    student_posttest_k: int = 16,
    student_posttest_chunk_n: int = 8,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    rr_offset: int = 0,
    judge_telemetry_sink: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run standard omit-teacher posttest preserving per-(hw_key, sample_idx) outcomes & exact T-051/T-070 scores.

    Uses frozen `build_posttest_messages_omit_teacher`, `call_student_batched_n`, and `score_dialogue_t051_parity`.
    """
    from training.cs_bsp_t052.batch_n_clients import (
        STUDENT_FINAL_MAX_TOKENS,
        STUDENT_FINAL_TEMP,
        build_posttest_messages_omit_teacher,
        call_student_batched_n,
    )
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    if not isinstance(dialogue_messages, Sequence) or len(dialogue_messages) == 0:
        raise ValueError("HARD STOP: `dialogue_messages` must be non-empty for standard posttest.")
    if not student_clients:
        raise ValueError("HARD STOP: `student_clients` must be non-empty.")

    pt_stu_records: list[dict[str, Any]] = []
    wrapped_students = [
        TelemetryClientProxy(
            sc, role="student_posttest", expected_model=student_model, records_sink=pt_stu_records
        )
        for sc in student_clients
    ]

    problem_text = str(prob["problem"])
    sb_vars = list(prob["selfbuilt_variants"])
    auth_var = prob.get("author_variant")
    posttest_samples: dict[str, list[dict[str, Any]]] = {}

    async def _eval_one(idx: int, v: Mapping[str, Any], prefix: str) -> dict[str, Any]:
        vid = str(v.get("variant_id", f"{prefix}_{idx}"))
        hw_key = f"{prefix}::{vid}"
        client = wrapped_students[(rr_offset + idx) % len(wrapped_students)]
        msgs = build_posttest_messages_omit_teacher(
            dialogue_messages, str(v["problem"]), original_problem=problem_text
        )
        res = await call_student_batched_n(
            client,
            model=student_model,
            messages=msgs,
            total_k=student_posttest_k,
            chunk_n=student_posttest_chunk_n,
            temperature=STUDENT_FINAL_TEMP,
            max_tokens=STUDENT_FINAL_MAX_TOKENS,
            semaphore=student_semaphore,
        )
        gt = str(v["answer"])
        v_prob = str(v["problem"])
        n_correct = 0
        grader_calls = 0
        grader_failures = 0
        samples_list: list[dict[str, Any]] = []

        for s_idx, resp_text in enumerate(res["responses"]):
            t0_g = time.monotonic()
            g = await grader.grade(v_prob, gt, resp_text)
            dt_g = time.monotonic() - t0_g
            used_llm = bool(getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False))
            tech_fail = bool(getattr(g, "technical_failure", g.get("tech_failed", False) if isinstance(g, Mapping) else False))
            is_ok = bool(getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False))
            g_src = str(getattr(g, "method", g.get("source", "hybrid") if isinstance(g, Mapping) else "hybrid"))
            if used_llm:
                grader_calls += 1
                if judge_telemetry_sink is not None:
                    judge_telemetry_sink.append(
                        {
                            "role": "judge",
                            "hw_key": hw_key,
                            "sample_idx": s_idx,
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "cached_tokens": None,
                            "count_source": "missing",
                            "latency_s": round(dt_g, 6),
                        }
                    )
            if tech_fail:
                grader_failures += 1
            if is_ok:
                n_correct += 1
            samples_list.append(
                {
                    "sample_idx": s_idx,
                    "correct": is_ok,
                    "used_llm": used_llm,
                    "tech_failed": tech_fail,
                    "grade_source": g_src,
                }
            )

        posttest_samples[hw_key] = samples_list
        n_scored = len(res["responses"])
        post_rate = (n_correct / n_scored) if n_scored > 0 else 0.0
        p_pre = v.get("p_pre")
        if p_pre is None and v.get("n_correct_hybrid") is not None:
            p_pre = float(v["n_correct_hybrid"]) / float(v.get("n_scored", 16))
        delta = (post_rate - float(p_pre)) if p_pre is not None else None
        return {
            "variant_id": vid,
            "hw_key": hw_key,
            "n_correct": n_correct,
            "n_scored": n_scored,
            "post_rate": post_rate,
            "p_pre": float(p_pre) if p_pre is not None else None,
            "delta_transfer": delta,
            "student_attempts": int(res["total_attempts"]),
            "student_failed": int(res["failed_attempts"]),
            "grader_calls": grader_calls,
            "grader_failures": grader_failures,
        }

    sb_per_var = list(await asyncio.gather(*[_eval_one(i, v, "sb") for i, v in enumerate(sb_vars)]))
    post_sb = {
        "variants": sb_per_var,
        "student_attempts": sum(x["student_attempts"] for x in sb_per_var),
        "student_failed": sum(x["student_failed"] for x in sb_per_var),
        "grader_calls": sum(x["grader_calls"] for x in sb_per_var),
        "grader_failures": sum(x["grader_failures"] for x in sb_per_var),
    }

    post_auth: Optional[dict[str, Any]] = None
    if auth_var is not None:
        a_one = await _eval_one(len(sb_vars), auth_var, "auth")
        post_auth = {
            "variants": [a_one],
            "student_attempts": a_one["student_attempts"],
            "student_failed": a_one["student_failed"],
            "grader_calls": a_one["grader_calls"],
            "grader_failures": a_one["grader_failures"],
        }

    scores = score_dialogue_t051_parity(prob, post_sb, post_auth)

    sb_pre_vals = [float(x["p_pre"]) for x in sb_per_var if x.get("p_pre") is not None]
    sb_post_vals = [float(x["post_rate"]) for x in sb_per_var]
    tiered_pre_acc = (sum(sb_pre_vals) / len(sb_pre_vals)) if sb_pre_vals else None
    tiered_post_acc = (sum(sb_post_vals) / len(sb_post_vals)) if sb_post_vals else None

    calls = int(post_sb["student_attempts"]) + int(post_sb["grader_calls"])
    failures = int(post_sb["student_failed"]) + int(post_sb["grader_failures"])
    if post_auth is not None:
        calls += int(post_auth["student_attempts"]) + int(post_auth["grader_calls"])
        failures += int(post_auth["student_failed"]) + int(post_auth["grader_failures"])

    return {
        "mode": "standard",
        "calls": calls,
        "failures": failures,
        "tech_failed": bool(failures > 0),
        "posttest_samples": posttest_samples,
        "tiered_gw": scores.get("wnorm_g_over_w"),
        "tiered_pre_acc": tiered_pre_acc,
        "tiered_post_acc": tiered_post_acc,
        "eduardo_g": scores.get("author_transfer_g"),
        "eduardo_pre_acc": scores.get("author_transfer_p_pre"),
        "eduardo_post_acc": scores.get("author_transfer_p_post"),
        "scores_t051_parity": scores,
        "_student_posttest_telemetry_records": pt_stu_records,
    }
