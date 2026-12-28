"""T-076 rollout wrapper, live per-request failure monitor, per-sample resume, and score integrity checks.

Reuses T-070's verified `rollout_t070_dialogue`, T-052's `build_posttest_messages_omit_teacher` /
`call_student_batched_n` / `score_dialogue_t051_parity` read-only.
Key guarantees (Rework 2):
  1. Strict `messages` field contract (hard-stop on missing/empty `messages`).
  2. Live per-request `LiveArmMonitor`: records every tutor/student/judge call/failure/retry
     immediately as it happens; halts dispatching across the group the instant any arm exceeds 1%.
  3. Technical failures NEVER become wrong answers: failed student generations or `tech_failed=True`
     grader outputs are marked `correct=None, tech_failed=True`, excluded from `n_scored`, and mark
     the line/slot `final_valid=False` with `None` score (never 15/16 fake score).
  4. Fine-grained key/sample resume: preserves valid dialogue `messages` and valid samples, retrying
     ONLY missing or `tech_failed` `(hw_key, sample_idx)` entries while preserving cumulative failure
     history (`history_calls`, `history_failures`, `history_retries`).
  5. Full cache integrity verification: validates binding, `messages` digest, `posttest_digest`
     (detects any flipped `correct` flag), AND recomputes frozen `score_dialogue_t051_parity`
     against cached `tiered_gw` / `eduardo_g` / pre & post accuracies (detects any tampered score).
"""
from __future__ import annotations

import asyncio
from decimal import Decimal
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
from training.t070_csbsp_supplement.stats import MAX_TECH_FAIL_RATE
from training.cs_bsp_t051.prompts_and_protocol import (
    assert_no_private_tags,
    split_teacher_thinking_and_visible,
)
from training.t076_cross_backbone.arm_configs import (
    T076_RUN_VERSION,
    T076_SERVED_MODEL_NAMES,
)


class AbortDueToFailRateError(RuntimeError):
    """Raised immediately before dispatching a new request once any arm exceeds 1% fail rate."""


DEFAULT_FAIL_RATE_POLICY = "t088_hybrid"


def exceeds_t088_runtime_limit(final_failures: int, calls: int, max_fail_rate: float = MAX_TECH_FAIL_RATE) -> bool:
    """T-088 runtime rule (Inbox #9): abort when final_failures > max(1, calls * 1%)."""
    rate_dec = Decimal(str(max_fail_rate))
    limit = max(Decimal(1), Decimal(int(calls)) * rate_dec)
    return Decimal(int(final_failures)) > limit


def exceeds_strict_rate_limit(final_failures: int, calls: int, max_fail_rate: float = MAX_TECH_FAIL_RATE) -> bool:
    """T-088 end-of-stage rule (Inbox #9): strict final_failures / calls <= 1%."""
    if int(calls) <= 0:
        return int(final_failures) > 0
    rate_dec = Decimal(str(max_fail_rate))
    return Decimal(int(final_failures)) > Decimal(int(calls)) * rate_dec


class LiveArmMonitor:
    """Per-arm cumulative tracker using T-088 stop-report rule (default per T-076 Inbox #9).

    - During run: abort immediately when an arm's `final_failures > max(1, calls * 1%)`.
    - End of stage: strict check `final_failures <= calls * 1%` (enforced by reconciliation).
    - Retried-and-succeeded transient errors are tracked in `rescued_retries` and `raw_attempt_failures`,
      NOT counted in `final_failures`.
    - All counters accumulate across resumes and are never reset to zero.
    """

    def __init__(self, arms: Sequence[str], max_fail_rate: float = MAX_TECH_FAIL_RATE) -> None:
        self.fail_rate_policy = DEFAULT_FAIL_RATE_POLICY
        self.max_fail_rate = float(max_fail_rate)
        self.calls: dict[str, int] = {str(a): 0 for a in arms}
        self.final_failures: dict[str, int] = {str(a): 0 for a in arms}
        self.raw_attempt_failures: dict[str, int] = {str(a): 0 for a in arms}
        self.rescued_retries: dict[str, int] = {str(a): 0 for a in arms}
        self.retries: dict[str, int] = {str(a): 0 for a in arms}
        self.abort_event = asyncio.Event()
        self.abort_reason: Optional[str] = None

    def _check_runtime_trigger(self, arm_id: str) -> None:
        c = self.calls[arm_id]
        ff = self.final_failures[arm_id]
        if exceeds_t088_runtime_limit(ff, c, self.max_fail_rate) and not self.abort_event.is_set():
            limit = max(Decimal(1), Decimal(c) * Decimal(str(self.max_fail_rate)))
            self.abort_reason = (
                f"HARD STOP: Arm {arm_id} exceeded T-088 runtime limit "
                f"final_failures={ff} > max(1, {c}*{self.max_fail_rate})={limit}"
            )
            self.abort_event.set()

    def seed_history(
        self,
        arm_id: str,
        *,
        calls: int = 0,
        final_failures: Optional[int] = None,
        failures: Optional[int] = None,
        raw_attempt_failures: int = 0,
        rescued_retries: int = 0,
        retries: int = 0,
    ) -> None:
        a = str(arm_id)
        ff = int(final_failures if final_failures is not None else (failures or 0))
        rf = max(int(raw_attempt_failures), ff)
        self.calls[a] = self.calls.get(a, 0) + int(calls)
        self.final_failures[a] = self.final_failures.get(a, 0) + ff
        self.raw_attempt_failures[a] = self.raw_attempt_failures.get(a, 0) + rf
        self.rescued_retries[a] = self.rescued_retries.get(a, 0) + int(rescued_retries)
        self.retries[a] = self.retries.get(a, 0) + int(retries)
        self._check_runtime_trigger(a)

    def check_not_aborted(self) -> None:
        if self.abort_event.is_set():
            raise AbortDueToFailRateError(self.abort_reason or "aborted due to T-088 fail rate limit")

    def record(
        self,
        arm_id: str,
        *,
        calls: int = 0,
        final_failures: Optional[int] = None,
        failures: Optional[int] = None,
        raw_failures: Optional[int] = None,
        rescued_retries: int = 0,
        retries: int = 0,
    ) -> None:
        a = str(arm_id)
        ff = int(final_failures if final_failures is not None else (failures or 0))
        rf = ff if raw_failures is None else int(raw_failures)
        self.calls[a] = self.calls.get(a, 0) + int(calls)
        self.final_failures[a] = self.final_failures.get(a, 0) + ff
        self.raw_attempt_failures[a] = self.raw_attempt_failures.get(a, 0) + rf
        self.rescued_retries[a] = self.rescued_retries.get(a, 0) + int(rescued_retries)
        self.retries[a] = self.retries.get(a, 0) + int(retries)
        self._check_runtime_trigger(a)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for a in sorted(self.calls.keys()):
            c = self.calls[a]
            ff = self.final_failures[a]
            rate = (ff / c) if c > 0 else 0.0
            rt_limit = float(max(Decimal(1), Decimal(c) * Decimal(str(self.max_fail_rate))))
            out[a] = {
                "fail_rate_policy": self.fail_rate_policy,
                "calls": c,
                "failures": ff,
                "final_failures": ff,
                "raw_attempt_failures": self.raw_attempt_failures.get(a, 0),
                "rescued_retries": self.rescued_retries.get(a, 0),
                "retries": self.retries.get(a, 0),
                "fail_rate": round(rate, 6),
                "runtime_limit": rt_limit,
                "exceeds_runtime_limit": exceeds_t088_runtime_limit(ff, c, self.max_fail_rate),
                "exceeds_1pct_limit": exceeds_strict_rate_limit(ff, c, self.max_fail_rate),
            }
        return out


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


def compute_posttest_digest(posttest_samples: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """Canonical SHA-256 digest over all posttest homework keys and per-sample grading outcomes."""
    canon: dict[str, list[dict[str, Any]]] = {}
    for hk in sorted(posttest_samples.keys()):
        items = sorted(posttest_samples[hk], key=lambda x: int(x.get("sample_idx", -1)))
        canon[str(hk)] = [
            {
                "sample_idx": int(x.get("sample_idx", -1)),
                "correct": (bool(x["correct"]) if isinstance(x.get("correct"), bool) else None),
                "tech_failed": bool(x.get("tech_failed", False)),
                "used_llm": bool(x.get("used_llm", False)),
                "grade_source": str(x.get("grade_source", "")),
            }
            for x in items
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
    posttest_digest: str = "",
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
    """Compute exact T-051/T-070 scores from per-sample records, excluding any tech_failed samples.

    If ANY sample in a line is missing or `tech_failed=True` (or `correct is None`), that line is
    marked invalid and its score is `None` (never treats technical failure as wrong / 0).
    """
    from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity

    sb_vars = list(prob.get("selfbuilt_variants") or [])
    auth_var = prob.get("author_variant")

    def _build_var_entry(idx: int, v: Mapping[str, Any], prefix: str) -> tuple[dict[str, Any], bool, int]:
        vid = str(v.get("variant_id", f"{prefix}_{idx}"))
        hw_key = f"{prefix}::{vid}"
        items = list(posttest_samples.get(hw_key) or [])
        by_sidx: dict[int, Mapping[str, Any]] = {}
        for x in items:
            if isinstance(x, Mapping):
                by_sidx[int(x.get("sample_idx", -1))] = x

        valid_correct = 0
        valid_scored = 0
        missing_or_failed = 0
        for s_idx in range(int(k_samples)):
            item = by_sidx.get(s_idx)
            if (
                item is None
                or bool(item.get("tech_failed", False))
                or not isinstance(item.get("correct"), bool)
            ):
                missing_or_failed += 1
            else:
                valid_scored += 1
                if item["correct"] is True:
                    valid_correct += 1

        var_complete = (missing_or_failed == 0 and valid_scored == int(k_samples))
        p_pre = v.get("p_pre")
        if p_pre is None and v.get("n_correct_hybrid") is not None:
            p_pre = float(v["n_correct_hybrid"]) / float(v.get("n_scored", k_samples))
        post_rate = (valid_correct / valid_scored) if (var_complete and valid_scored > 0) else None
        return (
            {
                "variant_id": vid,
                "hw_key": hw_key,
                "n_correct": valid_correct,
                "n_scored": valid_scored if var_complete else 0,
                "post_rate": post_rate,
                "p_pre": float(p_pre) if p_pre is not None else None,
            },
            var_complete,
            missing_or_failed,
        )

    sb_entries: list[dict[str, Any]] = []
    sb_all_complete = True
    total_missing_or_failed = 0
    for i, v in enumerate(sb_vars):
        ent, ok, miss = _build_var_entry(i, v, "sb")
        sb_entries.append(ent)
        if not ok:
            sb_all_complete = False
        total_missing_or_failed += miss

    auth_entry: Optional[dict[str, Any]] = None
    auth_complete = True
    if auth_var is not None:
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
        "eduardo_g": (float(scores["author_transfer_g"]) if (auth_complete and scores.get("author_transfer_g") is not None) else None),
        "eduardo_pre_acc": scores.get("author_transfer_p_pre"),
        "eduardo_post_acc": (scores.get("author_transfer_p_post") if auth_complete else None),
        "scores_t051_parity": scores if (sb_all_complete and auth_complete) else None,
    }


def validate_cached_slot(
    record: Mapping[str, Any],
    expected_binding: Mapping[str, Any],
    *,
    prob: Optional[Mapping[str, Any]] = None,
    expected_hw_keys: Optional[Sequence[str]] = None,
    k_samples: int = 16,
    check_conversation_digest: bool = True,
) -> tuple[bool, str, bool]:
    """Validate cached slot; returns (is_fully_reusable, reason, has_reusable_dialogue).

    - Rejects any tampering of `messages`, `posttest_samples` (e.g., flipping a `correct` bit),
      or cached scores (`tiered_gw`, `eduardo_g`, pre/post accuracies).
    - If dialogue `messages` is valid & matches digest, returns `has_reusable_dialogue=True` even
      when posttest is incomplete/failed so resume can keep the original dialogue and valid samples.
    """
    cached = record.get("cache_binding")
    if not isinstance(cached, Mapping):
        return False, "missing_cache_binding", False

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
            return False, f"binding_mismatch:{field}", False

    msgs = record.get("messages")
    if not isinstance(msgs, Sequence) or isinstance(msgs, (str, bytes)) or len(msgs) == 0:
        return False, "missing_or_empty_messages", False

    if check_conversation_digest:
        actual_digest = compute_conversation_digest(msgs)
        if cached.get("conversation_digest") != actual_digest:
            return False, "conversation_digest_mismatch", False

    # Dialogue itself is valid & untampered if not dialogue-failed
    dialogue_valid = not bool(record.get("dialogue_tech_failed", False))

    pt_samples = record.get("posttest_samples")
    # Verify posttest_digest FIRST even for incomplete (final_valid=False) records:
    # any tampering of a saved sample MUST reject the whole slot (never enter partial_resumable).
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

    # Recompute scores from posttest_samples and verify exact match against cached scores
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


def verify_served_model_identity(
    api_base: str,
    expected_served_model: str,
    *,
    timeout_s: float = 10.0,
    models_response_override: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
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
        monitor: Optional[LiveArmMonitor] = None,
        arm_id: Optional[str] = None,
        report_to_monitor: bool = False,
    ) -> None:
        self._inner_fn = inner_fn
        self._role = role
        self._expected_model = expected_model
        self._records = records
        self._tokenizer = tokenizer
        self._monitor = monitor
        self._arm_id = arm_id
        self._report_to_monitor = report_to_monitor
        self.calls_count = 0
        self.exception_failures = 0

    async def create(self, **kwargs: Any) -> Any:
        if self._monitor is not None:
            self._monitor.check_not_aborted()
        req_model = str(kwargs.get("model", ""))
        if self._expected_model and req_model != self._expected_model:
            raise RuntimeError(
                f"HARD STOP: Wrong model requested on {self._role} client: "
                f"got {req_model!r}, expected {self._expected_model!r}"
            )
        t0 = time.monotonic()
        try:
            resp = await self._inner_fn(**kwargs)
        except Exception:
            n_req = int(kwargs.get("n", 1))
            self.calls_count += n_req
            self.exception_failures += n_req
            if self._monitor is not None and self._arm_id and self._report_to_monitor:
                self._monitor.record(self._arm_id, calls=n_req, raw_failures=n_req)
            raise
        dt = time.monotonic() - t0

        n_req = int(kwargs.get("n", 1))
        self.calls_count += n_req
        if self._monitor is not None and self._arm_id and self._report_to_monitor:
            self._monitor.record(self._arm_id, calls=n_req, failures=0)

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
    """Transparent async proxy recording per-request tokens, latency, and live fail-rate monitoring."""

    def __init__(
        self,
        inner: Any,
        *,
        role: str,
        expected_model: Optional[str] = None,
        tokenizer: Any = None,
        records_sink: Optional[list[dict[str, Any]]] = None,
        monitor: Optional[LiveArmMonitor] = None,
        arm_id: Optional[str] = None,
        report_to_monitor: bool = False,
    ) -> None:
        self._inner = inner
        self.role = role
        self.expected_model = expected_model
        self.records: list[dict[str, Any]] = records_sink if records_sink is not None else []
        if hasattr(inner, "completions"):
            self.completions = _TelemetryCompletionsProxy(
                inner.completions.create,
                role,
                expected_model,
                self.records,
                tokenizer=tokenizer,
                monitor=monitor,
                arm_id=arm_id,
                report_to_monitor=report_to_monitor,
            )
        if hasattr(inner, "chat") and hasattr(inner.chat, "completions"):
            self.chat = type(
                "_ChatNS",
                (),
                {
                    "completions": _TelemetryCompletionsProxy(
                        inner.chat.completions.create,
                        role,
                        expected_model,
                        self.records,
                        tokenizer=tokenizer,
                        monitor=monitor,
                        arm_id=arm_id,
                        report_to_monitor=report_to_monitor,
                    )
                },
            )()

    def proxy_calls(self) -> int:
        total = 0
        if hasattr(self, "completions"):
            total += int(getattr(self.completions, "calls_count", 0))
        if hasattr(self, "chat") and hasattr(self.chat, "completions"):
            total += int(getattr(self.chat.completions, "calls_count", 0))
        return total

    def proxy_exception_failures(self) -> int:
        total = 0
        if hasattr(self, "completions"):
            total += int(getattr(self.completions, "exception_failures", 0))
        if hasattr(self, "chat") and hasattr(self.chat, "completions"):
            total += int(getattr(self.chat.completions, "exception_failures", 0))
        return total


def summarize_role_telemetry(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or len(messages) == 0:
        raise ValueError(f"HARD STOP: Cannot check isolation on missing/empty `messages` for {arm_id}")
    leaks: list[dict[str, Any]] = []
    raw_visible_leaks: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        raw_content = str(m.get("content") or "")
        sp = split_teacher_thinking_and_visible(raw_content, assume_thinking=assume_thinking)
        raw_visible = raw_content.split("</think>", 1)[1] if "</think>" in raw_content else ""
        if raw_visible:
            try:
                assert_no_private_tags(raw_visible, context=f"{arm_id}_turn_{idx}_visible_raw")
            except AssertionError as exc:
                raw_visible_leaks.append({"turn_idx": idx, "channel": "visible_raw", "error": str(exc)})
        vis_clean = str(sp.get("visible_clean") or "")
        if vis_clean:
            try:
                assert_no_private_tags(vis_clean, context=f"{arm_id}_turn_{idx}_visible_clean")
            except AssertionError as exc:
                leaks.append({"turn_idx": idx, "channel": "visible_clean", "error": str(exc)})
    return {
        "arm_id": arm_id,
        "isolated_ok": len(leaks) == 0,
        "leak_count": len(leaks),
        "leaks": leaks,
        "raw_visible_leak_count": len(raw_visible_leaks),
        "raw_visible_leaks": raw_visible_leaks,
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
    monitor: Optional[LiveArmMonitor] = None,
    run_version: str = T076_RUN_VERSION,
    is_final_attempt: bool = True,
) -> dict[str, Any]:
    """Run one T-076 dialogue via T-070's verified rollout + per-request monitoring & telemetry."""
    if monitor is not None:
        monitor.check_not_aborted()

    expected_tutor_model = T076_SERVED_MODEL_NAMES[spec.model_key]
    if tutor_model != expected_tutor_model:
        raise RuntimeError(
            f"HARD STOP: Arm {spec.arm_id} ({spec.model_key}) routed to wrong tutor model "
            f"{tutor_model!r}; expected {expected_tutor_model!r}"
        )

    t_proxy = TelemetryClientProxy(
        tutor_client,
        role="teacher",
        expected_model=expected_tutor_model,
        tokenizer=tokenizer,
        monitor=monitor,
        arm_id=spec.arm_id,
        report_to_monitor=True,
    )
    s_proxy = TelemetryClientProxy(
        student_client,
        role="student_interaction",
        expected_model=student_model,
        tokenizer=None,
        monitor=monitor,
        arm_id=spec.arm_id,
        report_to_monitor=True,
    )

    class _DialogueGraderProxy:
        """Wraps dialogue-phase grader so calls & technical failures hit LiveArmMonitor in real time."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.calls = 0
            self.failures = 0
            self.turn_outcomes: list[tuple[int, bool, bool]] = []  # (turn_num, correct, tech_failed)
            self._turn_counter = 0

        async def grade(self, prob_txt: str, gold_txt: str, pred_txt: str) -> Any:
            if monitor is not None:
                monitor.check_not_aborted()
            self._turn_counter += 1
            turn_num = self._turn_counter + 1  # matches T-070 s_idx + 2
            try:
                g = await self._inner.grade(prob_txt, gold_txt, pred_txt)
                used_llm = bool(
                    getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False)
                )
                tech_fail = bool(
                    getattr(g, "technical_failure", g.get("tech_failed", False) if isinstance(g, Mapping) else False)
                )
                is_ok = bool(
                    getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False)
                )
            except Exception:
                used_llm = True
                tech_fail = True
                is_ok = False
                g = {"correct": False, "used_llm": True, "tech_failed": True, "source": "dialogue_grader_exception"}

            c_inc = 1 if (used_llm or tech_fail) else 0
            f_inc = 1 if tech_fail else 0
            if c_inc or f_inc:
                self.calls += c_inc
                self.failures += f_inc
                if monitor is not None:
                    monitor.record(spec.arm_id, calls=c_inc, final_failures=f_inc)
            self.turn_outcomes.append((turn_num, (is_ok and not tech_fail), tech_fail))
            return g

    g_proxy = _DialogueGraderProxy(grader)

    roll = await rollout_t070_dialogue(
        spec=spec,
        problem=problem,
        gold_answer=gold_answer,
        tutor_client=t_proxy,
        tutor_model=tutor_model,
        student_client=s_proxy,
        student_model=student_model,
        grader=g_proxy,
        tokenizer=tokenizer,
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
    )

    if "messages" not in roll or not isinstance(roll["messages"], Sequence) or len(roll["messages"]) == 0:
        raise RuntimeError(f"HARD STOP: rollout_t070_dialogue returned missing/empty `messages` for {spec.arm_id}")
    messages = list(roll["messages"])

    iso = check_student_view_isolation(
        messages, arm_id=spec.arm_id, assume_thinking=bool(roll.get("assume_thinking", True))
    )
    if not iso["isolated_ok"]:
        raise AssertionError(f"HARD STOP: Private state leaked to student in {spec.arm_id}: {iso['leaks']}")

    # Exact call/failure parity with T-070 & LiveArmMonitor (includes teacher_empty tech_failed)
    dialogue_tech_fail = bool(roll.get("tech_failed", False))
    exact_calls = max(
        int(roll.get("tutor_turns", 0)) + int(roll.get("student_turns", 0)),
        t_proxy.proxy_calls() + s_proxy.proxy_calls(),
    ) + g_proxy.calls
    exact_failures = int(dialogue_tech_fail) + g_proxy.failures
    proxy_exc_failures = t_proxy.proxy_exception_failures() + s_proxy.proxy_exception_failures()
    non_exc_dialogue_fail = dialogue_tech_fail and (
        roll.get("finish_reason") == "teacher_empty" or proxy_exc_failures == 0
    )
    if monitor is not None:
        if dialogue_tech_fail:
            if is_final_attempt:
                monitor.record(
                    spec.arm_id,
                    calls=0,
                    final_failures=1,
                    raw_failures=(1 if non_exc_dialogue_fail else 0),
                )
            elif non_exc_dialogue_fail:
                monitor.record(spec.arm_id, calls=0, raw_failures=1)
        elif proxy_exc_failures > 0:
            # Transient proxy exception occurred inside call_openai_with_retries but dialogue succeeded
            monitor.record(spec.arm_id, calls=0, rescued_retries=proxy_exc_failures)
    # If any dialogue grader turn had a technical failure before a confirmed solve, mark ever_solved/solved_turn missing (None)
    failed_turns = [t for t, _ok, tf in g_proxy.turn_outcomes if tf]
    first_valid_solve = next((t for t, ok, tf in g_proxy.turn_outcomes if ok and not tf), None)
    ever_solved_out: Optional[bool] = bool(roll.get("ever_solved", False))
    solved_turn_out: Optional[int] = roll.get("solved_turn")
    if failed_turns:
        first_fail = min(failed_turns)
        if first_valid_solve is not None and first_valid_solve < first_fail:
            ever_solved_out = True
            solved_turn_out = first_valid_solve
        else:
            ever_solved_out = None
            solved_turn_out = None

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
        "calls": exact_calls,
        "failures": (exact_failures if is_final_attempt else g_proxy.failures),
        "raw_attempt_failures": proxy_exc_failures + int(non_exc_dialogue_fail) + g_proxy.failures,
        "rescued_retries": (proxy_exc_failures if (not dialogue_tech_fail and proxy_exc_failures > 0) else 0),
        "ever_solved": ever_solved_out,
        "solved_turn": solved_turn_out,
        "dialogue_grader_tech_failed": bool(failed_turns),
        "dialogue_grader_failed_turns": failed_turns,
        "dialogue_tech_failed": bool(roll.get("tech_failed", False)),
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
    arm_id: str = "",
    student_posttest_k: int = 16,
    student_posttest_chunk_n: int = 8,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    rr_offset: int = 0,
    existing_posttest_samples: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
    max_sample_retries: int = 2,
    monitor: Optional[LiveArmMonitor] = None,
    judge_telemetry_sink: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Run standard omit-teacher posttest with per-key/per-sample resume, live fail-rate monitoring,
    and strict exclusion of technical failures from scores.
    """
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

    async def _eval_one(idx: int, v: Mapping[str, Any], prefix: str) -> dict[str, int]:
        vid = str(v.get("variant_id", f"{prefix}_{idx}"))
        hw_key = f"{prefix}::{vid}"
        client = wrapped_students[(rr_offset + idx) % len(wrapped_students)]
        msgs = build_posttest_messages_omit_teacher(
            dialogue_messages, str(v["problem"]), original_problem=problem_text
        )
        gt = str(v["answer"])
        v_prob = str(v["problem"])

        # Preserve already-valid samples from prior partial/failed run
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
        var_raw_failures = 0
        var_final_failures = 0
        var_rescued = 0
        var_retries = 0
        prev_failed_sidxs: set[int] = set()

        for attempt in range(int(max_sample_retries) + 1):
            is_last_att = (attempt == int(max_sample_retries))
            if not missing_sidxs:
                break
            if monitor is not None:
                monitor.check_not_aborted()

            if attempt > 0:
                var_retries += len(missing_sidxs)
                if monitor is not None and arm_id:
                    monitor.record(arm_id, retries=len(missing_sidxs))

            n_need = len(missing_sidxs)
            res = await call_student_batched_n(
                client,
                model=student_model,
                messages=msgs,
                total_k=n_need,
                chunk_n=min(int(student_posttest_chunk_n), n_need),
                temperature=STUDENT_FINAL_TEMP,
                max_tokens=STUDENT_FINAL_MAX_TOKENS,
                semaphore=student_semaphore,
            )
            var_calls += int(res["total_attempts"])
            var_raw_failures += int(res["failed_attempts"])

            responses = list(res["responses"])
            next_missing: list[int] = []
            for pos, s_idx in enumerate(missing_sidxs):
                if pos >= len(responses) or responses[pos] is None:
                    # Student generation failed for this sample -> mark tech_failed, NEVER mark wrong
                    prev_failed_sidxs.add(s_idx)
                    if is_last_att:
                        var_final_failures += 1
                        if monitor is not None and arm_id:
                            monitor.record(arm_id, calls=0, final_failures=1, raw_failures=0)
                    sample_map[s_idx] = {
                        "sample_idx": s_idx,
                        "correct": None,
                        "used_llm": False,
                        "tech_failed": True,
                        "grade_source": "student_failed",
                    }
                    next_missing.append(s_idx)
                    continue

                if monitor is not None:
                    monitor.check_not_aborted()

                resp_text = str(responses[pos])
                t0_g = time.monotonic()
                try:
                    g = await grader.grade(v_prob, gt, resp_text)
                    dt_g = time.monotonic() - t0_g
                    used_llm = bool(getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False))
                    tech_fail = bool(getattr(g, "technical_failure", g.get("tech_failed", False) if isinstance(g, Mapping) else False))
                    is_ok = bool(getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False))
                    g_src = str(getattr(g, "source", None) or getattr(g, "method", None) or (g.get("source", "hybrid") if isinstance(g, Mapping) else "hybrid"))
                except Exception:
                    dt_g = time.monotonic() - t0_g
                    used_llm = True
                    tech_fail = True
                    is_ok = False
                    g_src = "grader_exception"

                if used_llm or tech_fail:
                    var_calls += 1
                    if tech_fail:
                        var_raw_failures += 1
                    if monitor is not None and arm_id:
                        if tech_fail:
                            monitor.record(
                                arm_id,
                                calls=1,
                                raw_failures=1,
                                final_failures=(1 if is_last_att else 0),
                            )
                        else:
                            monitor.record(arm_id, calls=1)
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
                    # Technical failure MUST NEVER be counted as wrong (correct=None, not False)
                    prev_failed_sidxs.add(s_idx)
                    if is_last_att:
                        var_final_failures += 1
                    sample_map[s_idx] = {
                        "sample_idx": s_idx,
                        "correct": None,
                        "used_llm": used_llm,
                        "tech_failed": True,
                        "grade_source": g_src,
                    }
                    next_missing.append(s_idx)
                else:
                    if s_idx in prev_failed_sidxs:
                        var_rescued += 1
                        prev_failed_sidxs.discard(s_idx)
                        if monitor is not None and arm_id:
                            monitor.record(arm_id, calls=0, rescued_retries=1)
                    sample_map[s_idx] = {
                        "sample_idx": s_idx,
                        "correct": is_ok,
                        "used_llm": used_llm,
                        "tech_failed": False,
                        "grade_source": g_src,
                    }

            missing_sidxs = next_missing

        posttest_samples[hw_key] = [sample_map[s] for s in sorted(sample_map.keys())]
        return {
            "calls": var_calls,
            "failures": var_final_failures,
            "final_failures": var_final_failures,
            "raw_attempt_failures": var_raw_failures,
            "rescued_retries": var_rescued,
            "retries": var_retries,
        }

    tasks = [_eval_one(i, v, "sb") for i, v in enumerate(sb_vars)]
    if auth_var is not None:
        tasks.append(_eval_one(len(sb_vars), auth_var, "auth"))
    var_stats = list(await asyncio.gather(*tasks))

    total_calls = sum(x["calls"] for x in var_stats)
    total_final_failures = sum(x["final_failures"] for x in var_stats)
    total_raw_failures = sum(x["raw_attempt_failures"] for x in var_stats)
    total_rescued = sum(x["rescued_retries"] for x in var_stats)
    total_retries = sum(x["retries"] for x in var_stats)

    scored = compute_scores_from_posttest_samples(prob, posttest_samples, k_samples=student_posttest_k)
    return {
        "mode": "standard",
        "calls": total_calls,
        "failures": total_final_failures,
        "final_failures": total_final_failures,
        "raw_attempt_failures": total_raw_failures,
        "rescued_retries": total_rescued,
        "retries": total_retries,
        "tech_failed": (not scored["all_posttest_complete"]),
        "posttest_samples": posttest_samples,
        "posttest_digest": compute_posttest_digest(posttest_samples),
        **scored,
        "_student_posttest_telemetry_records": pt_stu_records,
    }
