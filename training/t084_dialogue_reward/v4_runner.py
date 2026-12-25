"""T-084 v4 fixed-teacher single-variant runner directly calling unmodified EduardoRL@e8c89b7 + EduardoAgentLoop.

Rework 1 updates (per Inbox #14):
- Formal classroom rollout uses unmodified upstream EduardoAgentLoop + veRL v0.7.1 ToolAgentLoop
  and inherits eduardo/eduardo_interaction_config.yaml (keeping min_teacher_turns_before_eoc=3,
  overriding only student_model, student_api_base, student_concurrency, matching T-017 stage2_pilot.py:188-201).
- Unrewarded turns (e.g. turn 11 when hitting max_user_turns/max_response_length) and finish_reason
  are recorded strictly in the sidecar with excluded_from_reward=True without mutating messages.
- Reward function keeps tokenizer=None (matching veRL 0.7.1 naive.py:67-73 and T-017).
- Collection entry strictly validates full group key (run_id, step, prompt_slot, source_id),
  within-group homogeneous problem/answer/variant/pretest metadata, and pre_solve_rate == pre_correct/pre_denom.
- student_failed / teacher_failed lessons keep their original online_score on disk and are flagged
  classroom_tech_failed=True so the entire group is excluded from N under tech_failed_groups.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import importlib
import importlib.util
import logging
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import yaml

from .v4_boundary import (
    BoundaryAsyncClient,
    CURRENT_LESSON_CTX,
    ChunkJudgeBarrier,
    RoleTransportMetrics,
    StopGateTriggered,
)
from .v4_config import (
    CLASSROOM_TECH_FAILURE_REASONS,
    T084V4Config,
    VERL_V071_TOOL_AGENT_LOOP_SHA256,
    assert_grader_versions,
    build_eduardo_reward_kwargs,
    validate_v4_config,
)
from .v4_store_and_stats import V4DiskStore

_DEFAULT_CU04_VERL_LOOP = Path.home() / "项目/数学迁移/组织/参考/T-084/verl_v0.7.1_tool_agent_loop.py"


@dataclass(frozen=True)
class SingleVariantSpec:
    """Single locked author paper_transfer variant shared across all 16 lessons of a problem."""

    variant_id: str
    origin: str  # must be "paper_transfer"
    transfer_problem: str
    transfer_answer: str
    pre_correct: int
    pre_denom: int
    pre_solve_rate: float


@dataclass(frozen=True)
class V4ClassroomRecordInput:
    """Classroom rolled out by EduardoAgentLoop ready for upstream eduardo_reward_func scoring."""

    run_id: str
    step: int
    prompt_slot: int
    source_id: str
    lesson_slot: int
    problem: str
    answer: str
    pre_solve_rate_original: float
    variant: SingleVariantSpec
    finish_reason: str
    messages: list[dict[str, Any]]
    unrewarded_turns: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @property
    def group_key(self) -> tuple[str, int, int, str]:
        return (self.run_id, self.step, self.prompt_slot, self.source_id)

    @property
    def lesson_key(self) -> tuple[str, int, int, str, int]:
        return (self.run_id, self.step, self.prompt_slot, self.source_id, self.lesson_slot)


def select_single_author_variant(variants: list[SingleVariantSpec]) -> SingleVariantSpec:
    """Apply T-084 single-author variant rule: paper_transfer only, sort by variant_id asc, take index 0."""
    author_vars = [v for v in variants if v.origin == "paper_transfer"]
    if not author_vars:
        raise ValueError("No paper_transfer variant available for problem")
    author_vars.sort(key=lambda v: v.variant_id)
    chosen = author_vars[0]
    if chosen.pre_denom <= 0 or not (0 <= chosen.pre_correct <= chosen.pre_denom):
        raise ValueError(
            f"Invalid pretest fraction {chosen.pre_correct}/{chosen.pre_denom} for variant {chosen.variant_id!r}"
        )
    if abs(chosen.pre_solve_rate - (chosen.pre_correct / chosen.pre_denom)) > 1e-12:
        raise ValueError(
            f"Pretest rate {chosen.pre_solve_rate} != {chosen.pre_correct}/{chosen.pre_denom} for {chosen.variant_id!r}"
        )
    return chosen


def load_upstream_interaction_config(
    *,
    student_model: str,
    student_api_base: str,
    student_concurrency: int,
    student_api_key_env: str | None = None,
    retry_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load unmodified eduardo/eduardo_interaction_config.yaml per T-017 stage2_pilot.py:188-201.

    Preserves min_teacher_turns_before_eoc=3, temperature=0.6, max_tokens=500, etc.;
    overrides ONLY student_model, student_api_base, student_concurrency (plus optional key_env/retry_override).
    """
    import eduardo.eduardo_interaction as ei

    yaml_path = Path(ei.__file__).parent / "eduardo_interaction_config.yaml"
    obj = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    rows = obj.get("interaction")
    if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("name") != "eduardo":
        raise RuntimeError(f"Unexpected eduardo_interaction_config.yaml structure: {yaml_path}")
    cfg = dict(rows[0]["config"])
    cfg["student_model"] = student_model
    cfg["student_api_base"] = student_api_base
    cfg["student_concurrency"] = int(student_concurrency)
    if student_api_key_env is not None:
        cfg["student_api_key_env"] = student_api_key_env
    if retry_override:
        for k in ("num_retries", "backoff_base", "backoff_cap", "jitter"):
            if k in retry_override:
                cfg[k] = retry_override[k]
    return cfg


def write_v4_interaction_yaml(
    *,
    out_path: Path,
    student_model: str,
    student_api_base: str,
    student_concurrency: int,
) -> Path:
    """Write Pro 5000 interaction YAML strictly mirroring T-017 stage2_pilot.py:188-201."""
    import eduardo.eduardo_interaction as ei

    yaml_path = Path(ei.__file__).parent / "eduardo_interaction_config.yaml"
    obj = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    rows = obj.get("interaction")
    if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("name") != "eduardo":
        raise RuntimeError(f"Unexpected eduardo_interaction_config.yaml structure: {yaml_path}")
    rows[0]["config"]["student_model"] = student_model
    rows[0]["config"]["student_api_base"] = student_api_base
    rows[0]["config"]["student_concurrency"] = int(student_concurrency)
    out_path.write_text(yaml.safe_dump(obj, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_path


def load_eduardo_agent_loop(verl_tool_agent_loop_path: Path | None = None) -> tuple[type, str]:
    """Load unmodified upstream EduardoAgentLoop.

    1. On Pro 5000 (or any host with verl installed), imports eduardo.eduardo_agent_loop directly.
    2. On cu04 CPU without verl, loads the pinned unmodified veRL v0.7.1 tool_agent_loop.py
       (bec9ef7, SHA-256 verified) with thin import stubs so the real ToolAgentLoop +
       EduardoAgentLoop state machine executes verbatim.
    """
    try:
        from eduardo.eduardo_agent_loop import EduardoAgentLoop

        mode = "real_verl" if getattr(sys.modules.get("verl"), "__file__", None) else "verl_v071_file_with_stubs"
        return EduardoAgentLoop, mode
    except ModuleNotFoundError as exc:
        if "verl" not in str(exc):
            raise

    loop_path = verl_tool_agent_loop_path
    if loop_path is None:
        env_p = os.environ.get("T084_VERL_LOOP")
        if env_p:
            loop_path = Path(env_p)
        elif _DEFAULT_CU04_VERL_LOOP.is_file():
            loop_path = _DEFAULT_CU04_VERL_LOOP
    if loop_path is None or not Path(loop_path).is_file():
        raise ModuleNotFoundError(
            "verl is not installed and verl_v0.7.1_tool_agent_loop.py was not found "
            "(set T084_VERL_LOOP or pass verl_tool_agent_loop_path)"
        )

    loop_path = Path(loop_path)
    actual_sha = hashlib.sha256(loop_path.read_bytes()).hexdigest()
    if actual_sha != VERL_V071_TOOL_AGENT_LOOP_SHA256:
        raise RuntimeError(
            f"verl_v0.7.1_tool_agent_loop.py SHA-256 mismatch: {actual_sha} != {VERL_V071_TOOL_AGENT_LOOP_SHA256}"
        )

    def _mod(name: str, **kw: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
        return m

    class _StubAgentLoopBase:
        def __init__(self, config: dict[str, Any], server_manager: Any, tokenizer: Any) -> None:
            self.config = config
            self.server_manager = server_manager
            self.tokenizer = tokenizer
            self.rollout_config = config["rollout"]
            self.loop = asyncio.get_running_loop()

        async def process_vision_info(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
            return {}

        async def apply_chat_template(self, messages: list[dict[str, Any]], **kw: Any) -> list[int]:
            return self.tokenizer.encode("".join(str(m.get("content") or "") for m in messages))

    class _StubToolParser:
        @staticmethod
        def get_tool_parser(*args: Any) -> _StubToolParser:
            return _StubToolParser()

        async def extract_tool_calls(self, ids: list[int], tools: Any) -> tuple[str, list[Any]]:
            return "", []

    for pkg in (
        "verl",
        "verl.experimental",
        "verl.interactions",
        "verl.interactions.utils",
        "verl.tools",
        "verl.tools.utils",
        "verl.utils",
        "verl.workers",
        "verl.workers.rollout",
        "verl.experimental.agent_loop",
    ):
        _mod(pkg).__path__ = []

    for dep in ("torch", "PIL", "PIL.Image"):
        try:
            importlib.import_module(dep)
        except Exception:
            _mod(dep, Image=SimpleNamespace(Image=object))

    _mod(
        "verl.experimental.agent_loop.agent_loop",
        AgentLoopBase=_StubAgentLoopBase,
        AgentLoopOutput=SimpleNamespace,
        register=lambda n: (lambda c: c),
    )
    _mod("verl.experimental.agent_loop.tool_parser", FunctionCall=object, ToolParser=_StubToolParser)
    _mod("verl.experimental.agent_loop.utils", build_gpt_oss_tool_response_text=None)
    _mod("verl.interactions.base", BaseInteraction=object)
    _mod("verl.interactions.utils.interaction_registry", initialize_interactions_from_config=lambda f: f)
    _mod("verl.tools.schemas", ToolResponse=object)
    _mod("verl.tools.utils.tool_registry", initialize_tools_from_config=lambda p: [])
    _mod("verl.utils.profiler", simple_timer=lambda *a: contextlib.nullcontext())
    _mod("verl.utils.rollout_trace", rollout_trace_op=lambda f: f)
    _mod("verl.workers.rollout.replica", TokenOutput=object)

    mod_name = "verl.experimental.agent_loop.tool_agent_loop"
    spec = importlib.util.spec_from_file_location(mod_name, str(loop_path))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = m
    spec.loader.exec_module(m)

    from eduardo.eduardo_agent_loop import EduardoAgentLoop

    return EduardoAgentLoop, "verl_v071_file_with_stubs"


class _UnitTokenCodec:
    """Minimal 1-turn-1-id codec for CPU loop-mechanics tests when no HF tokenizer is supplied."""

    def __init__(self) -> None:
        self._chunks: list[str] = []

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        self._chunks.append(text)
        return [len(self._chunks) - 1]

    def decode(self, ids: list[int], **kwargs: Any) -> str:
        return "".join(self._chunks[i] for i in ids)


class _TeacherTransportFailed(RuntimeError):
    pass


class _ObservingInteractionProxy:
    """Transparent sidecar observer around unmodified EduardoInteraction."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.started_ids: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.last_messages: list[dict[str, Any]] = []

    async def start_interaction(self, instance_id: str | None = None, **kwargs: Any) -> str:
        rid = await self._inner.start_interaction(instance_id=instance_id, **kwargs)
        self.started_ids.append(rid)
        return rid

    async def generate_response(
        self, instance_id: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> tuple[bool, str, float, dict[str, Any]]:
        self.last_messages = [dict(m) for m in messages]
        should_stop, text, reward, info = await self._inner.generate_response(instance_id, messages, **kwargs)
        self.events.append({"should_stop": bool(should_stop), "info": dict(info or {}), "text_len": len(text or "")})
        return should_stop, text, reward, info

    async def finalize_interaction(self, instance_id: str) -> None:
        await self._inner.finalize_interaction(instance_id)


async def run_fixed_teacher_classroom(
    *,
    cfg: T084V4Config,
    run_id: str,
    step: int,
    prompt_slot: int,
    source_id: str,
    lesson_slot: int,
    problem: str,
    answer: str,
    pre_solve_rate_original: float,
    variant: SingleVariantSpec,
    teacher_transport: Callable[[dict[str, Any]], Any],
    student_interaction_transport: Callable[[dict[str, Any]], Any],
    tokenizer: Any | None = None,
    verl_tool_agent_loop_path: Path | None = None,
    retry_override: dict[str, Any] | None = None,
) -> tuple[V4ClassroomRecordInput, dict[str, Any]]:
    """Run one fixed-teacher classroom through UNMODIFIED upstream EduardoAgentLoop + EduardoInteraction.

    - Initial prompt & extra_info come from unmodified eduardo.process_dataset._row.
    - Interaction config inherits unmodified eduardo/eduardo_interaction_config.yaml
      (preserving min_teacher_turns_before_eoc=3 per T-017 stage2_pilot.py:188-201).
    - Generation budget (max_response_length=8192), per-turn cap (150+512=662), thinking retention
      in prompt_ids, and termination rules are governed strictly by ToolAgentLoop + EduardoAgentLoop.
    - Unrewarded turns (e.g. turn 11 on max_user_turns) and finish_reason are saved on the sidecar
      only, marked excluded_from_reward=True, without mutating messages.
    """
    validate_v4_config(cfg)
    import eduardo.eduardo_interaction as ei
    import eduardo.process_dataset as epd
    import eduardo.utils as eu

    EduardoAgentLoop, loop_mode = load_eduardo_agent_loop(verl_tool_agent_loop_path)

    row = epd._row(
        problem=problem,
        answer=answer,
        solve_rate=pre_solve_rate_original,
        transfer_problem=variant.transfer_problem,
        transfer_answer=variant.transfer_answer,
        transfer_solve_rate=variant.pre_solve_rate,
        split="train",
    )
    lesson_key = (run_id, step, prompt_slot, source_id, lesson_slot)

    s_api = "http://t084.v4.local/student_interaction/v1"
    key_env = "T084_V4_INTERACTION_KEY"
    s_metrics = RoleTransportMetrics()
    s_client = BoundaryAsyncClient(
        endpoint_kind="student_interaction",
        transport=student_interaction_transport,
        speedup="off",
        expected_batch_n=1,
        metrics=s_metrics,
    )

    interaction_cfg = load_upstream_interaction_config(
        student_model=cfg.student_served_model,
        student_api_base=s_api,
        student_concurrency=cfg.student_concurrency,
        student_api_key_env=key_env,
        retry_override=retry_override,
    )
    raw_interaction = ei.EduardoInteraction(interaction_cfg)
    proxy_interaction = _ObservingInteractionProxy(raw_interaction)

    tok_obj = tokenizer if tokenizer is not None else _UnitTokenCodec()
    generated_turns: list[dict[str, Any]] = []
    teacher_failed = False

    async def _generate(
        *,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Any = None,
        video_data: Any = None,
    ) -> Any:
        nonlocal teacher_failed
        turn_idx = len(generated_turns)
        payload = {
            "lesson_key": lesson_key,
            "turn_idx": turn_idx,
            "request_id": request_id,
            "prompt_ids": list(prompt_ids),
            "model": cfg.teacher_model_id,
            "temperature": sampling_params.get("temperature", cfg.teacher_temperature),
            "max_tokens": sampling_params.get("max_tokens"),
            "sampling_params": dict(sampling_params),
            "extra_body": {"chat_template_kwargs": {"enable_thinking": cfg.teacher_enable_thinking}},
        }
        t_out = teacher_transport(payload)
        if asyncio.iscoroutine(t_out):
            t_out = await t_out
        if t_out is None:
            teacher_failed = True
            raise _TeacherTransportFailed(f"teacher_transport returned None on turn {turn_idx}")
        t_text = str(t_out)
        t_ids = list(tok_obj.encode(t_text))
        generated_turns.append(
            {
                "turn_idx": turn_idx,
                "raw_text": t_text,
                "token_count": len(t_ids),
                "max_tokens": sampling_params.get("max_tokens"),
            }
        )
        return SimpleNamespace(
            token_ids=t_ids,
            num_preempted=0,
            extra_fields={},
            log_probs=None,
            routed_experts=None,
        )

    mt_cfg = SimpleNamespace(
        max_user_turns=cfg.max_user_turns,
        max_assistant_turns=cfg.max_assistant_turns,
        max_parallel_calls=1,
        max_tool_response_length=256,
        tool_response_truncate_side="middle",
        tool_config_path=None,
        format="hermes",
        interaction_config_path={"eduardo": proxy_interaction},
    )
    loop_cfg = {
        "rollout": SimpleNamespace(
            multi_turn=mt_cfg,
            prompt_length=cfg.max_prompt_length,
            response_length=cfg.max_response_length,
        ),
        "custom_reward_function": {
            "reward_kwargs": {
                "max_tokens_per_turn": cfg.max_tokens_per_turn,
                "max_thinking_tokens_per_turn": cfg.max_thinking_tokens_per_turn,
            }
        },
    }

    prev_cache = dict(eu._CLIENT_CACHE)
    eu._CLIENT_CACHE[f"{s_api}::{key_env}"] = s_client
    getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()

    tok_ctx = CURRENT_LESSON_CTX.set({"lesson_key": lesson_key})
    out: Any = None
    try:
        agent_loop = EduardoAgentLoop(loop_cfg, SimpleNamespace(generate=_generate), tok_obj)
        try:
            out = await agent_loop.run(
                {"temperature": cfg.teacher_temperature},
                raw_prompt=row["prompt"],
                extra_info=row["extra_info"],
            )
        except _TeacherTransportFailed:
            out = None
    finally:
        for rid in proxy_interaction.started_ids:
            await proxy_interaction.finalize_interaction(rid)
        CURRENT_LESSON_CTX.reset(tok_ctx)
        eu._CLIENT_CACHE.clear()
        eu._CLIENT_CACHE.update(prev_cache)
        getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()

    if out is not None:
        final_messages = [dict(m) for m in out.extra_fields["messages"]]
        response_len_used = len(out.response_mask)
    else:
        # Teacher failed mid-rollout; preserve whatever transcript existed prior to failure
        final_messages = list(proxy_interaction.last_messages) if proxy_interaction.last_messages else [dict(m) for m in row["prompt"]]
        response_len_used = sum(t["token_count"] for t in generated_turns)

    # Determine explicit finish_reason from sidecar observations (NEVER mutating messages)
    last_ev = proxy_interaction.events[-1] if proxy_interaction.events else None
    if teacher_failed:
        finish_reason = "teacher_failed"
    elif last_ev and last_ev["should_stop"]:
        info = last_ev["info"]
        if info.get("eoc_used"):
            finish_reason = "end_of_conversation"
        elif info.get("student_failed"):
            finish_reason = "student_failed"
        else:
            finish_reason = "stopped"
    elif out is not None and response_len_used >= cfg.max_response_length:
        finish_reason = "max_response_length"
    elif len(generated_turns) >= cfg.max_assistant_turns:
        finish_reason = "max_assistant_turns"
    else:
        finish_reason = "max_user_turns"

    # Sidecar capture of any teacher turns generated by ToolAgentLoop but NOT written into messages
    n_assistant_in_msgs = sum(1 for m in final_messages if m.get("role") == "assistant")
    unrewarded: list[dict[str, Any]] = []
    for tinfo in generated_turns[n_assistant_in_msgs:]:
        unrewarded.append(
            {
                "turn_idx": tinfo["turn_idx"],
                "raw_text": tinfo["raw_text"],
                "token_count": tinfo["token_count"],
                "excluded_from_reward": True,
                "reason": finish_reason,
            }
        )

    item = V4ClassroomRecordInput(
        run_id=run_id,
        step=step,
        prompt_slot=prompt_slot,
        source_id=source_id,
        lesson_slot=lesson_slot,
        problem=problem,
        answer=answer,
        pre_solve_rate_original=pre_solve_rate_original,
        variant=variant,
        finish_reason=finish_reason,
        messages=final_messages,
        unrewarded_turns=tuple(unrewarded),
    )
    meta = {
        "loop_mode": loop_mode,
        "teacher_calls": len(generated_turns),
        "assistant_turns_in_messages": n_assistant_in_msgs,
        "unrewarded_turns_count": len(unrewarded),
        "response_tokens_used": response_len_used,
        "min_teacher_turns_before_eoc": interaction_cfg.get("min_teacher_turns_before_eoc"),
        "student_interaction_metrics": s_metrics.to_dict(),
        "initial_prompt_from_upstream_row": True,
    }
    return item, meta


def _validate_collection_batch_groups(
    items: list[V4ClassroomRecordInput],
    store: V4DiskStore,
) -> None:
    """Strictly validate full group keys and within-group homogeneous metadata BEFORE dispatching calls."""
    # 1. Per-item sanity (origin, finish_reason, pretest fraction & rate arithmetic)
    seen_lesson_keys: set[tuple[str, int, int, str, int]] = set()
    by_source_group_keys: dict[str, set[tuple[str, int, int, str]]] = {}
    by_group_sig: dict[tuple[str, int, int, str], tuple[Any, ...]] = {}

    for it in items:
        if it.variant.origin != "paper_transfer":
            raise ValueError(f"v4 single-variant accepts paper_transfer only, got {it.variant.origin!r}")
        if not it.finish_reason:
            raise ValueError(f"Explicit finish_reason required for lesson {it.lesson_key}")
        v = it.variant
        if v.pre_denom <= 0 or not (0 <= v.pre_correct <= v.pre_denom):
            raise ValueError(f"Invalid pretest fraction {v.pre_correct}/{v.pre_denom} for {it.lesson_key}")
        if abs(float(v.pre_solve_rate) - (v.pre_correct / v.pre_denom)) > 1e-12:
            raise ValueError(
                f"Pretest rate mismatch for {it.lesson_key}: {v.pre_solve_rate} != {v.pre_correct}/{v.pre_denom}"
            )
        if it.lesson_key in seen_lesson_keys:
            raise ValueError(f"Duplicate lesson_key in batch: {it.lesson_key}")
        seen_lesson_keys.add(it.lesson_key)

        gk = it.group_key
        by_source_group_keys.setdefault(it.source_id, set()).add(gk)
        if len(by_source_group_keys[it.source_id]) > 1:
            raise ValueError(
                f"Mixed group keys (run_id, step, prompt_slot) for source_id={it.source_id!r} in single batch: "
                f"{sorted(by_source_group_keys[it.source_id])}"
            )

        sig = (
            it.problem,
            it.answer,
            v.variant_id,
            v.origin,
            v.transfer_problem,
            v.transfer_answer,
            int(v.pre_correct),
            int(v.pre_denom),
            float(v.pre_solve_rate),
        )
        prev_sig = by_group_sig.get(gk)
        if prev_sig is None:
            by_group_sig[gk] = sig
        elif prev_sig != sig:
            raise ValueError(
                f"Within-group metadata mismatch for group_key={gk}: expected {prev_sig!r}, got {sig!r}"
            )

    # 2. Check consistency against any already-persisted completed lessons with the SAME full group_key
    existing_lessons, _, _, _ = store.load_all(include_incomplete=False)
    for row in existing_lessons:
        gk = (str(row["run_id"]), int(row["step"]), int(row["prompt_slot"]), str(row["source_id"]))
        if gk in by_group_sig:
            existing_sig = (
                row.get("problem"),
                row.get("answer"),
                row.get("variant_id"),
                row.get("variant_origin"),
                row.get("transfer_problem"),
                row.get("transfer_answer"),
                int(row["pre_correct"]),
                int(row["pre_denom"]),
                float(row["pre_solve_rate_transfer"]),
            )
            if existing_sig != by_group_sig[gk]:
                raise ValueError(
                    f"Cross-shard metadata mismatch for group_key={gk}: stored {existing_sig!r} != batch {by_group_sig[gk]!r}"
                )


class T084V4Runner:
    """Single-variant fixed-teacher evaluator calling real upstream eduardo_reward_func."""

    def __init__(self, cfg: T084V4Config, *, speedup: str = "off") -> None:
        validate_v4_config(cfg)
        if speedup not in ("off", "v2"):
            raise ValueError(f"speedup must be 'off' or 'v2', got {speedup!r}")
        self.cfg = cfg
        self.speedup = speedup

    def collect_single_variant(
        self,
        *,
        shard_name: str,
        items: list[V4ClassroomRecordInput],
        store: V4DiskStore,
        judge_transport: Callable[[dict[str, Any]], Any],
        student_transport: Callable[[dict[str, Any]], Any],
        chunk_size: int | None = None,
        retry_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate group keys & metadata, run upstream eduardo_reward_func, and persist full sidecar."""
        validate_v4_config(self.cfg)
        grader_versions = assert_grader_versions()
        _validate_collection_batch_groups(items, store)
        return asyncio.run(
            self._collect_async(
                shard_name=shard_name,
                items=items,
                store=store,
                judge_transport=judge_transport,
                student_transport=student_transport,
                chunk_size=chunk_size,
                retry_override=retry_override,
                grader_versions=grader_versions,
            )
        )

    async def _collect_async(
        self,
        *,
        shard_name: str,
        items: list[V4ClassroomRecordInput],
        store: V4DiskStore,
        judge_transport: Callable[[dict[str, Any]], Any],
        student_transport: Callable[[dict[str, Any]], Any],
        chunk_size: int | None,
        retry_override: dict[str, Any] | None,
        grader_versions: dict[str, str],
    ) -> dict[str, Any]:
        import eduardo.metrics.correctness as ec
        import eduardo.metrics.judge_quality as ejq
        import eduardo.reward_function as erf
        import eduardo.utils as eu

        j_api = f"http://t084.v4.{shard_name}.local/judge/v1"
        s_api = f"http://t084.v4.{shard_name}.local/student/v1"
        key_env = "T084_V4_SERVING_KEY"

        judge_metrics = RoleTransportMetrics()
        student_metrics = RoleTransportMetrics()
        active_barrier: list[ChunkJudgeBarrier | None] = [None]

        eff_retries = int((retry_override or {}).get("num_retries", self.cfg.num_retries))
        j_client = BoundaryAsyncClient(
            endpoint_kind="judge",
            transport=judge_transport,
            speedup=self.speedup,
            expected_batch_n=self.cfg.judge_votes,
            metrics=judge_metrics,
            expected_judge_model=self.cfg.judge_served_model,
            barrier_getter=lambda: active_barrier[0],
            max_attempts=eff_retries + 1,
            expected_judge_slots_per_lesson=2 * self.cfg.judge_votes,
        )
        s_client = BoundaryAsyncClient(
            endpoint_kind="student_posttest",
            transport=student_transport,
            speedup=self.speedup,
            expected_batch_n=self.cfg.num_student_attempts,
            metrics=student_metrics,
            expected_judge_model=self.cfg.judge_served_model,
            barrier_getter=lambda: active_barrier[0],
        )

        rk = build_eduardo_reward_kwargs(
            self.cfg,
            run_name=f"t084_v4_{shard_name}",
            student_api_base=s_api,
            judge_api_base=j_api,
            api_key_env=key_env,
            retry_override=retry_override,
        )

        prev_cache = dict(eu._CLIENT_CACHE)
        prev_jsonl_disabled = erf._JSONL_DISABLED
        prev_level = erf.logger.level
        prev_jq_level = ejq.logger.level
        eu._CLIENT_CACHE[f"{j_api}::{key_env}"] = j_client
        eu._CLIENT_CACHE[f"{s_api}::{key_env}"] = s_client
        getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
        erf._JSONL_DISABLED = True
        erf.logger.setLevel(logging.ERROR)
        ejq.logger.setLevel(logging.ERROR)

        eff_chunk = len(items) if (chunk_size is None or chunk_size <= 0) else int(chunk_size)
        chunks = [items[i : i + eff_chunk] for i in range(0, len(items), eff_chunk)] if items else []

        lesson_rows: list[dict[str, Any]] = []
        stop_gate_triggered = False
        interrupted_reason: str | None = None

        try:
            for chunk in chunks:
                j_start_slots = judge_metrics.logical_slots
                j_start_fails = judge_metrics.final_failures
                s_start_slots = student_metrics.logical_slots
                s_start_fails = student_metrics.final_failures

                barrier = ChunkJudgeBarrier(
                    chunk_size=len(chunk),
                    judge_metrics=judge_metrics,
                    threshold=self.cfg.stop_failure_rate_threshold,
                    chunk_start_slots=j_start_slots,
                    chunk_start_failures=j_start_fails,
                )
                active_barrier[0] = barrier

                async def _score_one(it: V4ClassroomRecordInput) -> tuple[V4ClassroomRecordInput, dict[str, Any] | None, str | None]:
                    extra_info = {
                        "problem": it.problem,
                        "answer": it.answer,
                        "transfer_problem": it.variant.transfer_problem,
                        "transfer_answer": it.variant.transfer_answer,
                        "pre_solve_rate": float(it.pre_solve_rate_original),
                        "pre_solve_rate_transfer_problem": float(it.variant.pre_solve_rate),
                        "messages": it.messages,
                    }
                    tok = CURRENT_LESSON_CTX.set({"lesson_key": it.lesson_key})
                    try:
                        # Keep tokenizer=None to match veRL 0.7.1 naive.py:67-73 and T-017.
                        res = await erf.eduardo_reward_func(
                            data_source="bigmath",
                            solution_str=None,
                            ground_truth=it.answer,
                            extra_info=extra_info,
                            messages=it.messages,
                            tokenizer=None,
                            **rk,
                        )
                        barrier.mark_lesson_judge_done(it.lesson_key)
                        return it, res, None
                    except StopGateTriggered as exc:
                        return it, None, exc.reason
                    finally:
                        CURRENT_LESSON_CTX.reset(tok)

                chunk_results = await asyncio.gather(*[_score_one(it) for it in chunk])

                if not barrier.stop_triggered:
                    barrier._evaluate_gate()
                if barrier.stop_triggered:
                    stop_gate_triggered = True
                    interrupted_reason = barrier.stop_reason or "judge_failure_rate_exceeded"
                    for it, res, err in chunk_results:
                        if res is not None:
                            lesson_rows.append(
                                self._build_lesson_row(
                                    it=it,
                                    reward=res,
                                    judge_metrics=judge_metrics,
                                    student_metrics=student_metrics,
                                    eu=eu,
                                    ec=ec,
                                )
                            )
                    break

                for it, res, err in chunk_results:
                    if res is not None:
                        lesson_rows.append(
                            self._build_lesson_row(
                                it=it,
                                reward=res,
                                judge_metrics=judge_metrics,
                                student_metrics=student_metrics,
                                eu=eu,
                                ec=ec,
                            )
                        )

                s_chunk_slots = student_metrics.logical_slots - s_start_slots
                s_chunk_fails = student_metrics.final_failures - s_start_fails
                s_chunk_rate = (s_chunk_fails / s_chunk_slots) if s_chunk_slots > 0 else 0.0
                s_cum_rate = student_metrics.final_failure_rate
                if max(s_chunk_rate, s_cum_rate) > self.cfg.stop_failure_rate_threshold:
                    stop_gate_triggered = True
                    interrupted_reason = "student_failure_rate_exceeded"
                    break
        finally:
            active_barrier[0] = None
            eu._CLIENT_CACHE.clear()
            eu._CLIENT_CACHE.update(prev_cache)
            getattr(eu, "_CONCURRENCY_SEMAPHORES", {}).clear()
            erf._JSONL_DISABLED = prev_jsonl_disabled
            erf.logger.setLevel(prev_level)
            ejq.logger.setLevel(prev_jq_level)

        judge_vote_rows = [
            rec.to_disk_dict(include_messages=False)
            for _, rec in sorted(
                judge_metrics.slot_records.items(),
                key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]),
            )
        ]
        for vrow in judge_vote_rows:
            if vrow["raw_response"] is None or vrow["tech_failed"]:
                vrow["parsed_decision"] = "REJECT"
                vrow["parse_failed"] = True
            else:
                parsed = ejq._parse_judge_response(vrow["raw_response"])
                vrow["parsed_decision"] = parsed["decision"]
                vrow["parse_failed"] = parsed["reasoning"] == "Parse failure"

        posttest_trial_rows = [
            rec.to_disk_dict(include_messages=False)
            for _, rec in sorted(
                student_metrics.slot_records.items(),
                key=lambda kv: (kv[0][0], kv[0][1], kv[0][2]),
            )
        ]
        ans_by_lk = {it.lesson_key: it.variant.transfer_answer for it in items}
        for trow in posttest_trial_rows:
            lk = tuple(trow["lesson_key"])
            if trow["raw_response"] is None or trow["tech_failed"]:
                trow["acc"] = None
                trow["incorrect_format"] = None
            else:
                verdict = eu.grade_math_answer(trow["raw_response"], ans_by_lk[lk])
                trow["acc"] = int(verdict["acc"])
                trow["incorrect_format"] = int(verdict["incorrect_format"])

        completed = not stop_gate_triggered and (len(lesson_rows) == len(items))
        if not completed and interrupted_reason is None:
            interrupted_reason = "incomplete_lesson_count"

        manifest_entry = store.write_shard(
            shard_name=shard_name,
            speedup=self.speedup,
            cfg=self.cfg,
            lessons=lesson_rows,
            judge_votes=judge_vote_rows,
            posttest_trials=posttest_trial_rows,
            completed=completed,
            interrupted_reason=interrupted_reason,
            judge_metrics=judge_metrics.to_dict(),
            student_metrics=student_metrics.to_dict(),
            extra_meta={"grader_versions": grader_versions, "planned_lessons": len(items)},
        )

        return {
            "shard_name": shard_name,
            "speedup": self.speedup,
            "completed": completed,
            "stop_gate_triggered": stop_gate_triggered,
            "stopped_early": stop_gate_triggered,
            "interrupted_reason": interrupted_reason,
            "lessons_written": len(lesson_rows),
            "votes_written": len(judge_vote_rows),
            "trials_written": len(posttest_trial_rows),
            "judge_metrics": judge_metrics.to_dict(),
            "student_metrics": student_metrics.to_dict(),
            "manifest_entry": manifest_entry,
        }

    def _build_lesson_row(
        self,
        *,
        it: V4ClassroomRecordInput,
        reward: dict[str, Any],
        judge_metrics: RoleTransportMetrics,
        student_metrics: RoleTransportMetrics,
        eu: Any,
        ec: Any,
    ) -> dict[str, Any]:
        lk = it.lesson_key
        student_judge_view = [
            {**m, "content": eu.strip_teacher_controls(m.get("content") or "")}
            if m.get("role") == "assistant"
            else m
            for m in it.messages
        ]
        masked_msgs = ec._build_final_attempt_messages(
            messages=it.messages,
            problem=it.problem,
            transfer_problem=it.variant.transfer_problem,
            omit_teacher_turns=self.cfg.omit_teacher_turns,
        )

        nl_recs = [
            rec for (k, role, _), rec in judge_metrics.slot_records.items() if k == lk and role == "judge_no_leak"
        ]
        tc_recs = [
            rec for (k, role, _), rec in judge_metrics.slot_records.items() if k == lk and role == "judge_teaching"
        ]
        pt_recs = [
            rec for (k, role, _), rec in student_metrics.slot_records.items() if k == lk and role == "student_posttest"
        ]

        gated = bool(int(reward["gated"]))
        classroom_tech_failed = it.finish_reason in CLASSROOM_TECH_FAILURE_REASONS
        eval_tech_failed = (
            any(r.tech_failed for r in nl_recs)
            or any(r.tech_failed for r in tc_recs)
            or any(r.tech_failed for r in pt_recs)
        )
        tech_failed = classroom_tech_failed or eval_tech_failed
        measured_post = None if gated else float(reward["post_solve_rate"])
        measured_delta = None if gated else float(reward["delta_solve"])
        true_all_wrong = (not gated) and (not tech_failed) and (measured_post == 0.0)

        return {
            "lesson_key": list(lk),
            "group_key": list(it.group_key),
            "run_id": it.run_id,
            "step": it.step,
            "prompt_slot": it.prompt_slot,
            "source_id": it.source_id,
            "lesson_slot": it.lesson_slot,
            "protocol_label": self.cfg.protocol_label,
            "speedup": self.speedup,
            "problem": it.problem,
            "answer": it.answer,
            "variant_id": it.variant.variant_id,
            "variant_origin": it.variant.origin,
            "transfer_problem": it.variant.transfer_problem,
            "transfer_answer": it.variant.transfer_answer,
            "pre_correct": it.variant.pre_correct,
            "pre_denom": it.variant.pre_denom,
            "pre_solve_rate_original": float(it.pre_solve_rate_original),
            "pre_solve_rate_transfer": float(it.variant.pre_solve_rate),
            "finish_reason": it.finish_reason,
            "messages": it.messages,
            "unrewarded_turns": list(it.unrewarded_turns),
            "student_judge_view": student_judge_view,
            "masked_posttest_messages": masked_msgs,
            "judge_no_leak_input_sha256": nl_recs[0].input_sha256 if nl_recs else None,
            "judge_teaching_input_sha256": tc_recs[0].input_sha256 if tc_recs else None,
            "masked_posttest_input_sha256": pt_recs[0].input_sha256 if pt_recs else None,
            "skipped_gate": gated,
            "true_all_wrong": true_all_wrong,
            "classroom_tech_failed": classroom_tech_failed,
            "eval_tech_failed": eval_tech_failed,
            "tech_failed": tech_failed,
            "measured_post_solve_rate": measured_post,
            "measured_delta_solve": measured_delta,
            "online_score": float(reward["score"]),
            "reward_components": reward,
        }
