"""T-074 multi-turn AgentLoop with explicit 4,192 per-turn token cap and wall-clock timing.

Never uses the 4B 150+512=662 cap.  Preserves historical ``<think>`` tokens
in ``prompt_ids`` and masks only teacher-generated tokens (``response_mask=1``).
Records per-lesson wall-clock duration in ``extra_fields["t074_lesson_wall_s"]``
for Stage 1 empirical timing & long-tail reporting.
"""
from __future__ import annotations

import time
from typing import Any

PER_TURN_MAX_TOKENS_REQUIRED = 4192


def _extract_reward_kwargs(config: Any) -> dict[str, Any]:
    """Read reward_kwargs from either post-migration ``reward.custom_reward_function``
    or legacy ``custom_reward_function`` (compatible with veRL 0.7.1 migration)."""
    def _get(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        getter = getattr(obj, "get", None)
        if callable(getter):
            return getter(key, None)
        return getattr(obj, key, None)

    for path in (
        ("reward", "custom_reward_function", "reward_kwargs"),
        ("custom_reward_function", "reward_kwargs"),
    ):
        cur = config
        for part in path:
            cur = _get(cur, part)
        if cur:
            return dict(cur)
    return {}


def resolve_per_turn_max_tokens(config: Any) -> int:
    """Resolve and validate T-074 per-turn token cap (must be 4,192, never 662)."""
    reward_kwargs = _extract_reward_kwargs(config)
    val = int(reward_kwargs.get("per_turn_max_tokens", 0) or 0)
    if val != PER_TURN_MAX_TOKENS_REQUIRED:
        raise ValueError(
            f"T-074 requires per_turn_max_tokens={PER_TURN_MAX_TOKENS_REQUIRED}, got {val}"
        )
    return val


_CACHED_T074_AGENT_LOOP_CLS: Any = None
_T074_AGENT_LOOP_TARGET = "training.t074_grpo27b.agent_loop_t074.create_t074_agent_loop"


def _pin_verl_agent_loop_registry() -> None:
    """Pin both ``t074_agent`` and ``eduardo_agent`` in veRL's ``_agent_loop_registry``
    to our top-level factory ``create_t074_agent_loop``.

    Prevents:
    1. ``@register`` on a function-local class writing an unimportable ``<locals>`` target.
    2. Importing ``EduardoAgentLoop`` (which carries ``@register("eduardo_agent")``) from
       overwriting ``_agent_loop_registry["eduardo_agent"]`` back to stock ``EduardoAgentLoop``.
    """
    from verl.experimental.agent_loop import agent_loop as verl_al

    registry = getattr(verl_al, "_agent_loop_registry", None)
    if isinstance(registry, dict):
        for agent_name in ("t074_agent", "eduardo_agent"):
            registry[agent_name] = {"_target_": _T074_AGENT_LOOP_TARGET}


def build_agent_loop_class() -> type:
    """Lazily construct, cache, and pin ``T074AgentLoop`` when running inside veRL."""
    global _CACHED_T074_AGENT_LOOP_CLS
    from eduardo.eduardo_agent_loop import EduardoAgentLoop

    if _CACHED_T074_AGENT_LOOP_CLS is None or not issubclass(_CACHED_T074_AGENT_LOOP_CLS, EduardoAgentLoop):
        class T074AgentLoop(EduardoAgentLoop):
            """EduardoAgentLoop locked to 4,192 tokens/turn with per-lesson wall timing."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                cap = resolve_per_turn_max_tokens(self.config)
                self.max_tokens_per_turn = cap
                self.max_thinking_tokens_per_turn = 0

            async def run(self, *args: Any, **kwargs: Any) -> Any:
                t0 = time.monotonic()
                out = await super().run(*args, **kwargs)
                wall_s = round(time.monotonic() - t0, 4)
                extra = getattr(out, "extra_fields", None)
                if isinstance(extra, dict):
                    extra["t074_lesson_wall_s"] = wall_s
                return out

        _CACHED_T074_AGENT_LOOP_CLS = T074AgentLoop

    _pin_verl_agent_loop_registry()
    return _CACHED_T074_AGENT_LOOP_CLS


def create_t074_agent_loop(*args: Any, **kwargs: Any) -> Any:
    """Hydra ``_target_`` factory invoked by veRL ``AgentLoopWorker._run_agent_loop``.

    veRL passes ``trainer_config``, ``server_manager``, ``tokenizer``, ``processor``,
    ``dataset_cls``, ``data_config`` (plus YAML ``name``) via ``hydra.utils.instantiate``.
    """
    cls = build_agent_loop_class()
    return cls(*args, **kwargs)
