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


def build_agent_loop_class() -> type:
    """Lazily register and return ``T074AgentLoop`` when running inside veRL."""
    from verl.experimental.agent_loop.agent_loop import register
    from eduardo.eduardo_agent_loop import EduardoAgentLoop

    @register("t074_agent")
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

    return T074AgentLoop


def create_t074_agent_loop(*args: Any, **kwargs: Any) -> Any:
    """Hydra ``_target_`` factory invoked by veRL ``AgentLoopWorker._run_agent_loop``.

    veRL passes ``trainer_config``, ``server_manager``, ``tokenizer``, ``processor``,
    ``dataset_cls``, ``data_config`` (plus YAML ``name``) via ``hydra.utils.instantiate``.
    """
    cls = build_agent_loop_class()
    return cls(*args, **kwargs)
