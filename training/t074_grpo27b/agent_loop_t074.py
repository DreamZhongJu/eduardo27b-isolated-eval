"""T-074 multi-turn AgentLoop with explicit 4,192 per-turn token cap.

Never uses the 4B 150+512=662 cap.  Preserves historical ``<think>`` tokens
in ``prompt_ids`` and masks only teacher-generated tokens (``response_mask=1``).
"""
from __future__ import annotations

from typing import Any

PER_TURN_MAX_TOKENS_REQUIRED = 4192


def resolve_per_turn_max_tokens(config: Any) -> int:
    """Resolve and validate T-074 per-turn token cap (must be 4,192, never 662)."""
    reward_kwargs = {}
    if isinstance(config, dict):
        reward_kwargs = config.get("custom_reward_function", {}).get("reward_kwargs", {}) or {}
    else:
        crf = getattr(config, "custom_reward_function", None)
        if crf is not None:
            reward_kwargs = getattr(crf, "reward_kwargs", {}) or {}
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
        """EduardoAgentLoop locked to 4,192 tokens/turn (no 4B 662 cap)."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            cap = resolve_per_turn_max_tokens(self.config)
            self.max_tokens_per_turn = cap
            self.max_thinking_tokens_per_turn = 0

    return T074AgentLoop
