"""T-053 four-arm 27B fairness spec: only the model path may differ between arms."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Mapping

ARMS = ("C3_think", "C7_edu27b", "CS-BSP-27B-SFT", "CS-BSP-27B-DPO")
SYSTEM_PROMPT_LINES = 21


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    model_path: str
    enable_thinking: bool = True
    assume_thinking: bool = True
    max_tokens_per_turn: int = 4192
    max_response_length: int = 16384
    temperature: float = 0.6
    top_p: float = 0.95
    max_user_turns: int = 10
    min_teacher_turns_before_eoc: int = 3
    backend_mode: str = "raw_completions"
    omit_teacher_turns_posttest: bool = True
    prompt_variant: str = "author_verbatim_21"
    dtype: str = "bfloat16"


def build_arm_specs(paths: Mapping[str, str]) -> dict[str, ArmSpec]:
    missing = [a for a in ARMS if a not in paths]
    if missing:
        raise ValueError(f"missing model paths for arms: {missing}")
    return {a: ArmSpec(arm_id=a, model_path=str(paths[a])) for a in ARMS}


def assert_arm_parity(specs: Mapping[str, ArmSpec]) -> None:
    ref = {k: v for k, v in asdict(specs[ARMS[0]]).items() if k not in ("arm_id", "model_path")}
    for a in ARMS[1:]:
        cur = {k: v for k, v in asdict(specs[a]).items() if k not in ("arm_id", "model_path")}
        if cur != ref:
            diff = sorted(k for k in ref if ref[k] != cur[k])
            raise AssertionError(f"arm {a} differs from {ARMS[0]} in fields {diff}")
    paths = [specs[a].model_path for a in ARMS]
    if len(set(paths)) != len(paths):
        raise AssertionError("two arms share one model path")
    s = specs[ARMS[0]]
    assert s.max_tokens_per_turn == 4192 and s.max_response_length == 16384
    assert s.temperature == 0.6 and s.top_p == 0.95
    assert s.enable_thinking and s.assume_thinking and s.dtype == "bfloat16"


def assert_author_prompt_verbatim(raw: str) -> None:
    if "{problem}" not in raw:
        raise AssertionError("teacher prompt lacks {problem}")
    for bad in ("<cs_bsp_protocol>", "<cs_bsp_memory>"):
        if bad in raw:
            raise AssertionError(f"teacher prompt contaminated: {bad}")
    n = len(raw.splitlines())
    if n != SYSTEM_PROMPT_LINES:
        raise AssertionError(f"teacher prompt has {n} lines, expected {SYSTEM_PROMPT_LINES}")
