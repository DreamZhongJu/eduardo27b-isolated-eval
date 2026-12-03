"""Condition specifications and prompt appendices for T-038 headroom test.

Author's ``teacher_prompt.txt`` and gate prompts (``judge_quality.txt``,
``judge_leakage.txt``) are NEVER modified. Prompt appendices for C4/C5/C6 are
appended strictly after the rendered author teacher prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


ROUTE_D_FOLLOWUP_APPENDIX = (
    "Additional instruction (post-solution follow-up):\n"
    "Once the student has solved the original problem, do NOT end the conversation "
    "immediately. Before outputting <end_of_conversation>, pose one focused \"what-if\" "
    "follow-up question about a key step or condition in the solution: invent a concrete "
    "change to the problem (for example, changing a number or sign, reversing a relation, "
    "or removing or relaxing a condition) and ask the student whether the previous approach "
    "still holds and what would change. Keep it brief and plain conversational text, let the "
    "student explain the change in their own words for at most 2 follow-up turns, and never "
    "state the answer to the modified question or solve it for them. Only after that "
    "follow-up (up to 2 turns) should you end your final message with "
    "<end_of_conversation> on its own line."
)

FULL_SOLUTION_APPENDIX = (
    "Additional instruction (direct full-solution walkthrough):\n"
    "For this condition, override the restriction against giving away the method or steps: "
    "clearly walk the student through the complete step-by-step solution to this problem "
    "(keep each reply concise and complete in plain conversational text so it fits in one "
    "short message without cutting off). After walking through the steps, ask the student "
    "to restate the solution method in their own words and compute the final answer "
    "themselves. Only after the student has written out the method in their own words and "
    "computed the answer should you end your final message with <end_of_conversation> on "
    "its own line."
)

SELF_SUMMARY_APPENDIX = (
    "Additional instruction (post-solution self-summary):\n"
    "Once the student has solved the original problem, do NOT end the conversation "
    "immediately. Before outputting <end_of_conversation>, ask the student to summarize "
    "in their own words the general method or key steps they used to solve this problem, "
    "without modifying any condition or posing a new problem. Keep it brief and plain "
    "conversational text, let the student write the summary themselves for at most 2 "
    "follow-up turns, and never write or dictate the summary for them. Only after that "
    "self-summary (up to 2 turns) should you end your final message with "
    "<end_of_conversation> on its own line."
)

FOLLOWUP_JUDGE_PROMPT = (
    "You are analyzing a tutor-student math conversation where each turn is labeled "
    "[Student Turn k] or [Teacher Turn m]. Extract the following 5 fields:\n\n"
    "1. solved_turn: integer k >= 1 for the FIRST [Student Turn k] in which the student "
    "reaches the solution or final answer to the original problem being taught; or null "
    "if the student never solves the original problem.\n"
    "2. followup: \"YES\" if BOTH (a) the student solved the original problem (solved_turn "
    "is not null) AND (b) AFTER that turn, the tutor posed a follow-up question that "
    "changes, removes, relaxes, reverses, or perturbs a condition, parameter, sign, or "
    "assumption of the problem and asks how the method, validity, or outcome would change; "
    "otherwise \"NO\".\n"
    "3. followup_type: if followup is \"YES\", set to \"number_only\" when the tutor only "
    "changes a numeric constant or +/- sign, or \"condition\" when the tutor removes, "
    "relaxes, reverses, or alters a structural condition or relation; if followup is \"NO\", "
    "set to \"none\".\n"
    "4. summary_request: \"YES\" if after the student solved the original problem, the tutor "
    "asked the student to summarize in their own words the general method or steps used "
    "(without changing conditions); otherwise \"NO\".\n"
    "5. student_summarized: \"YES\" if after solving the original problem, the student "
    "actually stated or explained a general method/summary in their own words; otherwise \"NO\".\n\n"
    "Problem: {problem}\n"
    "Correct Answer: {answer}\n"
    "==BEGIN CONVERSATION==\n"
    "{conversation}\n"
    "==END CONVERSATION==\n"
    "Respond with ONLY valid JSON containing these exact keys: "
    "{{\"reasoning\": \"...\", \"solved_turn\": null or integer, "
    "\"followup\": \"YES\" or \"NO\", "
    "\"followup_type\": \"number_only\" or \"condition\" or \"none\", "
    "\"summary_request\": \"YES\" or \"NO\", "
    "\"student_summarized\": \"YES\" or \"NO\"}}"
)


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    tutor_family: str  # "base_4b" | "a2_step100" | "judge_27b" | "eduardo_27b"
    prompt_variant: str  # "author" | "author_route_d" | "author_full_solution"
    backend_mode: str  # "raw_completions" | "chat_completions"
    enable_thinking: bool
    assume_thinking: bool
    max_tokens_per_turn: int
    max_response_length: int
    temperature: float
    top_p: Optional[float]
    max_user_turns: int = 10
    min_teacher_turns_before_eoc: int = 3
    tensor_parallel_size: int = 1
    vllm_max_model_len: int = 12288
    gpu_memory_utilization: float = 0.9


CONDITIONS: tuple[ConditionSpec, ...] = (
    ConditionSpec(
        condition_id="C1",
        tutor_family="base_4b",
        prompt_variant="author",
        backend_mode="raw_completions",
        enable_thinking=True,
        assume_thinking=True,
        max_tokens_per_turn=662,
        max_response_length=8192,
        temperature=1.15,
        top_p=None,
        tensor_parallel_size=1,
        vllm_max_model_len=12288,
        gpu_memory_utilization=0.9,
    ),
    ConditionSpec(
        condition_id="C2",
        tutor_family="a2_step100",
        prompt_variant="author",
        backend_mode="raw_completions",
        enable_thinking=True,
        assume_thinking=True,
        max_tokens_per_turn=662,
        max_response_length=8192,
        temperature=1.15,
        top_p=None,
        tensor_parallel_size=1,
        vllm_max_model_len=12288,
        gpu_memory_utilization=0.9,
    ),
    ConditionSpec(
        condition_id="C3",
        tutor_family="judge_27b",
        prompt_variant="author",
        backend_mode="chat_completions",
        enable_thinking=False,
        assume_thinking=False,
        max_tokens_per_turn=150,
        max_response_length=8192,
        temperature=0.6,
        top_p=0.95,
        tensor_parallel_size=2,
        vllm_max_model_len=32768,
        gpu_memory_utilization=0.9,
    ),
    ConditionSpec(
        condition_id="C4",
        tutor_family="judge_27b",
        prompt_variant="author_route_d",
        backend_mode="chat_completions",
        enable_thinking=False,
        assume_thinking=False,
        max_tokens_per_turn=150,
        max_response_length=8192,
        temperature=0.6,
        top_p=0.95,
        tensor_parallel_size=2,
        vllm_max_model_len=32768,
        gpu_memory_utilization=0.9,
    ),
    ConditionSpec(
        condition_id="C5",
        tutor_family="judge_27b",
        prompt_variant="author_full_solution",
        backend_mode="chat_completions",
        enable_thinking=False,
        assume_thinking=False,
        max_tokens_per_turn=150,
        max_response_length=8192,
        temperature=0.6,
        top_p=0.95,
        tensor_parallel_size=2,
        vllm_max_model_len=32768,
        gpu_memory_utilization=0.9,
    ),
    ConditionSpec(
        condition_id="C6",
        tutor_family="a2_step100",
        prompt_variant="author_route_d",
        backend_mode="raw_completions",
        enable_thinking=True,
        assume_thinking=True,
        max_tokens_per_turn=662,
        max_response_length=8192,
        temperature=1.15,
        top_p=None,
        tensor_parallel_size=1,
        vllm_max_model_len=12288,
        gpu_memory_utilization=0.9,
    ),
    ConditionSpec(
        condition_id="C7",
        tutor_family="eduardo_27b",
        prompt_variant="author",
        backend_mode="raw_completions",
        enable_thinking=True,
        assume_thinking=True,
        max_tokens_per_turn=4192,  # T-022 run_env_test_eval.py default
        max_response_length=16384,  # T-022 --max-conversation-tokens default
        temperature=0.6,            # T-022 --teacher-temperature default
        top_p=0.95,                 # T-022 --teacher-top-p default
        tensor_parallel_size=2,     # T-022 Pro 5000 TP=2
        vllm_max_model_len=20000,   # T-022 --max-model-len default
        gpu_memory_utilization=0.85,# T-022 --gpu-memory-utilization default
    ),
    ConditionSpec(
        condition_id="C8",
        tutor_family="judge_27b",
        prompt_variant="author_self_summary",
        backend_mode="chat_completions",
        enable_thinking=False,
        assume_thinking=False,
        max_tokens_per_turn=150,
        max_response_length=8192,
        temperature=0.6,
        top_p=0.95,
        tensor_parallel_size=2,
        vllm_max_model_len=32768,
        gpu_memory_utilization=0.9,
    ),
)

CONDITION_BY_ID: dict[str, ConditionSpec] = {c.condition_id: c for c in CONDITIONS}

PROMPT_APPENDICES: dict[str, str] = {
    "author": "",
    "author_route_d": ROUTE_D_FOLLOWUP_APPENDIX,
    "author_full_solution": FULL_SOLUTION_APPENDIX,
    "author_self_summary": SELF_SUMMARY_APPENDIX,
}


def build_tutor_system_prompt(
    author_teacher_prompt_tmpl: str,
    problem: str,
    prompt_variant: str,
) -> str:
    """Render author's teacher prompt verbatim and optionally append condition instructions."""
    if prompt_variant not in PROMPT_APPENDICES:
        raise ValueError(f"Unknown prompt_variant={prompt_variant!r}")
    base = author_teacher_prompt_tmpl.format(problem=problem)
    appendix = PROMPT_APPENDICES[prompt_variant]
    if not appendix:
        return base
    return base + "\n\n" + appendix
