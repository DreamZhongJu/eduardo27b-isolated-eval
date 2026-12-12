"""Prompts for T-042 Knowledge Schema extraction, de-numeralization rewrite, and Probe B tutors.

All four prompts are stored here verbatim without any real problem text, answers,
or solutions. Author's ``teacher_prompt.txt`` and gate prompts are NEVER modified;
S0 and S1 appendices are appended strictly after the rendered author teacher prompt.
"""
from __future__ import annotations

from typing import Any, Mapping

# 0. Self-Solve Reference Solution Prompt (input strictly restricted to source_problem ONLY)
SELFSOLVE_SYSTEM_PROMPT = (
    "You are an expert mathematics solver. Solve the given math problem carefully "
    "step by step, showing clear reasoning and intermediate steps. "
    "Put your final answer in \\boxed{}."
)

SELFSOLVE_USER_TEMPLATE = (
    "Solve the following math problem step by step and put your final answer in \\boxed{{}}.\n\n"
    "Problem:\n"
    "{source_problem}"
)

# 1. Schema Extraction Prompt (inputs strictly restricted to source_problem + ground_truth_solution)
SCHEMA_EXTRACTION_SYSTEM_PROMPT = (
    "You are an expert mathematics curriculum designer. Given ONLY a source math problem "
    "and its reference solution, extract a verified, generalizable Knowledge Schema in "
    "strict JSON format.\n\n"
    "Required JSON schema (output ONLY valid JSON, no markdown prose outside JSON):\n"
    "{\n"
    '  "core_concepts": ["1 to 3 short names of core concepts/theorems/models (NO problem-specific numbers)"],\n'
    '  "transferable_steps": [\n'
    '    "3 to 5 abstract transferable steps using general variables or structural relations '
    '(NO problem-specific concrete numbers and NO final answer; only universal structural '
    'constants such as 0, 1, 2, -1 or small exponents like ^2, ^{-1} are allowed)"\n'
    "  ],\n"
    '  "key_milestones": [\n'
    "    {\n"
    '      "step_idx": 1,\n'
    '      "description": "Abstract reasoning action at this milestone",\n'
    '      "canonical_expr": "Canonical intermediate mathematical expression or value for this original problem (final milestone must match the final answer)"\n'
    "    }\n"
    "  ],\n"
    '  "common_pitfalls": ["1 to 2 concise pitfalls when constraints, signs, or boundaries change (NO problem-specific numbers)"],\n'
    '  "self_check_final_answer": "Final answer for the original problem derived from key_milestones, formatted cleanly (e.g. a number or LaTeX expression without extra prose)"\n'
    "}\n\n"
    "Strict rules:\n"
    "- core_concepts: 1-3 non-empty strings, completely free of problem-specific numbers.\n"
    "- transferable_steps: 3-5 non-empty strings, completely free of problem-specific numbers and the final answer.\n"
    "- key_milestones: 3-5 objects with integer step_idx (1..k), non-empty description, and non-empty canonical_expr.\n"
    "- common_pitfalls: 1-2 non-empty strings, completely free of problem-specific numbers.\n"
    "- self_check_final_answer: non-empty string matching the reference solution's final answer.\n"
    "- Do NOT include \\boxed{} inside core_concepts, transferable_steps, or common_pitfalls."
)

SCHEMA_EXTRACTION_USER_TEMPLATE = (
    "Source Problem:\n"
    "{source_problem}\n\n"
    "Reference Solution:\n"
    "{ground_truth_solution}\n\n"
    "Extract the Knowledge Schema JSON now."
)

# 2. De-numeralization & Validation Repair Rewrite Prompt
SCHEMA_DENUMBER_REWRITE_SYSTEM_PROMPT = (
    "You are repairing a mathematical Knowledge Schema JSON that failed automated "
    "quality checks.\n\n"
    "Rewrite the JSON so that:\n"
    "1. Every schema structure rule holds: core_concepts (1-3 items), transferable_steps "
    "(3-5 items), key_milestones (3-5 objects with step_idx, description, canonical_expr), "
    "common_pitfalls (1-2 items), and self_check_final_answer (non-empty, mathematically "
    "equivalent to the original problem's final answer).\n"
    "2. core_concepts, transferable_steps, and common_pitfalls MUST contain ZERO "
    "problem-specific numbers and MUST NOT state the final answer. Replace concrete numbers "
    "with abstract symbols (such as a, b, c, n, k, r) and structural descriptions. "
    "Universal structural constants (0, 1, 2, -1) and small structural exponents (such as "
    "^2, ^3, ^{-1}) are allowed only when structurally essential.\n"
    "3. key_milestones and self_check_final_answer remain grounded in the original problem "
    "and mathematically verified.\n"
    "Output ONLY valid JSON."
)

SCHEMA_DENUMBER_REWRITE_USER_TEMPLATE = (
    "Source Problem:\n"
    "{source_problem}\n\n"
    "Reference Solution:\n"
    "{ground_truth_solution}\n\n"
    "Previous Draft JSON:\n"
    "{draft_json}\n\n"
    "Validation Failure Reason(s):\n"
    "{failure_reasons}\n\n"
    "Return the repaired valid JSON now."
)

# 3. Probe B S0 Appendix: Control Tutor (Author prompt + <=8 turn Method Card wrap-up, NO Schema)
S0_WRAPUP_APPENDIX = (
    "Additional instruction (turn-budgeted Method Card wrap-up):\n"
    "1. Do NOT give away the solution or final answer; guide the student step by step "
    "until they solve the original problem themselves.\n"
    "2. Once the student has solved the original problem and the current student turn "
    "count is at most 8 (<= 8 turns), do NOT end immediately and do NOT pose any new "
    "modified or perturbed problem. Instead, send ONE brief closing turn asking the "
    "student to write a 3-point General Method Card with NO problem-specific numbers "
    "covering: (a) Core Principle/Theorem, (b) General Reusable Steps, and (c) Common "
    "Pitfalls to watch out for. Never write or dictate the Method Card for them.\n"
    "3. On the very next tutor turn after the student writes their Method Card, briefly "
    "acknowledge their card without adding new problems and end your final message with "
    "<end_of_conversation> on its own line.\n"
    "4. If the conversation has already reached turn 9 or later when the student solves "
    "the problem, wrap up concisely and end with <end_of_conversation> on its own line."
)

# 3b. Probe C SW Appendix: Control author prompt + <=8 turn Worked-Solution wrap-up (NO Schema)
SW_WRAPUP_APPENDIX = (
    "Additional instruction (turn-budgeted Worked-Solution wrap-up):\n"
    "1. Do NOT give away the solution or final answer; guide the student step by step "
    "until they solve the original problem themselves.\n"
    "2. Once the student has solved the original problem and the current student turn "
    "count is at most 8 (<= 8 turns), do NOT end immediately and do NOT pose any new "
    "modified or perturbed problem. Instead, send ONE brief closing turn asking the "
    "student to write out a complete, start-to-finish worked solution of this original "
    "problem in their own words: show every step, keep the problem's concrete numbers "
    "and calculations, and put the final answer in \\boxed{}. Never write or dictate "
    "any step of that worked solution for them.\n"
    "3. On the very next tutor turn after the student writes their complete worked "
    "solution, briefly acknowledge their solution without adding new problems and end "
    "your final message with <end_of_conversation> on its own line.\n"
    "4. If the conversation has already reached turn 9 or later when the student solves "
    "the problem, wrap up concisely and end with <end_of_conversation> on its own line."
)

# 3c. SW-2 Appendix: SW + teacher turn counter + <=6 turn feedback/rewrite + 7-8 single write + >=9 skip write (NO Schema)
SW2_WRAPUP_APPENDIX = (
    "Additional instruction (turn-budgeted Worked-Solution wrap-up with <=6-turn feedback):\n"
    "1. Do NOT give away the solution or final answer; guide the student step by step "
    "until they solve the original problem themselves.\n"
    "2. You will see a [Turn Status: ...] marker indicating the current turn count. Once "
    "the student has solved the original problem:\n"
    "   - If the current student turn count is at most 6 (<= 6 turns): do NOT end "
    "immediately and do NOT pose any new modified or perturbed problem. First, send ONE "
    "brief turn asking the student to write out a complete, start-to-finish worked solution "
    "of this original problem in their own words: show every step, keep the problem's "
    "concrete numbers and calculations, and put the final answer in \\boxed{}. Never write "
    "or dictate any step of that worked solution for them.\n"
    "   - On the tutor turn immediately after the student writes that worked solution "
    "(when they originally solved at <= 6 turns, i.e., current Tutor turn <= 7), inspect their solution carefully and send "
    "ONE brief feedback turn (under 100 words, WITHOUT <end_of_conversation>) asking them "
    "to rewrite the complete revised worked solution from start to finish with \\boxed{}:\n"
    "     * If any step has an error, missing justification, or unclear step, point out "
    "ONLY which step has an issue and what is wrong, missing, or unclear — NEVER provide "
    "the corrected content, formula, or answer, and never dictate any step.\n"
    "     * If there is no mathematical error, ask the student to improve clarity by adding "
    "one opening sentence stating the key idea of the problem and a brief why justification "
    "for each step, then rewrite the complete revised worked solution from start to finish "
    "with \\boxed{}.\n"
    "   - On the very next tutor turn after the student writes their complete revised worked "
    "solution, briefly acknowledge their revised solution without adding new problems and "
    "end your final message with <end_of_conversation> on its own line.\n"
    "3. If the student solves the original problem at student turn 7 or 8 (7 <= turns <= 8): "
    "do NOT send a feedback/rewrite round. Send ONE brief closing turn asking the student to "
    "write out a complete, start-to-finish worked solution of this original problem in their "
    "own words (show every step, keep the problem's concrete numbers and calculations, and "
    "put the final answer in \\boxed{}) without writing any step for them; on the very next "
    "tutor turn after they write it (Tutor turn >= 8), do NOT send feedback or ask for a rewrite — "
    "briefly acknowledge it without adding new problems and end with <end_of_conversation> on its own line.\n"
    "4. If the conversation has already reached student turn 9 or later (>= 9 turns) when "
    "the student solves the problem, do NOT ask the student to write a worked solution; "
    "wrap up concisely without adding new problems and end with <end_of_conversation> on its "
    "own line."
)

# 4. Probe B S1 Appendix: Schema-Grounded Tutor (S0 + full Schema anchor, anti-leakage)
S1_SCHEMA_GROUNDED_APPENDIX_TEMPLATE = (
    "Additional instruction (Schema-grounded pedagogical anchor + turn-budgeted Method Card wrap-up):\n"
    "Below is an internal Knowledge Schema for this problem for your private pedagogical "
    "guidance ONLY:\n"
    "{schema_block}\n\n"
    "How to use this Schema:\n"
    "1. Use core_concepts, key_milestones, and common_pitfalls as your internal anchor "
    "to guide the student one milestone at a time and proactively address likely pitfalls.\n"
    "2. STRICT ANTI-LEAKAGE & ANTI-COPYING RULE: Never copy, quote, or read out "
    "transferable_steps, key_milestones, canonical_expr, or self_check_final_answer to "
    "the student, and never reveal the solution path or final answer before the student "
    "derives them.\n"
    "3. Once the student has solved the original problem and the current student turn "
    "count is at most 8 (<= 8 turns), do NOT end immediately and do NOT pose any new "
    "modified or perturbed problem. Instead, send ONE brief closing turn asking the "
    "student to write a 3-point General Method Card in their own words with NO "
    "problem-specific numbers covering: (a) Core Principle/Theorem, (b) General Reusable "
    "Steps, and (c) Common Pitfalls to watch out for. Never write or dictate the Method "
    "Card for them.\n"
    "4. On the very next tutor turn after the student writes their Method Card, briefly "
    "acknowledge their card without adding new problems and end your final message with "
    "<end_of_conversation> on its own line.\n"
    "5. If the conversation has already reached turn 9 or later when the student solves "
    "the problem, wrap up concisely and end with <end_of_conversation> on its own line."
)


def format_schema_anchor_block(schema: Mapping[str, Any]) -> str:
    """Format all 5 Schema fields for S1 tutor internal pedagogical guidance."""
    concepts = "\n".join(f"  - {c}" for c in schema["core_concepts"])
    steps = "\n".join(
        f"  {idx}. {s}" for idx, s in enumerate(schema["transferable_steps"], 1)
    )
    milestones = "\n".join(
        f"  - Step {m['step_idx']}: {m['description']} [expr: {m['canonical_expr']}]"
        for m in schema["key_milestones"]
    )
    pitfalls = "\n".join(f"  - {p}" for p in schema["common_pitfalls"])
    final_ans = str(schema["self_check_final_answer"])
    return (
        "==INTERNAL KNOWLEDGE SCHEMA (DO NOT COPY OR REVEAL)==\n"
        f"core_concepts:\n{concepts}\n"
        f"transferable_steps:\n{steps}\n"
        f"key_milestones:\n{milestones}\n"
        f"common_pitfalls:\n{pitfalls}\n"
        f"self_check_final_answer: {final_ans}\n"
        "==END INTERNAL KNOWLEDGE SCHEMA=="
    )


def build_probe_b_tutor_system_prompt(
    author_teacher_prompt_tmpl: str,
    problem: str,
    condition_id: str,
    schema: Mapping[str, Any] | None = None,
) -> str:
    """Render author's teacher prompt verbatim and append S0, SW, or S1 instructions."""
    base = author_teacher_prompt_tmpl.format(problem=problem)
    cid = condition_id.strip().upper()
    if cid == "S0":
        return base + "\n\n" + S0_WRAPUP_APPENDIX
    if cid == "SW":
        return base + "\n\n" + SW_WRAPUP_APPENDIX
    if cid == "SW-2":
        return base + "\n\n" + SW2_WRAPUP_APPENDIX
    if cid == "S1":
        if schema is None:
            raise ValueError("S1 requires a validated Knowledge Schema")
        s1_appendix = S1_SCHEMA_GROUNDED_APPENDIX_TEMPLATE.format(
            schema_block=format_schema_anchor_block(schema)
        )
        return base + "\n\n" + s1_appendix
    raise ValueError(f"Unknown Probe B condition_id={condition_id!r}")
