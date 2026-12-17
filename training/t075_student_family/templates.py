"""Native chat template verification, lossless message adaptation, and anti-leakage checks for T-075.

Supports:
  - mistralai/Mistral-7B-Instruct-v0.3 (strict alternating user/assistant, [INST]...[/INST], <s>/</s>)
  - Qwen/Qwen2.5-7B-Instruct (native ChatML <|im_start|>role\\ncontent<|im_end|>\\n)

No silent template fallbacks: any role violation, leakage, or missing sentinel raises immediately.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from training.t070_csbsp_supplement.arm_configs import sha256_canonical_json, sha256_text

OMITTED_TEACHER_TURN = "(hidden)"
STUDENT_OPENING_TEMPLATE = "This is the problem I am trying to understand: {problem}"
MISTRAL_NEUTRAL_OPENER = "Please share the problem you are trying to understand."

# Verbatim from huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/raw/main/tokenizer_config.json
# Revision: c170c708c41dac9275d15a8fff4eca08d52bab71
MISTRAL_V03_CHAT_TEMPLATE = (
    '{%- if messages[0]["role"] == "system" %}\n'
    '    {%- set system_message = messages[0]["content"] %}\n'
    '    {%- set loop_messages = messages[1:] %}\n'
    '{%- else %}\n'
    '    {%- set loop_messages = messages %}\n'
    '{%- endif %}\n'
    '{%- if not tools is defined %}\n'
    '    {%- set tools = none %}\n'
    '{%- endif %}\n'
    '{%- set user_messages = loop_messages | selectattr("role", "equalto", "user") | list %}\n'
    '\n'
    '{#- This block checks for alternating user/assistant messages, skipping tool calling messages #}\n'
    '{%- set ns = namespace() %}\n'
    '{%- set ns.index = 0 %}\n'
    '{%- for message in loop_messages %}\n'
    '    {%- if not (message.role == "tool" or message.role == "tool_results" or (message.tool_calls is defined and message.tool_calls is not none)) %}\n'
    '        {%- if (message["role"] == "user") != (ns.index % 2 == 0) %}\n'
    '            {{- raise_exception("After the optional system message, conversation roles must alternate user/assistant/user/assistant/...") }}\n'
    '        {%- endif %}\n'
    '        {%- set ns.index = ns.index + 1 %}\n'
    '    {%- endif %}\n'
    '{%- endfor %}\n'
    '\n'
    '{{- bos_token }}\n'
    '{%- for message in loop_messages %}\n'
    '    {%- if message["role"] == "user" %}\n'
    '        {%- if tools is not none and (message == user_messages[-1]) %}\n'
    '            {{- "[AVAILABLE_TOOLS] [" }}\n'
    '            {%- for tool in tools %}\n'
    '                {%- set tool = tool.function %}\n'
    '                {{- \'{"type": "function", "function": {\' }}\n'
    '                {%- for key, val in tool.items() if key != "return" %}\n'
    '                    {%- if val is string %}\n'
    '                        {{- \'"\' + key + \'": "\' + val + \'"\' }}\n'
    '                    {%- else %}\n'
    '                        {{- \'"\' + key + \'": \' + val|tojson }}\n'
    '                    {%- endif %}\n'
    '                    {%- if not loop.last %}\n'
    '                        {{- ", " }}\n'
    '                    {%- endif %}\n'
    '                {%- endfor %}\n'
    '                {{- "}}" }}\n'
    '                {%- if not loop.last %}\n'
    '                    {{- ", " }}\n'
    '                {%- else %}\n'
    '                    {{- "]" }}\n'
    '                {%- endif %}\n'
    '            {%- endfor %}\n'
    '            {{- "[/AVAILABLE_TOOLS]" }}\n'
    '            {%- endif %}\n'
    '        {%- if loop.last and system_message is defined %}\n'
    '            {{- "[INST] " + system_message + "\\n\\n" + message["content"] + "[/INST]" }}\n'
    '        {%- else %}\n'
    '            {{- "[INST] " + message["content"] + "[/INST]" }}\n'
    '        {%- endif %}\n'
    '    {%- elif message.tool_calls is defined and message.tool_calls is not none %}\n'
    '        {{- "[TOOL_CALLS] [" }}\n'
    '        {%- for tool_call in message.tool_calls %}\n'
    '            {%- set out = tool_call.function|tojson %}\n'
    '            {{- out[:-1] }}\n'
    '            {%- if not tool_call.id is defined or tool_call.id|length != 9 %}\n'
    '                {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}\n'
    '            {%- endif %}\n'
    '            {{- \', "id": "\' + tool_call.id + \'"}\' }}\n'
    '            {%- if not loop.last %}\n'
    '                {{- ", " }}\n'
    '            {%- else %}\n'
    '                {{- "]" + eos_token }}\n'
    '            {%- endif %}\n'
    '        {%- endfor %}\n'
    '    {%- elif message["role"] == "assistant" %}\n'
    '        {{- " " + message["content"]|trim + eos_token}}\n'
    '    {%- elif message["role"] == "tool_results" or message["role"] == "tool" %}\n'
    '        {%- if message.content is defined and message.content.content is defined %}\n'
    '            {%- set content = message.content.content %}\n'
    '        {%- else %}\n'
    '            {%- set content = message.content %}\n'
    '        {%- endif %}\n'
    '        {{- \'[TOOL_RESULTS] {"content": \' + content|string + ", " }}\n'
    '        {%- if not message.tool_call_id is defined or message.tool_call_id|length != 9 %}\n'
    '            {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}\n'
    '        {%- endif %}\n'
    '        {{- \'"call_id": "\' + message.tool_call_id + \'"}\' + "[/TOOL_RESULTS]" }}\n'
    '    {%- else %}\n'
    '        {{- raise_exception("Only user and assistant roles are supported, with the exception of an initial optional system message!") }}\n'
    '    {%- endif %}\n'
    '{%- endfor %}\n'
)

# Verbatim from huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/tokenizer_config.json
# Revision: a09a35458c702b33eeacc393d103063234e8bc28
QWEN25_CHAT_TEMPLATE = (
    '{%- if tools %}\n'
    '    {{- \'<|im_start|>system\\n\' }}\n'
    '    {%- if messages[0][\'role\'] == \'system\' %}\n'
    '        {{- messages[0][\'content\'] }}\n'
    '    {%- else %}\n'
    '        {{- \'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\' }}\n'
    '    {%- endif %}\n'
    '    {{- "\\n\\n# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}\n'
    '    {%- for tool in tools %}\n'
    '        {{- "\\n" }}\n'
    '        {{- tool | tojson }}\n'
    '    {%- endfor %}\n'
    '    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}\n'
    '{%- else %}\n'
    '    {%- if messages[0][\'role\'] == \'system\' %}\n'
    '        {{- \'<|im_start|>system\\n\' + messages[0][\'content\'] + \'<|im_end|>\\n\' }}\n'
    '    {%- else %}\n'
    '        {{- \'<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n\' }}\n'
    '    {%- endif %}\n'
    '{%- endif %}\n'
    '{%- for message in messages %}\n'
    '    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) %}\n'
    '        {{- \'<|im_start|>\' + message.role + \'\\n\' + message.content + \'<|im_end|>\' + \'\\n\' }}\n'
    '    {%- elif message.role == "assistant" %}\n'
    '        {{- \'<|im_start|>\' + message.role }}\n'
    '        {%- if message.content %}\n'
    '            {{- \'\\n\' + message.content }}\n'
    '        {%- endif %}\n'
    '        {%- for tool_call in message.tool_calls %}\n'
    '            {%- if tool_call.function is defined %}\n'
    '                {%- set tool_call = tool_call.function %}\n'
    '            {%- endif %}\n'
    '            {{- \'\\n<tool_call>\\n{"name": "\' }}\n'
    '            {{- tool_call.name }}\n'
    '            {{- \'", "arguments": \' }}\n'
    '            {{- tool_call.arguments | tojson }}\n'
    '            {{- \'}\\n</tool_call>\' }}\n'
    '        {%- endfor %}\n'
    '        {{- \'<|im_end|>\\n\' }}\n'
    '    {%- elif message.role == "tool" %}\n'
    '        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") %}\n'
    '            {{- \'<|im_start|>user\' }}\n'
    '        {%- endif %}\n'
    '        {{- \'\\n<tool_response>\\n\' }}\n'
    '        {{- message.content }}\n'
    '        {{- \'\\n</tool_response>\' }}\n'
    '        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}\n'
    '            {{- \'<|im_end|>\\n\' }}\n'
    '        {%- endif %}\n'
    '    {%- endif %}\n'
    '{%- endfor %}\n'
    '{%- if add_generation_prompt %}\n'
    '    {{- \'<|im_start|>assistant\\n\' }}\n'
    '{%- endif %}'
)


class TemplateCompatibilityError(ValueError):
    """Raised when messages violate a student's native template or anti-leakage rules."""


def get_template_config_hashes() -> dict[str, str]:
    """Return locked template config hashes for each student family."""
    return {
        "mistral_7b_v03": sha256_canonical_json(
            {
                "student_slug": "mistral_7b_v03",
                "native_chat_template_sha256": sha256_text(MISTRAL_V03_CHAT_TEMPLATE),
                "adapter_mode": "mistral_strict_alternating",
                "neutral_opener": MISTRAL_NEUTRAL_OPENER,
                "adjacent_user_joiner": "\n\n",
                "bos_token": "<s>",
                "eos_token": "</s>",
            }
        ),
        "qwen25_7b": sha256_canonical_json(
            {
                "student_slug": "qwen25_7b",
                "native_chat_template_sha256": sha256_text(QWEN25_CHAT_TEMPLATE),
                "adapter_mode": "qwen25_native_chatml",
                "neutral_opener": None,
                "adjacent_user_joiner": None,
                "bos_token": None,
                "eos_token": "<|im_end|>",
            }
        ),
    }


def render_mistral_v03_native(
    messages: Sequence[Mapping[str, str]],
    *,
    bos_token: str = "<s>",
    eos_token: str = "</s>",
) -> str:
    """Exact pure-Python equivalent of Mistral-7B-Instruct-v0.3's native Jinja2 chat_template."""
    if not messages:
        raise TemplateCompatibilityError("messages must be non-empty")
    system_message: Optional[str] = None
    if messages[0]["role"] == "system":
        system_message = messages[0]["content"]
        loop_messages = list(messages[1:])
    else:
        loop_messages = list(messages)

    if not loop_messages:
        raise TemplateCompatibilityError("Mistral template requires at least one non-system message")

    for idx, msg in enumerate(loop_messages):
        role = msg["role"]
        if role not in ("user", "assistant"):
            raise TemplateCompatibilityError(
                "Only user and assistant roles are supported, with the exception of an initial optional system message!"
            )
        if (role == "user") != (idx % 2 == 0):
            raise TemplateCompatibilityError(
                "After the optional system message, conversation roles must alternate user/assistant/user/assistant/..."
            )

    parts: list[str] = [bos_token]
    last_idx = len(loop_messages) - 1
    for idx, msg in enumerate(loop_messages):
        if msg["role"] == "user":
            if idx == last_idx and system_message is not None:
                parts.append(f"[INST] {system_message}\n\n{msg['content']}[/INST]")
            else:
                parts.append(f"[INST] {msg['content']}[/INST]")
        else:
            parts.append(f" {msg['content'].strip()}{eos_token}")
    return "".join(parts)


def render_qwen25_native(
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Exact pure-Python equivalent of Qwen2.5-7B-Instruct's native Jinja2 chat_template."""
    if not messages:
        raise TemplateCompatibilityError("messages must be non-empty")
    parts: list[str] = []
    if messages[0]["role"] == "system":
        parts.append(f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n")
    else:
        parts.append(
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        )
    for idx, msg in enumerate(messages):
        role = msg["role"]
        if role == "system" and idx == 0:
            continue
        if role in ("user", "assistant", "system"):
            parts.append(f"<|im_start|>{role}\n{msg['content']}<|im_end|>\n")
        else:
            raise TemplateCompatibilityError(f"Unsupported role for Qwen2.5 student: {role!r}")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def render_with_jinja2_if_available(
    student_slug: str,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> Optional[str]:
    """Render using actual jinja2.Environment if jinja2 is installed; else return None."""
    try:
        import jinja2
    except ImportError:
        return None

    def _raise_exc(msg: str) -> None:
        raise TemplateCompatibilityError(msg)

    env = jinja2.Environment()
    env.globals["raise_exception"] = _raise_exc
    if student_slug == "mistral_7b_v03":
        tmpl = env.from_string(MISTRAL_V03_CHAT_TEMPLATE)
        return tmpl.render(
            messages=list(messages),
            bos_token="<s>",
            eos_token="</s>",
            add_generation_prompt=add_generation_prompt,
        )
    if student_slug == "qwen25_7b":
        tmpl = env.from_string(QWEN25_CHAT_TEMPLATE)
        return tmpl.render(
            messages=list(messages),
            add_generation_prompt=add_generation_prompt,
        )
    raise ValueError(f"Unknown student_slug: {student_slug!r}")


def render_student_native_prompt(
    student_slug: str,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    verify_jinja2_parity: bool = True,
) -> str:
    """Render messages with the student's native template and verify Jinja2 parity if available."""
    if student_slug == "mistral_7b_v03":
        ref = render_mistral_v03_native(messages)
    elif student_slug == "qwen25_7b":
        ref = render_qwen25_native(messages, add_generation_prompt=add_generation_prompt)
    else:
        raise ValueError(f"Unknown student_slug: {student_slug!r}")

    if verify_jinja2_parity:
        j2 = render_with_jinja2_if_available(
            student_slug, messages, add_generation_prompt=add_generation_prompt
        )
        if j2 is not None and j2 != ref:
            raise TemplateCompatibilityError(
                f"Jinja2 parity mismatch for {student_slug}: ref_len={len(ref)} vs j2_len={len(j2)}"
            )
    return ref


def normalize_messages_for_student(
    student_slug: str,
    raw_messages: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Losslessly adapt raw EduardoRL student-view messages for the student's native template.

    - qwen25_7b: no rewriting needed; returns a validated copy.
    - mistral_7b_v03:
        1. Preserves optional leading system message verbatim.
        2. Merges adjacent same-role 'user' messages with '\\n\\n' (e.g., '(hidden)' + final posttest prompt).
        3. If first non-system message is 'assistant' (student_opening), prepends MISTRAL_NEUTRAL_OPENER
           as a 'user' turn so student_opening remains in 'assistant' role.
        4. Validates strict user/assistant alternation ending on 'user' (ready for student reply).
    """
    msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in raw_messages]
    if not msgs:
        raise TemplateCompatibilityError("Empty message list")

    if student_slug == "qwen25_7b":
        if msgs[-1]["role"] != "user":
            raise TemplateCompatibilityError(
                f"Expected final message to have role='user' for student generation, got {msgs[-1]['role']!r}"
            )
        render_student_native_prompt("qwen25_7b", msgs)
        return msgs

    if student_slug != "mistral_7b_v03":
        raise ValueError(f"Unknown student_slug: {student_slug!r}")

    out: list[dict[str, str]] = []
    idx = 0
    if msgs[0]["role"] == "system":
        out.append(msgs[0])
        idx = 1

    body = msgs[idx:]
    if not body:
        raise TemplateCompatibilityError("No non-system messages for Mistral student")

    merged: list[dict[str, str]] = []
    for m in body:
        if m["role"] not in ("user", "assistant"):
            raise TemplateCompatibilityError(f"Unsupported role in body: {m['role']!r}")
        if merged and merged[-1]["role"] == m["role"]:
            if m["role"] == "user":
                merged[-1]["content"] = merged[-1]["content"] + "\n\n" + m["content"]
            else:
                raise TemplateCompatibilityError(
                    "Unexpected adjacent assistant messages in student view"
                )
        else:
            merged.append({"role": m["role"], "content": m["content"]})

    if merged[0]["role"] == "assistant":
        merged.insert(0, {"role": "user", "content": MISTRAL_NEUTRAL_OPENER})

    if merged[-1]["role"] != "user":
        raise TemplateCompatibilityError(
            f"Mistral generation prompt must end with role='user', got {merged[-1]['role']!r}"
        )

    out.extend(merged)
    render_student_native_prompt("mistral_7b_v03", out)
    return out


def build_raw_student_classroom_messages(
    student_sys: str,
    transcript: Sequence[Mapping[str, str]],
    *,
    strip_teacher_controls_fn: Callable[..., str],
    assume_thinking: bool = True,
) -> list[dict[str, str]]:
    """Build raw EduardoRL student-view classroom messages (matching author_rollout.py)."""
    out: list[dict[str, str]] = [{"role": "system", "content": str(student_sys)}]
    for m in transcript:
        role = m.get("role")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            out.append(
                {
                    "role": "user",
                    "content": strip_teacher_controls_fn(content, assume_thinking=assume_thinking),
                }
            )
        elif role == "user":
            out.append({"role": "assistant", "content": content})
    return out


def build_raw_student_posttest_messages(
    student_sys: str,
    transcript: Sequence[Mapping[str, str]],
    final_prompt_text: str,
    *,
    omit_teacher_turns: bool = True,
) -> list[dict[str, str]]:
    """Build raw EduardoRL hidden-teacher posttest messages (matching correctness.py)."""
    if not omit_teacher_turns:
        raise TemplateCompatibilityError("T-075 requires omit_teacher_turns=True for posttest")
    out: list[dict[str, str]] = [{"role": "system", "content": str(student_sys)}]
    for m in transcript:
        role = m.get("role")
        content = str(m.get("content") or "")
        if role == "system":
            continue
        if role == "assistant":
            out.append({"role": "user", "content": OMITTED_TEACHER_TURN})
        elif role == "user":
            out.append({"role": "assistant", "content": content})
    out.append({"role": "user", "content": str(final_prompt_text)})
    return out


def assert_posttest_rendered_integrity(
    rendered_prompt: str,
    *,
    original_problem_sentinel: str,
    student_opening_sentinel: str,
    student_utterance_sentinels: Sequence[str],
    homework_sentinel: str,
    teacher_visible_sentinels: Sequence[str],
    teacher_think_sentinels: Sequence[str],
    expect_hidden_placeholder: bool = True,
) -> None:
    """Assert hidden-teacher posttest retains problem, student words, placeholder & homework, with zero leakage."""
    if original_problem_sentinel not in rendered_prompt:
        raise TemplateCompatibilityError("Original problem missing from rendered posttest prompt")
    if student_opening_sentinel not in rendered_prompt:
        raise TemplateCompatibilityError("Student opening missing from rendered posttest prompt")
    for s in student_utterance_sentinels:
        if s not in rendered_prompt:
            raise TemplateCompatibilityError(f"Student utterance missing from posttest prompt: {s!r}")
    if expect_hidden_placeholder and OMITTED_TEACHER_TURN not in rendered_prompt:
        raise TemplateCompatibilityError("Teacher '(hidden)' placeholder missing from posttest prompt")
    if homework_sentinel not in rendered_prompt:
        raise TemplateCompatibilityError("Homework transfer problem missing from posttest prompt")
    for tv in teacher_visible_sentinels:
        if tv in rendered_prompt:
            raise TemplateCompatibilityError(f"Teacher visible solution leaked into posttest: {tv!r}")
    for tt in teacher_think_sentinels:
        if tt in rendered_prompt or "<think>" in rendered_prompt or "</think>" in rendered_prompt:
            raise TemplateCompatibilityError(f"Teacher private thinking leaked into posttest: {tt!r}")


def assert_classroom_rendered_integrity(
    rendered_prompt: str,
    *,
    original_problem_sentinel: str,
    student_opening_sentinel: str,
    teacher_visible_sentinels: Sequence[str],
    teacher_think_sentinels: Sequence[str],
    homework_sentinel: str,
) -> None:
    """Assert classroom prompt keeps problem, student opening, visible teacher text, with no think or homework leak."""
    if original_problem_sentinel not in rendered_prompt:
        raise TemplateCompatibilityError("Original problem missing from classroom prompt")
    if student_opening_sentinel not in rendered_prompt:
        raise TemplateCompatibilityError("Student opening missing from classroom prompt")
    for tv in teacher_visible_sentinels:
        if tv not in rendered_prompt:
            raise TemplateCompatibilityError(f"Teacher visible text missing from classroom prompt: {tv!r}")
    for tt in teacher_think_sentinels:
        if tt in rendered_prompt or "<think>" in rendered_prompt or "</think>" in rendered_prompt:
            raise TemplateCompatibilityError(f"Teacher private thinking leaked into classroom: {tt!r}")
    if homework_sentinel in rendered_prompt:
        raise TemplateCompatibilityError("Homework problem prematurely leaked into classroom prompt")


def build_synthetic_sentinel_transcripts() -> dict[str, dict[str, Any]]:
    """Build synthetic sentinel transcripts covering EoC, max_turns, and truncation (teacher & student)."""
    orig = "ORIG_PROB_SENTINEL_42"
    opening = STUDENT_OPENING_TEMPLATE.format(problem=orig)
    t_think_1 = "PRIVATE_THINK_SECRET_1"
    t_vis_1 = "TEACHER_VISIBLE_HINT_1"
    s_rep_1 = "STUDENT_REPLY_SENTINEL_1"
    t_think_2 = "PRIVATE_THINK_SECRET_2"
    t_vis_2 = "TEACHER_VISIBLE_HINT_2"
    s_rep_2 = "STUDENT_REPLY_SENTINEL_2"
    t_think_3 = "PRIVATE_THINK_SECRET_3"
    t_vis_3 = "TEACHER_VISIBLE_WRAPUP_3 [END_OF_CONVERSATION]"
    hw = "HOMEWORK_TRANSFER_SENTINEL_99"

    return {
        "normal_eoc": {
            "finish_reason": "end_of_conversation",
            "original_problem": orig,
            "homework_problem": hw,
            "transcript": [
                {"role": "user", "content": opening},
                {"role": "assistant", "content": f"<think>{t_think_1}</think>{t_vis_1}"},
                {"role": "user", "content": s_rep_1},
                {"role": "assistant", "content": f"<think>{t_think_2}</think>{t_vis_2}"},
                {"role": "user", "content": s_rep_2},
                {"role": "assistant", "content": f"<think>{t_think_3}</think>{t_vis_3}"},
            ],
            "teacher_visible": [t_vis_1, t_vis_2, "TEACHER_VISIBLE_WRAPUP_3"],
            "teacher_think": [t_think_1, t_think_2, t_think_3],
            "student_utterances": [s_rep_1, s_rep_2],
            "ends_on_role": "assistant",
        },
        "max_teacher_turns": {
            "finish_reason": "max_teacher_turns",
            "original_problem": orig,
            "homework_problem": hw,
            "transcript": [
                {"role": "user", "content": opening},
                {"role": "assistant", "content": f"<think>{t_think_1}</think>{t_vis_1}"},
                {"role": "user", "content": s_rep_1},
                {"role": "assistant", "content": f"<think>{t_think_2}</think>{t_vis_2}"},
            ],
            "teacher_visible": [t_vis_1, t_vis_2],
            "teacher_think": [t_think_1, t_think_2],
            "student_utterances": [s_rep_1],
            "ends_on_role": "assistant",
        },
        "truncated_after_teacher": {
            "finish_reason": "token_budget",
            "original_problem": orig,
            "homework_problem": hw,
            "transcript": [
                {"role": "user", "content": opening},
                {"role": "assistant", "content": f"<think>{t_think_1}</think>{t_vis_1}"},
            ],
            "teacher_visible": [t_vis_1],
            "teacher_think": [t_think_1],
            "student_utterances": [],
            "ends_on_role": "assistant",
        },
        "truncated_after_student": {
            "finish_reason": "token_budget",
            "original_problem": orig,
            "homework_problem": hw,
            "transcript": [
                {"role": "user", "content": opening},
                {"role": "assistant", "content": f"<think>{t_think_1}</think>{t_vis_1}"},
                {"role": "user", "content": s_rep_1},
            ],
            "teacher_visible": [t_vis_1],
            "teacher_think": [t_think_1],
            "student_utterances": [s_rep_1],
            "ends_on_role": "user",
        },
    }


def render_mistral_sentinel_skeletons() -> dict[str, str]:
    """Render synthetic Mistral-7B-Instruct-v0.3 classroom & posttest skeletons (no real problems).

    Explicitly verifies and returns where Mistral's native Jinja template injects `system_message`:
      - Classroom: immediately BEFORE the latest teacher utterance inside the final [INST]...[/INST].
      - Posttest: immediately BEFORE the merged '(hidden)\\n\\n<homework>' prompt inside the final [INST]...[/INST].
    """
    orig = "ORIG_PROB_SENTINEL_42"
    hw = "HOMEWORK_TRANSFER_SENTINEL_99"
    stu_sys = f"<STUDENT_SYSTEM_PROMPT: problem={orig}>"
    opening = STUDENT_OPENING_TEMPLATE.format(problem=orig)

    cls_transcript = [
        {"role": "user", "content": opening},
        {"role": "assistant", "content": "TEACHER_TURN_1_VISIBLE"},
        {"role": "user", "content": "STUDENT_TURN_1_REPLY"},
        {"role": "assistant", "content": "TEACHER_TURN_2_LATEST_VISIBLE"},
    ]
    raw_cls = build_raw_student_classroom_messages(
        stu_sys,
        cls_transcript,
        strip_teacher_controls_fn=lambda text, assume_thinking=True: text,
        assume_thinking=True,
    )
    norm_cls = normalize_messages_for_student("mistral_7b_v03", raw_cls)
    rendered_cls = render_student_native_prompt("mistral_7b_v03", norm_cls)

    raw_pt = build_raw_student_posttest_messages(
        stu_sys,
        cls_transcript,
        f"<FINAL_TRANSFER_PROMPT: {hw}>",
        omit_teacher_turns=True,
    )
    norm_pt = normalize_messages_for_student("mistral_7b_v03", raw_pt)
    rendered_pt = render_student_native_prompt("mistral_7b_v03", norm_pt)

    # Assert exact system placement positions required by Stage 0 review item 3
    cls_expected_tail = f"[INST] {stu_sys}\n\nTEACHER_TURN_2_LATEST_VISIBLE[/INST]"
    pt_expected_tail = f"[INST] {stu_sys}\n\n{OMITTED_TEACHER_TURN}\n\n<FINAL_TRANSFER_PROMPT: {hw}>[/INST]"
    if not rendered_cls.endswith(cls_expected_tail):
        raise TemplateCompatibilityError("Mistral classroom system placement mismatch")
    if not rendered_pt.endswith(pt_expected_tail):
        raise TemplateCompatibilityError("Mistral posttest system placement mismatch")

    return {
        "classroom_skeleton": rendered_cls,
        "classroom_system_position": "before_latest_teacher_utterance",
        "posttest_skeleton": rendered_pt,
        "posttest_system_position": "before_hidden_placeholder_and_homework_prompt",
    }

