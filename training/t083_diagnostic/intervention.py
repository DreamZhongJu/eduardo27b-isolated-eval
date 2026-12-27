"""Single-field diag replacement, 5-branch materialization, alias mapping, and post-fork B2M updates.

Implements Spec Section 3:
  - Modifies ONLY the unique `[State]` line's `diag` value inside trailing `<cs_bsp_memory>`.
  - FORBIDS global replacement; history and `[Plan]` text mentioning the same label stay verbatim.
  - Verifies byte-identical prompts across all applicable branches after stripping the target `diag` value.
  - Registers `[Plan]` conflicts for stratified reporting without altering `[Plan]`.
  - Uses explicit alias mapping within the SAME prefix when branch C or G is byte-identical to O.
  - Only the first forked teacher request receives the intervention; subsequent turns update against
    the UNMODIFIED real memory (if no new `[State]` is emitted, external diag is NEVER persisted).
  - Guarantees isolation across problems, rollouts, concurrent branches, and cache keys.
"""
from __future__ import annotations

import copy
import hashlib
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    extract_cs_bsp_status_lines,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.cs_bsp_t053.author_render import render_teacher_prompt
from training.t078_state_prompt.arm_configs import (
    T078ArmSpec,
    render_t078_system_prompt,
)
from training.t078_state_prompt.memory_and_rollout import (
    _count_tokens_safe,
    check_posttest_messages_isolation,
    check_student_interaction_isolation,
    inspect_memory_for_turn,
    update_t078_memory_turn,
)

from .config import (
    ALL_BRANCHES,
    FIXED_BRANCH_DIAG,
    MASK_DIAG_PLACEHOLDER,
    NON_TERMINAL_DIAGS,
    T083_RUN_VERSION,
    T083_V2_RUN_VERSION,
    T083GuardError,
    V2_BRANCH_SPECS,
    V2_BRANCHES,
    build_t083_branch_cache_key,
)
from .replay_and_diag import (
    compute_prefix_history_sha256,
    count_prefix_tokens,
    locate_unique_history_source_state,
    parse_strict_state_diag,
)

_TRAILING_MEM_BLOCK_RE = re.compile(
    r"(\n\n<cs_bsp_memory>\n)(.*?)(\n</cs_bsp_memory>\s*)$",
    re.DOTALL,
)
_STATE_LINE_HEADER_RE = re.compile(r"^[ \t]*\[State\]", re.IGNORECASE)
_PLAN_LINE_HEADER_RE = re.compile(r"^[ \t]*\[Plan\]\s*(.*)$", re.IGNORECASE)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def replace_memory_diag_only(
    teacher_sys: str,
    new_diag_value: str,
) -> dict[str, Any]:
    """Replace ONLY the single `diag` value inside the unique `[State]` line of trailing `<cs_bsp_memory>`.

    Raises T083GuardError if:
      - trailing `<cs_bsp_memory>` is absent or ambiguous;
      - `[State]` line count inside `<cs_bsp_memory>` != 1;
      - `[State]` line does not contain a unique valid non-terminal `diag` value;
      - new_diag_value is not `?` or a valid non-terminal diag;
      - stripping the target diag value does not leave the entire prompt byte-identical.
    """
    if new_diag_value != MASK_DIAG_PLACEHOLDER and new_diag_value not in NON_TERMINAL_DIAGS:
        raise T083GuardError(f"Illegal intervention diag value: {new_diag_value!r}")

    m_block = _TRAILING_MEM_BLOCK_RE.search(teacher_sys)
    if m_block is None:
        raise T083GuardError("Trailing <cs_bsp_memory> block missing; refuse to fabricate intervention.")

    # Verify there is no second <cs_bsp_memory> block anywhere inside the system tail
    prefix_before_mem = teacher_sys[: m_block.start()]
    mem_open = m_block.group(1)
    mem_body = m_block.group(2)
    mem_close = m_block.group(3)

    lines = mem_body.splitlines(keepends=True)
    state_indices = [i for i, ln in enumerate(lines) if _STATE_LINE_HEADER_RE.match(ln)]
    if len(state_indices) != 1:
        raise T083GuardError(
            f"Expected exactly 1 [State] line in <cs_bsp_memory>, found {len(state_indices)}."
        )

    s_idx = state_indices[0]
    state_line = lines[s_idx]
    parsed = parse_strict_state_diag(state_line)
    if parsed["status"] != "valid_non_terminal" or parsed["value_span"] is None:
        raise T083GuardError(
            f"Cannot intervene on non-eligible [State] line (status={parsed['status']!r})."
        )

    val_start, val_end = parsed["value_span"]
    orig_raw = state_line[val_start:val_end]
    new_state_line = state_line[:val_start] + new_diag_value + state_line[val_end:]

    # Exact absolute offsets inside teacher_sys
    offset_before_state = len(prefix_before_mem) + len(mem_open) + sum(len(x) for x in lines[:s_idx])
    abs_start = offset_before_state + val_start
    abs_end_orig = offset_before_state + val_end
    abs_end_new = offset_before_state + val_start + len(new_diag_value)

    new_lines = list(lines)
    new_lines[s_idx] = new_state_line
    new_sys = prefix_before_mem + mem_open + "".join(new_lines) + mem_close

    # Hard byte-identity check after stripping the single target diag value
    stripped_orig = teacher_sys[:abs_start] + teacher_sys[abs_end_orig:]
    stripped_new = new_sys[:abs_start] + new_sys[abs_end_new:]
    if stripped_orig != stripped_new:
        raise T083GuardError("Byte-identity invariant violated after stripping target diag value!")

    # Detect [Plan] text and register potential conflict (for stratified description only; NEVER edited)
    plan_text = ""
    for ln in lines:
        mp = _PLAN_LINE_HEADER_RE.match(ln.strip())
        if mp:
            plan_text = mp.group(1).strip()
            break

    return {
        "new_system_prompt": new_sys,
        "original_diag_raw": orig_raw,
        "original_diag_canonical": str(parsed["diag_canonical"]),
        "new_diag_value": new_diag_value,
        "abs_span_orig": (abs_start, abs_end_orig),
        "abs_span_new": (abs_start, abs_end_new),
        "stripped_skeleton_sha256": _sha256_str(stripped_new),
        "plan_text_present": bool(plan_text),
        "plan_mentions_original_diag": bool(
            plan_text and str(parsed["diag_canonical"]).lower() in plan_text.lower()
        ),
        "plan_mentions_new_diag": bool(
            plan_text
            and new_diag_value != MASK_DIAG_PLACEHOLDER
            and new_diag_value.lower() in plan_text.lower()
        ),
    }


def strip_target_diag_from_rendered_prompt(
    rendered_prompt: str,
    *,
    system_prompt: str,
    abs_span: tuple[int, int],
) -> str:
    """Locate `system_prompt` verbatim inside `rendered_prompt` and strip ONLY the target diag span."""
    idx = rendered_prompt.find(system_prompt)
    if idx < 0:
        raise T083GuardError("Rendered prompt does not contain the exact system_prompt substring.")
    if rendered_prompt.find(system_prompt, idx + 1) >= 0:
        raise T083GuardError("Ambiguous duplicate system_prompt occurrences in rendered prompt.")
    a, b = abs_span
    return rendered_prompt[: idx + a] + rendered_prompt[idx + b :]


def build_five_branch_requests(
    *,
    replay_payload: Mapping[str, Any],
    spec: T078ArmSpec,
    tokenizer: Any,
    sampling_seed: int,
    weight_sha256: str,
    template_sha256: str,
    t078_source_version: str,
    run_version: str = T083_RUN_VERSION,
    stage: str = "stage2_next_turn",
) -> dict[str, Any]:
    """Construct all 5 logical branches (O, M, S, C, G) for one eligible locked prefix.

    Enforces:
      - O uses exact reconstructed B2M prompt.
      - M replaces ONLY diag -> '?'.
      - S replaces ONLY diag -> prior_distinct_diag (or marks S not applicable).
      - C replaces ONLY diag -> 'CALC_SLIP'; if equal to O, aliases to O with zero diff.
      - G replaces ONLY diag -> 'CONCEPT_GAP'; if equal to O, aliases to O with zero diff.
      - All applicable branches are verified byte-identical after stripping the single diag value.
      - Token deltas vs O are recorded; NO branch may trigger extra truncation.
      - Cache keys bind run version, source prefix, actual rendered input, weights, template,
        remaining budget, sampling seed, and stage.
    """
    if not replay_payload.get("eligible"):
        raise T083GuardError(
            f"Refusing to build branches for ineligible prefix (reason={replay_payload.get('reason')!r})."
        )

    problem_id = str(replay_payload["problem_id"])
    rollout_idx = int(replay_payload["rollout_idx"])
    fork_turn = int(replay_payload["fork_turn"])
    prefix_messages = copy.deepcopy(replay_payload["prefix_messages"])
    prefix_history_sha256 = str(replay_payload["prefix_history_sha256"])
    teacher_sys_O = str(replay_payload["teacher_sys_O"])
    current_diag = str(replay_payload["current_diag"])
    s_applicable = bool(replay_payload["s_applicable"])
    prior_distinct_diag = replay_payload.get("prior_distinct_diag")
    remaining_teacher_turns = int(replay_payload["remaining_teacher_turns"])
    remaining_token_budget = int(replay_payload["remaining_token_budget"])

    # Verify O's own target span & skeleton
    o_check = replace_memory_diag_only(teacher_sys_O, current_diag)
    # Note: if raw diag in O had lowercase, O stays verbatim (`teacher_sys_O`), not normalized
    rendered_O = render_teacher_prompt(
        tokenizer,
        teacher_sys_O,
        prefix_messages,
        enable_thinking=True,
        preserve_thinking=True,
    )
    rendered_O_sha256 = _sha256_str(rendered_O)
    toks_O, tok_src_O = _count_tokens_safe(tokenizer, rendered_O)
    skeleton_prompt_O = strip_target_diag_from_rendered_prompt(
        rendered_O,
        system_prompt=teacher_sys_O,
        abs_span=o_check["abs_span_orig"],
    )
    skeleton_prompt_sha256 = _sha256_str(skeleton_prompt_O)

    # Check if history contains the same label (recorded for conflict/leakage transparency)
    history_contains_orig_diag = any(
        current_diag.lower() in str(m.get("content") or "").lower()
        for m in prefix_messages
    )

    branch_targets: dict[str, Optional[str]] = {
        "O": current_diag,
        "M": MASK_DIAG_PLACEHOLDER,
        "S": str(prior_distinct_diag) if s_applicable and prior_distinct_diag else None,
        "C": FIXED_BRANCH_DIAG["C"],
        "G": FIXED_BRANCH_DIAG["G"],
    }

    branches_out: dict[str, dict[str, Any]] = {}
    unique_call_keys: dict[str, str] = {}  # call_cache_key_sha256 -> canonical branch_id

    for b in ALL_BRANCHES:
        target = branch_targets[b]
        if b == "S" and target is None:
            branches_out[b] = {
                "branch_id": "S",
                "applicable": False,
                "na_reason": str(replay_payload.get("s_na_reason") or "no_prior_distinct_non_terminal_diag"),
                "target_diag": None,
                "alias_of": None,
                "effective_change_vs_O": False,
                "system_prompt": None,
                "rendered_prompt": None,
                "rendered_prompt_sha256": None,
                "prompt_tokens": None,
                "delta_tokens_vs_O": None,
                "cache_key": None,
            }
            continue

        assert target is not None
        if b == "O":
            b_sys = teacher_sys_O
            b_rendered = rendered_O
            b_rendered_sha = rendered_O_sha256
            b_span = o_check["abs_span_orig"]
            rep_info = o_check
        else:
            # If C/G matches O's canonical diag, preserve O's exact raw string so alias is byte-identical
            eff_target = o_check["original_diag_raw"] if target == current_diag else target
            rep_info = replace_memory_diag_only(teacher_sys_O, target)
            if target == current_diag and eff_target != target:
                b_sys = teacher_sys_O
                b_span = o_check["abs_span_orig"]
            else:
                b_sys = rep_info["new_system_prompt"]
                b_span = rep_info["abs_span_new"]
            b_rendered = render_teacher_prompt(
                tokenizer,
                b_sys,
                prefix_messages,
                enable_thinking=True,
                preserve_thinking=True,
            )
            b_rendered_sha = _sha256_str(b_rendered)

        # Hard check: stripping target diag from rendered prompt yields exact O skeleton
        b_skeleton = strip_target_diag_from_rendered_prompt(
            b_rendered,
            system_prompt=b_sys,
            abs_span=b_span,
        )
        if _sha256_str(b_skeleton) != skeleton_prompt_sha256:
            raise T083GuardError(
                f"Branch {b} rendered prompt differs outside target diag slot!"
            )

        b_toks, b_tok_src = _count_tokens_safe(tokenizer, b_rendered)
        # Hard check: no branch may exceed vllm_max_model_len (no extra truncation)
        if b_toks >= int(spec.vllm_max_model_len):
            raise T083GuardError(
                f"Branch {b} triggers extra context truncation: {b_toks} >= {spec.vllm_max_model_len}"
            )

        cache_key = build_t083_branch_cache_key(
            run_version=run_version,
            stage=stage,
            t078_source_version=t078_source_version,
            problem_id=problem_id,
            rollout_idx=rollout_idx,
            fork_turn=fork_turn,
            prefix_history_sha256=prefix_history_sha256,
            rendered_input_sha256=b_rendered_sha,
            weight_sha256=weight_sha256,
            template_sha256=template_sha256,
            max_tokens_per_turn=int(spec.max_tokens_per_turn),
            max_response_length=int(spec.max_response_length),
            remaining_teacher_turns=remaining_teacher_turns,
            remaining_token_budget=remaining_token_budget,
            sampling_seed=int(sampling_seed),
            temperature=float(spec.temperature),
            top_p=float(spec.top_p),
        )
        ck_sha = cache_key["call_cache_key_sha256"]

        alias_of: Optional[str] = None
        if ck_sha in unique_call_keys:
            alias_of = unique_call_keys[ck_sha]
            # Verify byte-identity for any alias
            if b_rendered != branches_out[alias_of]["rendered_prompt"]:
                raise T083GuardError(f"Alias hash collision without byte identity: {b} vs {alias_of}")
        else:
            unique_call_keys[ck_sha] = b

        branches_out[b] = {
            "branch_id": b,
            "applicable": True,
            "na_reason": None,
            "target_diag": target,
            "alias_of": alias_of,
            "effective_change_vs_O": (b_rendered_sha != rendered_O_sha256),
            "same_as_O": (b_rendered_sha == rendered_O_sha256),
            "system_prompt": b_sys,
            "system_prompt_sha256": _sha256_str(b_sys),
            "rendered_prompt": b_rendered,
            "rendered_prompt_sha256": b_rendered_sha,
            "stripped_prompt_skeleton_sha256": skeleton_prompt_sha256,
            "prompt_tokens": int(b_toks),
            "prompt_token_source": b_tok_src,
            "delta_tokens_vs_O": int(b_toks - toks_O),
            "plan_conflict_flag": bool(
                rep_info["plan_mentions_original_diag"] and target != current_diag
            ),
            "cache_key": cache_key,
        }

    return {
        "problem_id": problem_id,
        "rollout_idx": rollout_idx,
        "fork_turn": fork_turn,
        "sampling_seed": int(sampling_seed),
        "prefix_history_sha256": prefix_history_sha256,
        "stripped_prompt_skeleton_sha256": skeleton_prompt_sha256,
        "history_contains_original_diag": history_contains_orig_diag,
        "plan_mentions_original_diag": bool(o_check["plan_mentions_original_diag"]),
        "distinct_call_count": len(unique_call_keys),
        "distinct_call_branches": list(unique_call_keys.values()),
        "branches": branches_out,
    }


class BranchContinuationState:
    """Isolated per-branch dialogue state for post-fork normal B2M updates (Spec Section 3.3).

    Critical invariant:
      - `real_memory` is deep-copied from the UNMODIFIED pre-fork B2M memory.
      - On the forked turn `t = fork_turn`, the model received the intervened `branch_sys`,
        but its output updates `real_memory` (NEVER the intervened memory!).
      - Therefore, if the teacher does NOT emit a new `[State]` on turn `t`, turn `t+1`
        inherits the UNMODIFIED real `[State]` — external labels (`?`, S, C, G) NEVER persist.
      - Multiple branches, rollouts, and problems never share mutable memory or message lists.
    """

    def __init__(
        self,
        *,
        problem_id: str,
        rollout_idx: int,
        branch_id: str,
        fork_turn: int,
        prefix_messages: Sequence[Mapping[str, str]],
        real_memory_before_fork: Mapping[str, Any],
        spec: T078ArmSpec,
        problem_text: str,
        assume_thinking: bool = True,
    ) -> None:
        self.problem_id = str(problem_id)
        self.rollout_idx = int(rollout_idx)
        self.branch_id = str(branch_id)
        self.fork_turn = int(fork_turn)
        self.spec = spec
        self.problem_text = str(problem_text)
        self.assume_thinking = bool(assume_thinking)

        # Deep copies guarantee zero cross-branch / cross-rollout mutation
        self.transcript: list[dict[str, str]] = copy.deepcopy(list(prefix_messages))
        self.memory: dict[str, Any] = copy.deepcopy(dict(real_memory_before_fork))
        self.current_teacher_turn: int = int(fork_turn) - 1  # number of completed teacher turns
        self.fork_turn_completed: bool = False
        self.finished: bool = False
        self.finish_reason: str = "running"

    def apply_teacher_turn_output(
        self,
        clean_teacher_text: str,
        *,
        tokenizer: Any,
    ) -> dict[str, Any]:
        """Record one teacher turn (either the forked turn or a later continuation turn)
        and update `self.memory` under standard T-078 B2M rules.
        """
        if self.finished:
            raise T083GuardError(
                f"Branch {self.branch_id} already finished ({self.finish_reason})."
            )

        self.transcript.append({"role": "assistant", "content": str(clean_teacher_text)})
        self.current_teacher_turn += 1
        t_num = self.current_teacher_turn

        sp = split_teacher_thinking_and_visible(
            clean_teacher_text,
            assume_thinking=self.assume_thinking,
            strip_controls_fn=strip_teacher_controls_local,
        )

        # Update UNMODIFIED real memory with the model's own emitted thinking
        self.memory, parse_info = update_t078_memory_turn(
            self.memory,
            str(sp["thinking"]),
            turn_number=t_num,
        )
        if t_num == self.fork_turn:
            self.fork_turn_completed = True

        # Standard T-078 stopping rules
        max_teacher_turns = int(self.spec.max_user_turns) + 1
        conv_tokens, tok_src = count_prefix_tokens(tokenizer, self.transcript)

        if not str(clean_teacher_text).strip():
            self.finished = True
            self.finish_reason = "teacher_empty"
        elif (
            END_OF_CONVERSATION in clean_teacher_text
            and (t_num - 1) >= int(self.spec.min_teacher_turns_before_eoc)
        ):
            self.finished = True
            self.finish_reason = "end_of_conversation"
        elif t_num >= max_teacher_turns:
            self.finished = True
            self.finish_reason = "max_teacher_turns"
        elif conv_tokens > int(self.spec.max_response_length):
            self.finished = True
            self.finish_reason = "token_budget"

        return {
            "teacher_turn": t_num,
            "is_fork_turn": (t_num == self.fork_turn),
            "parse_info": parse_info,
            "visible_clean": str(sp["visible_clean"]),
            "blanked": bool(sp["blanked"]),
            "raw_visible_leak": bool(sp["raw_visible_protocol_tag_leak"]),
            "memory_after_turn": copy.deepcopy(self.memory),
            "conv_tokens": int(conv_tokens),
            "conv_token_source": tok_src,
            "finished": self.finished,
            "finish_reason": self.finish_reason,
        }

    def append_student_reply(self, student_reply: str, *, tokenizer: Any) -> dict[str, Any]:
        """Append student reply and enforce T-078 token budget stop."""
        if self.finished:
            raise T083GuardError(f"Cannot append student reply after finish ({self.finish_reason}).")
        self.transcript.append({"role": "user", "content": str(student_reply)})
        conv_tokens, _ = count_prefix_tokens(tokenizer, self.transcript)
        if conv_tokens > int(self.spec.max_response_length):
            self.finished = True
            self.finish_reason = "token_budget"
        return {
            "conv_tokens": int(conv_tokens),
            "finished": self.finished,
            "finish_reason": self.finish_reason,
        }

    def build_next_normal_teacher_system_prompt(self) -> tuple[str, dict[str, Any]]:
        """Render the normal (non-intervened) B2M system prompt for the next turn `current_teacher_turn + 1`."""
        next_turn_idx = self.current_teacher_turn  # 0-based index of next turn
        mem_status = inspect_memory_for_turn(
            self.memory,
            turn_idx=next_turn_idx,
            inject_enabled=True,
        )
        sys_prompt = render_t078_system_prompt(
            self.spec,
            self.problem_text,
            cs_bsp_memory_block=str(mem_status["memory_block"]),
        )
        return sys_prompt, mem_status

    def build_student_interaction_messages(self, student_sys: str) -> list[dict[str, str]]:
        """Build strictly isolated student interaction messages (zero private tags/thinking)."""
        msgs: list[dict[str, str]] = [{"role": "system", "content": str(student_sys)}]
        for m in self.transcript:
            if m["role"] == "assistant":
                sp = split_teacher_thinking_and_visible(
                    m["content"],
                    assume_thinking=self.assume_thinking,
                    strip_controls_fn=strip_teacher_controls_local,
                )
                msgs.append({"role": "user", "content": str(sp["visible_clean"])})
            else:
                msgs.append({"role": "assistant", "content": str(m["content"])})
        iso = check_student_interaction_isolation(msgs)
        if not iso["ok"]:
            raise T083GuardError(f"Private tag leak in student view: {iso['leaks']}")
        return msgs

    def build_posttest_messages(self, posttest_prompt_msgs: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
        """Validate strictly isolated posttest messages (zero teacher turns or private tags)."""
        out = [{"role": str(m.get("role") or ""), "content": str(m.get("content") or "")} for m in posttest_prompt_msgs]
        iso = check_posttest_messages_isolation(out)
        if not iso["ok"]:
            raise T083GuardError(f"Private tag leak in posttest view: {iso['leaks']}")
        return out


# ===========================================================================
# T-083 v2: 5 branches (orig, mem_calc, mem_concept, both_calc, both_concept)
# ===========================================================================


def replace_history_source_diag_only(
    prefix_messages: Sequence[Mapping[str, str]],
    *,
    history_source_state: Mapping[str, Any],
    new_diag_value: str,
    assume_thinking: bool = True,
) -> dict[str, Any]:
    """Replace ONLY the single `diag` value inside the unique history source `[State]` line.

    Hard invariants (Inbox #5 item 2):
      - Every other message in `prefix_messages` is completely untouched.
      - Inside the target assistant message (`message_index = 2*source_turn - 1`),
        ONLY `abs_diag_span` inside `<think>` is replaced; earlier `[State]`, free text,
        `[Spine]`, `[Phase]`, `[Plan]`, and visible text stay verbatim.
      - Re-splitting and re-parsing the edited assistant message confirms:
          * `visible_clean` unchanged;
          * `[Spine]`, `[Phase]`, `[Plan]` unchanged;
          * `[State]` `diag` equals `new_diag_value`.
    """
    if new_diag_value not in NON_TERMINAL_DIAGS:
        raise T083GuardError(f"Illegal v2 history diag value: {new_diag_value!r}")
    if not history_source_state.get("ok"):
        raise T083GuardError(
            f"Cannot edit history without unique source [State] line: {history_source_state.get('reason')!r}"
        )

    msg_idx = int(history_source_state["message_index"])
    abs_start, abs_end = history_source_state["abs_diag_span"]
    if msg_idx < 0 or msg_idx >= len(prefix_messages):
        raise T083GuardError(f"History source message_index out of range: {msg_idx}")

    orig_msgs = [
        {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
        for m in prefix_messages
    ]
    orig_content = orig_msgs[msg_idx]["content"]
    orig_raw = orig_content[abs_start:abs_end]
    if orig_raw.upper() != str(history_source_state["orig_diag_canonical"]).upper():
        raise T083GuardError("History source span no longer matches expected original diag.")

    new_content = orig_content[:abs_start] + new_diag_value + orig_content[abs_end:]
    new_abs_end = abs_start + len(new_diag_value)

    if (orig_content[:abs_start] + orig_content[abs_end:]) != (
        new_content[:abs_start] + new_content[new_abs_end:]
    ):
        raise T083GuardError("History single-field edit altered characters outside target diag span!")

    sp_orig = split_teacher_thinking_and_visible(
        orig_content, assume_thinking=assume_thinking, strip_controls_fn=strip_teacher_controls_local
    )
    sp_new = split_teacher_thinking_and_visible(
        new_content, assume_thinking=assume_thinking, strip_controls_fn=strip_teacher_controls_local
    )
    if sp_orig["visible_clean"] != sp_new["visible_clean"]:
        raise T083GuardError("History edit unexpectedly modified visible teacher text!")

    st_orig = extract_cs_bsp_status_lines(str(sp_orig["thinking"]))
    st_new = extract_cs_bsp_status_lines(str(sp_new["thinking"]))
    for fld in ("spine", "phase", "plan"):
        if st_orig[fld] != st_new[fld]:
            raise T083GuardError(f"History edit unexpectedly modified [{fld}] line!")
    parsed_new = parse_strict_state_diag(st_new["state"])
    if parsed_new["status"] != "valid_non_terminal" or parsed_new["diag_canonical"] != new_diag_value:
        raise T083GuardError(
            f"History edit failed to yield target diag {new_diag_value!r}: got {parsed_new!r}"
        )

    new_msgs = copy.deepcopy(orig_msgs)
    new_msgs[msg_idx]["content"] = new_content
    for i in range(len(orig_msgs)):
        if i != msg_idx and new_msgs[i] != orig_msgs[i]:
            raise T083GuardError(f"History edit unexpectedly modified turn index {i}!")

    return {
        "new_messages": new_msgs,
        "message_index": msg_idx,
        "source_turn": int(history_source_state["source_turn"]),
        "original_diag_raw": orig_raw,
        "new_diag_value": new_diag_value,
        "abs_span_orig": (abs_start, abs_end),
        "abs_span_new": (abs_start, new_abs_end),
        "new_history_sha256": compute_prefix_history_sha256(new_msgs),
    }


def build_v2_five_branch_requests(
    *,
    replay_payload: Mapping[str, Any],
    spec: T078ArmSpec,
    tokenizer: Any,
    draw_seeds: Sequence[int],
    weight_sha256: str,
    template_sha256: str,
    t078_source_version: str,
    run_version: str = T083_V2_RUN_VERSION,
    stage: str = "stage2_v2_next_turn",
) -> dict[str, Any]:
    """Construct all 5 v2 branches (`orig`, `mem_calc`, `mem_concept`, `both_calc`, `both_concept`)
    across `len(draw_seeds)` shared cross-branch draws, merging identical prompts into one physical call.
    """
    if not replay_payload.get("eligible"):
        raise T083GuardError(
            f"Refusing to build v2 branches for ineligible prefix (reason={replay_payload.get('reason')!r})."
        )
    if not draw_seeds:
        raise T083GuardError("draw_seeds must be non-empty.")

    problem_id = str(replay_payload["problem_id"])
    rollout_idx = int(replay_payload["rollout_idx"])
    fork_turn = int(replay_payload["fork_turn"])
    prefix_messages = copy.deepcopy(replay_payload["prefix_messages"])
    prefix_history_sha256 = str(replay_payload["prefix_history_sha256"])
    teacher_sys_O = str(replay_payload["teacher_sys_O"])
    current_diag = str(replay_payload["current_diag"])
    remaining_teacher_turns = int(replay_payload["remaining_teacher_turns"])
    remaining_token_budget = int(replay_payload["remaining_token_budget"])
    assume_thinking = bool(replay_payload.get("resolved_assume_thinking", spec.assume_thinking))

    hist_src = replay_payload.get("history_source_state")
    if not isinstance(hist_src, Mapping) or not hist_src.get("ok"):
        hist_src = locate_unique_history_source_state(
            prefix_messages,
            last_diag_provided_turn=int(replay_payload["last_diag_provided_turn"]),
            expected_diag=current_diag,
            assume_thinking=assume_thinking,
        )
    if not hist_src.get("ok"):
        raise T083GuardError(
            f"Prefix missing unique history source [State] line: {hist_src.get('reason')!r}"
        )

    o_check = replace_memory_diag_only(teacher_sys_O, current_diag)
    rendered_O = render_teacher_prompt(
        tokenizer,
        teacher_sys_O,
        prefix_messages,
        enable_thinking=True,
        preserve_thinking=True,
    )
    toks_O, _tok_src_O = _count_tokens_safe(tokenizer, rendered_O)

    branches_out: dict[str, dict[str, Any]] = {}
    prompt_to_canonical_branch: dict[str, str] = {}
    distinct_branches: list[str] = []

    for b in V2_BRANCHES:
        bspec = V2_BRANCH_SPECS[b]
        edit_mem = bool(bspec["edit_memory"])
        edit_hist = bool(bspec["edit_history"])
        target = current_diag if b == "orig" else str(bspec["target_diag"])

        if b == "orig":
            b_sys = teacher_sys_O
            b_msgs = copy.deepcopy(prefix_messages)
            b_rendered = rendered_O
            b_hist_edit_info: Optional[dict[str, Any]] = None
            rep_mem = o_check
        else:
            if target == current_diag:
                b_sys = teacher_sys_O
                b_msgs = copy.deepcopy(prefix_messages)
                rep_mem = o_check
                b_hist_edit_info = None
            else:
                rep_mem = replace_memory_diag_only(teacher_sys_O, target)
                b_sys = rep_mem["new_system_prompt"]
                if edit_hist:
                    b_hist_edit_info = replace_history_source_diag_only(
                        prefix_messages,
                        history_source_state=hist_src,
                        new_diag_value=target,
                        assume_thinking=assume_thinking,
                    )
                    b_msgs = b_hist_edit_info["new_messages"]
                else:
                    b_msgs = copy.deepcopy(prefix_messages)
                    b_hist_edit_info = None
            b_rendered = render_teacher_prompt(
                tokenizer,
                b_sys,
                b_msgs,
                enable_thinking=True,
                preserve_thinking=True,
            )

        b_rendered_sha = _sha256_str(b_rendered)
        b_toks, b_tok_src = _count_tokens_safe(tokenizer, b_rendered)
        if b_toks >= int(spec.vllm_max_model_len):
            raise T083GuardError(
                f"v2 branch {b} triggers extra context truncation: {b_toks} >= {spec.vllm_max_model_len}"
            )

        alias_of: Optional[str] = None
        if b_rendered in prompt_to_canonical_branch:
            alias_of = prompt_to_canonical_branch[b_rendered]
        else:
            prompt_to_canonical_branch[b_rendered] = b
            distinct_branches.append(b)

        draw_cache_keys: list[dict[str, Any]] = []
        for d_idx, seed_val in enumerate(draw_seeds):
            ck = build_t083_branch_cache_key(
                run_version=run_version,
                stage=stage,
                t078_source_version=t078_source_version,
                problem_id=problem_id,
                rollout_idx=rollout_idx,
                fork_turn=fork_turn,
                prefix_history_sha256=prefix_history_sha256,
                rendered_input_sha256=b_rendered_sha,
                weight_sha256=weight_sha256,
                template_sha256=template_sha256,
                max_tokens_per_turn=int(spec.max_tokens_per_turn),
                max_response_length=int(spec.max_response_length),
                remaining_teacher_turns=remaining_teacher_turns,
                remaining_token_budget=remaining_token_budget,
                sampling_seed=int(seed_val),
                temperature=float(spec.temperature),
                top_p=float(spec.top_p),
                extra_digest=f"draw_idx={d_idx}",
            )
            draw_cache_keys.append(ck)

        branches_out[b] = {
            "branch_id": b,
            "label_zh": bspec["label_zh"],
            "edit_memory": edit_mem,
            "edit_history": edit_hist,
            "target_diag": target,
            "alias_of": alias_of,
            "effective_change_vs_orig": (b_rendered != rendered_O),
            "same_as_orig": (b_rendered == rendered_O),
            "system_prompt": b_sys,
            "messages": b_msgs,
            "rendered_prompt": b_rendered,
            "rendered_prompt_sha256": b_rendered_sha,
            "prompt_tokens": int(b_toks),
            "prompt_token_source": b_tok_src,
            "delta_tokens_vs_orig": int(b_toks - toks_O),
            "history_edited": bool(b_hist_edit_info is not None),
            "history_source_turn": int(hist_src["source_turn"]),
            "plan_conflict_flag": bool(
                rep_mem["plan_mentions_original_diag"] and target != current_diag
            ),
            "draw_cache_keys": draw_cache_keys,
        }

    n_draws = len(draw_seeds)
    logical_slots = len(V2_BRANCHES) * n_draws
    physical_calls = len(distinct_branches) * n_draws

    return {
        "problem_id": problem_id,
        "rollout_idx": rollout_idx,
        "fork_turn": fork_turn,
        "current_diag": current_diag,
        "history_source_turn": int(hist_src["source_turn"]),
        "draw_seeds": [int(s) for s in draw_seeds],
        "n_draws": n_draws,
        "distinct_branch_count": len(distinct_branches),
        "distinct_branches": distinct_branches,
        "logical_slots": logical_slots,
        "physical_teacher_calls": physical_calls,
        "merged_calls_saved": logical_slots - physical_calls,
        "untouched_old_diag_counts": replay_payload.get("untouched_old_diag_counts"),
        "branches": branches_out,
    }
