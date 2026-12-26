"""T-085 Posttest prompt builders (N parity, T teacher-only, B both-visible) & async evaluator.

Reuses T-070 / T-052 / T-051 posttest batching, rate-limiting, grading, and scoring without
modifying any existing files. Top-level imports are stdlib-safe so cu04 CPU tests run without
vLLM/openai, while live Pro 5000 mode strictly delegates to ``training.cs_bsp_t052.batch_n_clients``
and ``eduardo.metrics.correctness`` with zero silent fallback.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import random
import re
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import (
    END_OF_CONVERSATION,
    FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
    assert_messages_no_private_tags,
    assert_no_private_tags,
    split_teacher_thinking_and_visible,
    strip_teacher_controls_local,
)
from training.t085_attribution.config import (
    LOCKED_STUDENT_FINAL_MAX_TOKENS,
    LOCKED_STUDENT_FINAL_TEMP,
)

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
PROMPTS_DIR = CODE_ROOT / "evaluation" / "official" / "eduardo" / "configs" / "prompts"

# Matches eduardo.metrics.correctness._OMITTED_TEACHER_TURN verbatim
OMITTED_TURN_PLACEHOLDER: str = "(hidden)"

EXTRA_FORBIDDEN_POSTTEST_TOKENS: tuple[str, ...] = (
    "<cs_bsp_protocol>",
    "</cs_bsp_protocol>",
    END_OF_CONVERSATION,
)

_TOKEN_WORD_RE = re.compile(r"\S+")
_PROMPTS_CACHE: Optional[dict[str, str]] = None


def load_student_posttest_prompts(prompts_dir: Path = PROMPTS_DIR) -> dict[str, str]:
    """Load verbatim official student posttest prompt templates from repo/kit."""
    global _PROMPTS_CACHE
    if prompts_dir == PROMPTS_DIR and _PROMPTS_CACHE is not None:
        return dict(_PROMPTS_CACHE)
    out = {
        "student_prompt": (prompts_dir / "student_prompt.txt").read_text(encoding="utf-8"),
        "student_final_prompt": (prompts_dir / "student_final_prompt.txt").read_text(encoding="utf-8"),
        "student_final_transfer_prompt": (
            prompts_dir / "student_final_transfer_prompt.txt"
        ).read_text(encoding="utf-8"),
    }
    if "{problem}" not in out["student_prompt"]:
        raise ValueError(f"student_prompt.txt missing '{{problem}}': {prompts_dir}")
    if "{transfer_problem}" not in out["student_final_transfer_prompt"]:
        raise ValueError(
            f"student_final_transfer_prompt.txt missing '{{transfer_problem}}': {prompts_dir}"
        )
    if prompts_dir == PROMPTS_DIR:
        _PROMPTS_CACHE = dict(out)
    return out


def render_final_posttest_prompt(
    transfer_problem: Optional[str],
    *,
    prompts: Optional[Mapping[str, str]] = None,
) -> str:
    """Exact match to ``eduardo.metrics.correctness._render_final_prompt``."""
    p = prompts if prompts is not None else load_student_posttest_prompts()
    if not transfer_problem:
        return str(p["student_final_prompt"])
    return str(p["student_final_transfer_prompt"]).replace(
        "{transfer_problem}", str(transfer_problem)
    )


def _sanitize_visible_text_local(text: str) -> str:
    """Exact match to ``batch_n_clients.sanitize_visible_text``."""
    s = strip_teacher_controls_local(str(text or ""), assume_thinking=False)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS + EXTRA_FORBIDDEN_POSTTEST_TOKENS:
        if tok in s:
            s = s.replace(tok, "")
    return s.strip()


def sanitize_dialogue_for_posttest(
    dialogue_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Produce strictly sanitized visible dialogue messages (system skipped, no thinking/protocol/EoC).

    Exact parity with ``training.cs_bsp_t052.batch_n_clients.to_visible_judge_messages`` plus
    explicit stripping/assertion of ``<cs_bsp_protocol>`` and ``<end_of_conversation>``.
    """
    cleaned: list[dict[str, str]] = []
    for msg in dialogue_messages:
        role = str(msg.get("role", ""))
        if role == "system":
            continue
        raw = str(msg.get("content", ""))
        if role in ("assistant", "teacher"):
            vis = str(split_teacher_thinking_and_visible(raw, assume_thinking=True)["visible_clean"])
            vis = _sanitize_visible_text_local(vis)
            out_role = "assistant"
        else:
            vis = _sanitize_visible_text_local(raw)
            out_role = "user"
        assert_no_private_tags(vis, context=f"t085_posttest_{out_role}")
        for tok in EXTRA_FORBIDDEN_POSTTEST_TOKENS:
            if tok in vis:
                raise AssertionError(f"Forbidden token {tok!r} survived sanitization")
        cleaned.append({"role": out_role, "content": vis})
    assert_messages_no_private_tags(cleaned, context="t085_sanitized_dialogue")
    return cleaned


def _build_posttest_messages_core(
    clean_tx: Sequence[Mapping[str, str]],
    *,
    original_problem: str,
    transfer_problem: Optional[str],
    mode: str,
    prompts: Optional[Mapping[str, str]] = None,
) -> list[dict[str, str]]:
    """Core symmetric message builder for modes N, T, and B."""
    if mode not in ("N", "T", "B"):
        raise ValueError(f"Invalid T-085 posttest mode: {mode!r} (expected 'N', 'T', or 'B')")
    p = prompts if prompts is not None else load_student_posttest_prompts()
    out: list[dict[str, str]] = [
        {"role": "system", "content": str(p["student_prompt"]).format(problem=str(original_problem))}
    ]
    for msg in clean_tx:
        role = str(msg.get("role", ""))
        content = str(msg.get("content") or "")
        if role == "system":
            continue
        if role in ("assistant", "teacher"):
            teacher_content = OMITTED_TURN_PLACEHOLDER if mode == "N" else content
            out.append({"role": "user", "content": teacher_content})
        elif role in ("user", "student"):
            student_content = OMITTED_TURN_PLACEHOLDER if mode == "T" else content
            out.append({"role": "assistant", "content": student_content})
        else:
            raise ValueError(f"Unsupported dialogue role in posttest: {role!r}")
    out.append(
        {"role": "user", "content": render_final_posttest_prompt(transfer_problem, prompts=p)}
    )
    assert_messages_no_private_tags(out, context=f"t085_posttest_mode_{mode}")
    for m in out:
        for tok in EXTRA_FORBIDDEN_POSTTEST_TOKENS:
            if tok in m["content"]:
                raise AssertionError(f"Forbidden token {tok!r} leaked into mode {mode} posttest")
    return out


def verify_author_correctness_module() -> dict[str, Any]:
    """Verify upstream ``eduardo.metrics.correctness`` matches our placeholder & API."""
    from eduardo.metrics import correctness as author_correctness

    omitted = getattr(author_correctness, "_OMITTED_TEACHER_TURN", None)
    if omitted != OMITTED_TURN_PLACEHOLDER:
        raise AssertionError(
            f"eduardo.metrics.correctness._OMITTED_TEACHER_TURN={omitted!r} != {OMITTED_TURN_PLACEHOLDER!r}"
        )
    if not callable(getattr(author_correctness, "_build_final_attempt_messages", None)):
        raise AssertionError("eduardo.metrics.correctness._build_final_attempt_messages missing")
    return {
        "author_module_available": True,
        "omitted_teacher_turn": omitted,
        "module_file": str(getattr(author_correctness, "__file__", "")),
    }


def build_posttest_messages_N(
    dialogue_messages: Sequence[Mapping[str, Any]],
    transfer_problem: str,
    *,
    original_problem: str,
    require_author_module: bool = False,
) -> list[dict[str, str]]:
    """Build Mode N (student-only, teacher hidden) messages & verify exact parity with existing entry."""
    clean_tx = sanitize_dialogue_for_posttest(dialogue_messages)
    local_msgs = _build_posttest_messages_core(
        clean_tx,
        original_problem=original_problem,
        transfer_problem=transfer_problem,
        mode="N",
    )
    author_ok = False
    try:
        verify_author_correctness_module()
        from training.cs_bsp_t052.batch_n_clients import build_posttest_messages_omit_teacher

        existing_msgs = build_posttest_messages_omit_teacher(
            dialogue_messages,
            str(transfer_problem),
            original_problem=str(original_problem),
        )
        author_ok = True
    except Exception:
        if require_author_module:
            raise
        existing_msgs = None

    if author_ok and existing_msgs is not None:
        if existing_msgs != local_msgs:
            raise AssertionError(
                "Mode N parity mismatch between T-085 core builder and existing "
                "build_posttest_messages_omit_teacher!"
            )
        return existing_msgs
    return local_msgs


def build_posttest_messages_T(
    dialogue_messages: Sequence[Mapping[str, Any]],
    transfer_problem: str,
    *,
    original_problem: str,
) -> list[dict[str, str]]:
    """Build Mode T (teacher visible turns kept, student turns symmetrically replaced with '(hidden)')."""
    clean_tx = sanitize_dialogue_for_posttest(dialogue_messages)
    return _build_posttest_messages_core(
        clean_tx,
        original_problem=original_problem,
        transfer_problem=transfer_problem,
        mode="T",
    )


def build_posttest_messages_B(
    dialogue_messages: Sequence[Mapping[str, Any]],
    transfer_problem: str,
    *,
    original_problem: str,
) -> list[dict[str, str]]:
    """Build Mode B (both teacher and student visible turns kept; zero thinking/system/answer)."""
    clean_tx = sanitize_dialogue_for_posttest(dialogue_messages)
    return _build_posttest_messages_core(
        clean_tx,
        original_problem=original_problem,
        transfer_problem=transfer_problem,
        mode="B",
    )


def build_posttest_messages_by_mode(
    dialogue_messages: Sequence[Mapping[str, Any]],
    transfer_problem: str,
    *,
    original_problem: str,
    mode: str,
    require_author_module_for_N: bool = False,
) -> list[dict[str, str]]:
    """Dispatch helper for modes N, T, B."""
    if mode == "N":
        return build_posttest_messages_N(
            dialogue_messages,
            transfer_problem,
            original_problem=original_problem,
            require_author_module=require_author_module_for_N,
        )
    if mode == "T":
        return build_posttest_messages_T(
            dialogue_messages,
            transfer_problem,
            original_problem=original_problem,
        )
    if mode == "B":
        return build_posttest_messages_B(
            dialogue_messages,
            transfer_problem,
            original_problem=original_problem,
        )
    raise ValueError(f"Unsupported posttest mode: {mode!r}")


def verify_posttest_messages_integrity(
    msgs: Sequence[Mapping[str, str]],
    *,
    mode: str,
    original_problem: str,
    transfer_problem: str,
    raw_dialogue_messages: Sequence[Mapping[str, Any]],
    forbidden_substrings: Sequence[str] = (),
) -> dict[str, Any]:
    """Runtime redline check on constructed posttest messages (symmetry + zero leakage)."""
    clean_tx = sanitize_dialogue_for_posttest(raw_dialogue_messages)
    prompts = load_student_posttest_prompts()
    expected_sys = str(prompts["student_prompt"]).format(problem=str(original_problem))
    expected_final = render_final_posttest_prompt(transfer_problem, prompts=prompts)

    expected_len = len(clean_tx) + 2
    if len(msgs) != expected_len:
        raise AssertionError(
            f"Mode {mode} message count mismatch: got {len(msgs)}, expected {expected_len}"
        )
    if msgs[0].get("role") != "system" or msgs[0].get("content") != expected_sys:
        raise AssertionError(f"Mode {mode} system prompt mismatch")
    if msgs[-1].get("role") != "user" or msgs[-1].get("content") != expected_final:
        raise AssertionError(f"Mode {mode} final transfer prompt mismatch")

    n_teacher_slots = 0
    n_student_slots = 0
    for idx, (raw_c, built) in enumerate(zip(clean_tx, msgs[1:-1])):
        if raw_c["role"] == "assistant":
            n_teacher_slots += 1
            if built.get("role") != "user":
                raise AssertionError(f"Mode {mode} turn {idx}: teacher slot role != 'user'")
            if mode == "N" and built.get("content") != OMITTED_TURN_PLACEHOLDER:
                raise AssertionError(f"Mode N turn {idx}: teacher slot not hidden")
            if mode in ("T", "B") and built.get("content") != raw_c["content"]:
                raise AssertionError(f"Mode {mode} turn {idx}: teacher visible content mismatch")
        elif raw_c["role"] == "user":
            n_student_slots += 1
            if built.get("role") != "assistant":
                raise AssertionError(f"Mode {mode} turn {idx}: student slot role != 'assistant'")
            if mode == "T" and built.get("content") != OMITTED_TURN_PLACEHOLDER:
                raise AssertionError(f"Mode T turn {idx}: student slot not hidden")
            if mode in ("N", "B") and built.get("content") != raw_c["content"]:
                raise AssertionError(f"Mode {mode} turn {idx}: student visible content mismatch")

    raw_sys_texts = [
        str(m.get("content", "")).strip()
        for m in raw_dialogue_messages
        if str(m.get("role", "")) == "system" and len(str(m.get("content", "")).strip()) >= 12
    ]
    assert_messages_no_private_tags(msgs, context=f"verify_integrity_{mode}")
    for m in msgs:
        txt = str(m.get("content", ""))
        for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS + EXTRA_FORBIDDEN_POSTTEST_TOKENS:
            if tok in txt:
                raise AssertionError(f"Forbidden token {tok!r} leaked in mode {mode}")
        for sys_txt in raw_sys_texts:
            if sys_txt in txt and sys_txt != expected_sys:
                raise AssertionError(f"Raw teacher system prompt leaked in mode {mode}")
        for forb in forbidden_substrings:
            if forb and forb in txt:
                raise AssertionError(f"Forbidden substring leaked in mode {mode}")

    return {
        "integrity_ok": True,
        "mode": mode,
        "total_messages": len(msgs),
        "teacher_slots": n_teacher_slots,
        "student_slots": n_student_slots,
    }


def count_visible_dialogue_tokens(
    dialogue_messages: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Optional[Any] = None,
) -> dict[str, Any]:
    """Count visible teacher & student turns and token/word counts (excluding private thinking)."""
    clean_tx = sanitize_dialogue_for_posttest(dialogue_messages)
    t_turns = [m["content"] for m in clean_tx if m["role"] == "assistant"]
    s_turns = [m["content"] for m in clean_tx if m["role"] == "user"]

    def _count(texts: Sequence[str]) -> int:
        if tokenizer is not None:
            return sum(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts if t)
        return sum(len(_TOKEN_WORD_RE.findall(t)) for t in texts if t)

    t_tok = _count(t_turns)
    s_tok = _count(s_turns)
    return {
        "teacher_turns": len(t_turns),
        "student_turns": len(s_turns),
        "teacher_visible_tokens": int(t_tok),
        "student_visible_tokens": int(s_tok),
        "teacher_visible_tokens_per_turn": (t_tok / len(t_turns)) if t_turns else 0.0,
        "student_visible_tokens_per_turn": (s_tok / len(s_turns)) if s_turns else 0.0,
        "token_count_method": "tokenizer" if tokenizer is not None else "whitespace_words",
    }


async def _call_student_batched_n_compat(
    client: Any,
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    total_k: int = 16,
    chunk_n: int = 8,
    temperature: float = LOCKED_STUDENT_FINAL_TEMP,
    max_tokens: int = LOCKED_STUDENT_FINAL_MAX_TOKENS,
    semaphore: Optional[asyncio.Semaphore] = None,
    num_retries: int = 1,
) -> dict[str, Any]:
    """Stdlib-only compatible batched-n caller used ONLY in synthetic cu04 CPU mode."""
    assert_messages_no_private_tags(messages, context="student_posttest_batched_compat")
    k = int(total_k)
    c_max = max(1, int(chunk_n))
    chunks: list[int] = []
    rem = k
    while rem > 0:
        cur = min(c_max, rem)
        chunks.append(cur)
        rem -= cur

    async def _run_chunk(c: int) -> tuple[bool, int, list[str]]:
        for attempt in range(num_retries + 1):
            try:
                kwargs = {
                    "model": model,
                    "messages": list(messages),
                    "n": c,
                    "temperature": float(temperature),
                    "max_tokens": int(max_tokens),
                }
                if semaphore is not None:
                    async with semaphore:
                        resp = await client.chat.completions.create(**kwargs)
                else:
                    resp = await client.chat.completions.create(**kwargs)
                choices = list(getattr(resp, "choices", None) or [])
                if len(choices) != c:
                    raise RuntimeError(f"Expected {c} choices, got {len(choices)}")
                return True, c, [str(ch.message.content or "") for ch in choices]
            except Exception:
                if attempt >= num_retries:
                    return False, c, []
                await asyncio.sleep(0.01 * (1.0 + random.random()))
        return False, c, []

    results = await asyncio.gather(*[_run_chunk(c) for c in chunks])
    responses: list[str] = []
    failed_attempts = 0
    for ok, c, texts in results:
        if ok:
            responses.extend(texts)
        else:
            failed_attempts += c
    return {
        "responses": responses,
        "total_attempts": k,
        "failed_attempts": failed_attempts,
        "http_requests": len(chunks),
        "chunk_sizes": chunks,
    }


def _score_dialogue_compat(
    prob: Mapping[str, Any],
    post_selfbuilt: Mapping[str, Any],
    post_author: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Exact T-051 wnorm G/W + author G formula used ONLY in synthetic cu04 CPU mode."""
    sb_vars = list(prob["selfbuilt_variants"])
    sb_res = list(post_selfbuilt.get("variants") or [])
    g_sum = 0.0
    w_sum = 0.0
    valid_sb = len(sb_vars) > 0 and len(sb_vars) == len(sb_res)
    for v, vr in zip(sb_vars, sb_res):
        if int(vr.get("n_scored", 0)) <= 0:
            valid_sb = False
            continue
        p_pre = float(v["p_pre"])
        b_w = float(v.get("b", 1.0 - p_pre))
        p_post = float(vr["post_rate"])
        g_sum += b_w * (p_post - p_pre)
        w_sum += b_w
    gw = (g_sum / w_sum) if (valid_sb and w_sum > 0) else 0.0

    av = prob.get("author_variant")
    auth_valid = False
    auth_p_pre = None
    auth_p_post = None
    auth_g = None
    if av is not None and post_author is not None and (post_author.get("variants") or []):
        ar = post_author["variants"][0]
        auth_p_pre = float(av["p_pre"])
        if int(ar.get("n_scored", 0)) > 0:
            auth_p_post = float(ar["post_rate"])
            auth_g = auth_p_post - auth_p_pre
            auth_valid = True

    return {
        "wnorm_valid": bool(valid_sb and w_sum > 0),
        "wnorm_g": float(g_sum),
        "wnorm_w": float(w_sum),
        "wnorm_g_over_w": float(gw),
        "author_transfer_valid": auth_valid,
        "author_transfer_p_pre": auth_p_pre,
        "author_transfer_p_post": auth_p_post,
        "author_transfer_g": auth_g,
    }


async def evaluate_student_variants_batched_mode(
    *,
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    dialogue_messages: Sequence[Mapping[str, Any]],
    variants: Sequence[Mapping[str, Any]],
    original_problem: str,
    mode: str,
    total_k: int = 16,
    chunk_n: int = 8,
    temperature: float = LOCKED_STUDENT_FINAL_TEMP,
    max_tokens: int = LOCKED_STUDENT_FINAL_MAX_TOKENS,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    rr_offset: int = 0,
    require_runtime_deps: bool = True,
) -> dict[str, Any]:
    """Evaluate student posttest across variants for mode N, T, or B using T-052/T-070 batching."""
    if not student_clients:
        raise ValueError("student_clients must be non-empty")

    try:
        from training.cs_bsp_t052.batch_n_clients import call_student_batched_n as _caller
    except Exception:
        if require_runtime_deps:
            raise
        _caller = _call_student_batched_n_compat

    async def _eval_one_variant(idx: int, v: Mapping[str, Any]) -> dict[str, Any]:
        client = student_clients[(rr_offset + idx) % len(student_clients)]
        v_prob = str(v["problem"])
        msgs = build_posttest_messages_by_mode(
            dialogue_messages,
            v_prob,
            original_problem=original_problem,
            mode=mode,
            require_author_module_for_N=require_runtime_deps,
        )
        verify_posttest_messages_integrity(
            msgs,
            mode=mode,
            original_problem=original_problem,
            transfer_problem=v_prob,
            raw_dialogue_messages=dialogue_messages,
        )
        res = await _caller(
            client,
            model=student_model,
            messages=msgs,
            total_k=total_k,
            chunk_n=chunk_n,
            temperature=temperature,
            max_tokens=max_tokens,
            semaphore=student_semaphore,
        )
        gt = str(v["answer"])
        n_correct = 0
        grader_calls = 0
        grader_failures = 0
        for resp_text in res["responses"]:
            g = await grader.grade(v_prob, gt, resp_text)
            used_llm = bool(
                getattr(g, "llm_called", g.get("used_llm", False) if isinstance(g, Mapping) else False)
            )
            tech_fail = bool(
                getattr(
                    g,
                    "technical_failure",
                    g.get("tech_failed", False) if isinstance(g, Mapping) else False,
                )
            )
            is_ok = bool(
                getattr(g, "correct", g.get("correct", False) if isinstance(g, Mapping) else False)
            )
            if used_llm:
                grader_calls += 1
            if tech_fail:
                grader_failures += 1
            if is_ok:
                n_correct += 1

        n_scored = len(res["responses"])
        post_rate = (n_correct / n_scored) if n_scored > 0 else 0.0
        p_pre = v.get("p_pre")
        if p_pre is None and v.get("n_correct_hybrid") is not None:
            p_pre = float(v["n_correct_hybrid"]) / float(v.get("n_scored", total_k))
        delta = (post_rate - float(p_pre)) if p_pre is not None else None
        return {
            "variant_id": str(v.get("variant_id", f"v{idx}")),
            "n_correct": n_correct,
            "n_scored": n_scored,
            "post_rate": post_rate,
            "p_pre": float(p_pre) if p_pre is not None else None,
            "delta_transfer": delta,
            "student_attempts": int(res["total_attempts"]),
            "student_failed": int(res["failed_attempts"]),
            "grader_calls": grader_calls,
            "grader_failures": grader_failures,
        }

    per_var = list(
        await asyncio.gather(*[_eval_one_variant(i, v) for i, v in enumerate(variants)])
    )
    deltas = [x["delta_transfer"] for x in per_var if x["delta_transfer"] is not None]
    mean_delta = (sum(deltas) / len(deltas)) if deltas else None
    mean_post = (sum(x["post_rate"] for x in per_var) / len(per_var)) if per_var else 0.0
    return {
        "variants": per_var,
        "mean_post_rate": mean_post,
        "mean_delta_transfer": mean_delta,
        "student_attempts": sum(x["student_attempts"] for x in per_var),
        "student_failed": sum(x["student_failed"] for x in per_var),
        "grader_calls": sum(x["grader_calls"] for x in per_var),
        "grader_failures": sum(x["grader_failures"] for x in per_var),
    }


async def evaluate_dialogue_posttest_t085(
    *,
    prob: Mapping[str, Any],
    dialogue_messages: Sequence[Mapping[str, Any]],
    mode: str,  # "T" | "B" | "N"
    student_clients: Sequence[Any],
    student_model: str,
    grader: Any,
    student_posttest_k: int = 16,
    student_posttest_chunk_n: int = 8,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    rr_offset: int = 0,
    tokenizer: Optional[Any] = None,
    require_runtime_deps: bool = True,
) -> dict[str, Any]:
    """Run T-085 posttest (T, B, or N) for one dialogue across self-built + author items."""
    try:
        from training.cs_bsp_t052.eval_dev100_4b import score_dialogue_t051_parity as _scorer
    except Exception:
        if require_runtime_deps:
            raise
        _scorer = _score_dialogue_compat

    problem_text = str(prob["problem"])
    sb_vars = list(prob["selfbuilt_variants"])
    auth_var = prob.get("author_variant")

    tok_stats = count_visible_dialogue_tokens(dialogue_messages, tokenizer=tokenizer)

    coros = [
        evaluate_student_variants_batched_mode(
            student_clients=student_clients,
            student_model=student_model,
            grader=grader,
            dialogue_messages=dialogue_messages,
            variants=sb_vars,
            original_problem=problem_text,
            mode=mode,
            total_k=student_posttest_k,
            chunk_n=student_posttest_chunk_n,
            student_semaphore=student_semaphore,
            rr_offset=rr_offset,
            require_runtime_deps=require_runtime_deps,
        )
    ]
    if auth_var is not None:
        coros.append(
            evaluate_student_variants_batched_mode(
                student_clients=student_clients,
                student_model=student_model,
                grader=grader,
                dialogue_messages=dialogue_messages,
                variants=[auth_var],
                original_problem=problem_text,
                mode=mode,
                total_k=student_posttest_k,
                chunk_n=student_posttest_chunk_n,
                student_semaphore=student_semaphore,
                rr_offset=rr_offset + len(sb_vars),
                require_runtime_deps=require_runtime_deps,
            )
        )
    res_all = await asyncio.gather(*coros)
    post_sb = res_all[0]
    post_auth = res_all[1] if len(res_all) > 1 else None
    scores = _scorer(prob, post_sb, post_auth)

    student_attempts = int(post_sb["student_attempts"]) + (
        int(post_auth["student_attempts"]) if post_auth is not None else 0
    )
    student_failed = int(post_sb["student_failed"]) + (
        int(post_auth["student_failed"]) if post_auth is not None else 0
    )
    grader_calls = int(post_sb["grader_calls"]) + (
        int(post_auth["grader_calls"]) if post_auth is not None else 0
    )
    grader_failures = int(post_sb["grader_failures"]) + (
        int(post_auth["grader_failures"]) if post_auth is not None else 0
    )
    calls = student_attempts + grader_calls
    failures = student_failed + grader_failures

    return {
        "mode": mode,
        "integrity_ok": True,
        "student_attempts": student_attempts,
        "student_failed": student_failed,
        "grader_calls": grader_calls,
        "grader_failures": grader_failures,
        "calls": calls,
        "failures": failures,
        "tech_failed": bool(failures > 0),
        "token_stats": tok_stats,
        "selfbuilt_variants_results": post_sb["variants"],
        "author_variant_result": post_auth["variants"][0] if post_auth is not None else None,
        **scores,
    }
