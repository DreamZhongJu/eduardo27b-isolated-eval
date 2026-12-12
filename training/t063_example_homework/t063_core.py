"""T-063 core: locked explanation prompt, teacher request, explanation validity,
student-context arms (PA-0 / PA-3 / EX-j), post-test seeds and guards.

Import time is stdlib only. kit-v19 (training.schema_grounded / routeA_* /
headroom_test) and eduardo are imported inside functions, so the cu04 unit
tests never need the Pro 5000 environment.
"""
from __future__ import annotations

import hashlib
import re
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
EXPLAIN_PROMPT_PATH = HERE / "explain_prompt.txt"

# Locked at stage 0 from the T-063 card (version 2) candidate text, LF, 688 bytes.
EXPECTED_EXPLAIN_PROMPT_SHA256 = (
    "02afada82cdae131366497f6e7dacb1de315e248618c248b726d938bb4d9ebe1"
)
# T-042 Dev-94 verified reference solutions (runs/t042_smoke_run2/selfsolve).
EXPECTED_REF_SOLUTIONS_SHA256 = (
    "2816082b0eb4136b5716c2d217e46e7aeedf84a90900ea25e07636ad08a35279"
)

TEACHER_TEMPERATURE = 0.7
TEACHER_TOP_P = 1.0
TEACHER_MAX_OUTPUT_TOKENS = 16384
# 12-12 inbox #10 (D'): raised from 4,096 after the explanation phase stopped at 13 > 9
# problems, all 451 invalid attempts for this cap alone; post-test had not run yet.
MAX_VISIBLE_TOKENS = 8192
EXPLANATIONS_PER_PROBLEM = 8
MAX_RESAMPLES_PER_SLOT = 2
MIN_VALID_EXPLANATIONS = 6
TOTAL_ATTEMPTS = 16

LINES = ("self_built", "author")
EX_ARMS = tuple(f"EX-{j}" for j in range(1, EXPLANATIONS_PER_PROBLEM + 1))
ARMS = ("PA-0", "PA-3") + EX_ARMS

PLACEHOLDER_SOURCE = "{source_problem}"
PLACEHOLDER_SOLUTION = "{ref_solution}"

ORIGINAL_PROBLEM_HEADER = "Original Problem:"
REFERENCE_SOLUTION_HEADER = "Reference Solution:"

FORBIDDEN_PATH_TOKENS = (
    "author494",
    "t021_bundle",
    "t049_test",
    "t049_sw",
    "t056_test500",
    "test500",
    "test_set",
    "testset",
)

EXPECTED_GRADER_PACKAGES = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
}

_ID_RE = re.compile(r"^[A-Za-z0-9_.:\-]{1,80}$")
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── explanation prompt ───────────────────────────────────────────────────────


def load_explain_prompt(path: Optional[Path] = None) -> str:
    p = Path(path) if path is not None else EXPLAIN_PROMPT_PATH
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_EXPLAIN_PROMPT_SHA256:
        raise RuntimeError(
            f"explain prompt sha256 mismatch: got {sha} expected {EXPECTED_EXPLAIN_PROMPT_SHA256}"
        )
    return raw.decode("utf-8")


def render_explain_prompt(source_problem: str, ref_solution: str) -> str:
    tpl = load_explain_prompt()
    src = str(source_problem or "")
    sol = str(ref_solution or "")
    if not src.strip() or not sol.strip():
        raise ValueError("teacher prompt requires non-empty source_problem and ref_solution")
    if PLACEHOLDER_SOLUTION in src or PLACEHOLDER_SOURCE in sol:
        raise ValueError("input text contains a prompt placeholder")
    if PLACEHOLDER_SOURCE not in tpl or PLACEHOLDER_SOLUTION not in tpl:
        raise RuntimeError("explain prompt template lost its placeholders")
    return tpl.replace(PLACEHOLDER_SOURCE, src).replace(PLACEHOLDER_SOLUTION, sol)


def build_teacher_messages(source_problem: str, ref_solution: str) -> list[dict[str, str]]:
    """Teacher sees the example problem and its verified solution, nothing else."""
    return [{"role": "user", "content": render_explain_prompt(source_problem, ref_solution)}]


def assert_no_variant_text(
    messages: Sequence[Mapping[str, str]],
    forbidden_texts: Iterable[str],
) -> None:
    joined = "\n".join(str(m.get("content") or "") for m in messages)
    for text in forbidden_texts:
        t = str(text or "")
        if t and t in joined:
            raise AssertionError("teacher request contains homework variant text")


# ── explanation output handling ──────────────────────────────────────────────


def split_explanation(
    raw_content: Optional[str],
    *,
    reasoning_content: Optional[str] = None,
    finish_reason: Optional[str] = None,
) -> dict[str, Any]:
    """Separate the visible explanation from thinking.

    Handles both a vLLM reasoning-parser response (``reasoning_content``) and
    inline ``<think>...</think>`` tags. An unclosed ``<think>`` means thinking
    ate the whole output budget, so the visible part is empty.
    """
    raw = str(raw_content or "")
    thinking = ""
    visible = raw
    unterminated = False
    if reasoning_content is not None:
        thinking = str(reasoning_content or "")
    else:
        blocks = list(_THINK_BLOCK_RE.finditer(raw))
        if blocks:
            thinking = "\n".join(b.group(1) for b in blocks)
            visible = _THINK_BLOCK_RE.sub("", raw)
        elif "<think>" in raw:
            unterminated = True
            thinking = raw.split("<think>", 1)[1]
            visible = ""
    vis = visible.strip()
    return {
        "visible": vis,
        "thinking": thinking,
        "unterminated_thinking": unterminated,
        "finish_reason": finish_reason,
        "budget_exhausted": (finish_reason == "length") and not vis,
    }


def _default_boxed_extract(text: str) -> str:
    from training.schema_grounded.schema_validator import extract_boxed_answer

    return extract_boxed_answer(text)


def _default_answer_check(
    pred: str,
    gold: str,
    verify_fn: Optional[Callable[[str, str], bool]],
) -> tuple[bool, list[str]]:
    from training.schema_grounded.schema_validator import validate_g2_math_equivalence

    return validate_g2_math_equivalence(pred, gold, verify_fn=verify_fn)


def check_explanation_validity(
    *,
    visible: str,
    source_answer: str,
    visible_tokens: Optional[int],
    technical_failure: bool = False,
    unterminated_thinking: bool = False,
    max_visible_tokens: int = MAX_VISIBLE_TOKENS,
    boxed_extract: Optional[Callable[[str], str]] = None,
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    answer_check: Optional[Callable[[str, str], tuple[bool, list[str]]]] = None,
) -> tuple[bool, list[str]]:
    """Validity rules fixed by the card: no technical failure, non-empty visible
    part, visible part <= ``MAX_VISIBLE_TOKENS``, final ``\\boxed{}`` equal to
    source_answer.

    ``boxed_extract`` / ``answer_check`` default to kit-v19's schema_validator
    (``extract_boxed_answer`` / ``validate_g2_math_equivalence``); the cu04 unit
    tests inject stubs because math-verify is not installed there.
    """
    reasons: list[str] = []
    vis = str(visible or "")
    if technical_failure:
        reasons.append("technical_failure")
    if unterminated_thinking or not vis.strip():
        reasons.append("empty_visible")
    if visible_tokens is None:
        reasons.append("visible_token_count_unavailable")
    elif int(visible_tokens) > int(max_visible_tokens):
        reasons.append("visible_too_long")
    if vis.strip():
        extract = boxed_extract or _default_boxed_extract
        pred = str(extract(vis) or "").strip()
        if not pred:
            reasons.append("no_boxed_answer")
        else:
            check = answer_check or (lambda p, g: _default_answer_check(p, g, verify_fn))
            ok, g2_reasons = check(pred, str(source_answer or ""))
            if not ok:
                reasons.extend(g2_reasons or ["answer_mismatch"])
    return (not reasons), reasons


def summarize_slot_attempts(attempts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One explanation slot: first valid attempt wins, at most 2 resamples."""
    if not attempts:
        raise ValueError("slot needs at least one attempt")
    if len(attempts) > MAX_RESAMPLES_PER_SLOT + 1:
        raise ValueError(
            f"slot used {len(attempts)} attempts, cap is {MAX_RESAMPLES_PER_SLOT + 1}"
        )
    for idx, att in enumerate(attempts):
        if bool(att.get("valid")):
            return {
                "valid": True,
                "chosen_attempt_idx": idx,
                "resamples_used": idx,
                "attempts": idx + 1,
            }
    return {
        "valid": False,
        "chosen_attempt_idx": None,
        "resamples_used": len(attempts) - 1,
        "attempts": len(attempts),
    }


def summarize_problem_explanations(
    slot_summaries: Sequence[Mapping[str, Any]],
    *,
    expected_slots: int = EXPLANATIONS_PER_PROBLEM,
    min_valid: int = MIN_VALID_EXPLANATIONS,
) -> dict[str, Any]:
    """Problem-level accounting; fewer than ``min_valid`` valid explanations -> excluded.

    The smoke run uses 2 slots per problem, so the slot count and the exclusion
    threshold are parameters; the full run keeps the card's 8 / 6.
    """
    if len(slot_summaries) != int(expected_slots):
        raise ValueError(f"expected {int(expected_slots)} slots, got {len(slot_summaries)}")
    valid = sum(1 for s in slot_summaries if bool(s.get("valid")))
    resamples = sum(int(s.get("resamples_used") or 0) for s in slot_summaries)
    return {
        "valid_explanations": valid,
        "invalid_slots": len(slot_summaries) - valid,
        "resamples_used": resamples,
        "excluded": valid < int(min_valid),
    }


# ── post-test seeds ──────────────────────────────────────────────────────────

SEED_MASK = (1 << 63) - 1


def posttest_seed(
    *,
    line: str,
    arm: str,
    source_id: str,
    variant_id: str,
    attempt_idx: int,
) -> int:
    """Deterministic per-answer seed; the line tag keeps the two lines apart."""
    key = f"t063|{line}|{arm}|{source_id}|{variant_id}|{int(attempt_idx)}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & SEED_MASK


def assert_seed_sets_disjoint(a: Iterable[int], b: Iterable[int]) -> None:
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    overlap = sa & sb
    if overlap:
        raise AssertionError(f"post-test seed sets overlap on {len(overlap)} seeds")


# ── student context arms ─────────────────────────────────────────────────────


def pa3_style_note_content(problem: str, note: str) -> str:
    """Byte-identical wrapper of kit-v19 PA-3; only the note body changes."""
    return f"{ORIGINAL_PROBLEM_HEADER}\n{problem}\n\n{REFERENCE_SOLUTION_HEADER}\n{note}"


def build_student_context(
    arm: str,
    *,
    source_problem: str,
    note: Optional[str] = None,
) -> tuple[str, list[dict[str, str]]]:
    """Return (student_system_problem, transcript) for PA-0 / PA-3 / EX-j.

    PA-0: problem only, no note. PA-3 and EX-j: problem + one user note turn whose
    wrapper is kit-v19's PA-3 wrapper; PA-3 puts the 27B reference solution in it,
    EX-j puts one teacher explanation in it.
    """
    cid = str(arm or "").strip().upper()
    prob = str(source_problem or "").strip()
    if not prob:
        raise ValueError("student context requires non-empty source_problem")
    if cid == "PA-0":
        return prob, []
    if cid == "PA-3" or cid in EX_ARMS:
        body = str(note or "").strip()
        if not body:
            raise ValueError(f"{cid} requires non-empty note")
        return prob, [{"role": "user", "content": pa3_style_note_content(prob, body)}]
    raise ValueError(f"unknown arm {arm!r}")


def build_final_messages(
    arm: str,
    *,
    source_problem: str,
    transfer_problem: str,
    note: Optional[str] = None,
) -> list[dict[str, str]]:
    """Student-view final-attempt messages, built by the author's own template."""
    from eduardo.metrics import correctness as author_correctness

    sys_prob, transcript = build_student_context(
        arm, source_problem=source_problem, note=note
    )
    return author_correctness._build_final_attempt_messages(
        transcript,
        sys_prob,
        transfer_problem=transfer_problem,
        omit_teacher_turns=True,
    )


# ── guards ───────────────────────────────────────────────────────────────────


def assert_not_test_set_path(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in s:
            raise RuntimeError(f"forbidden test-set path token {tok!r} in {path}")


def assert_paths_safe(paths: Iterable[Any]) -> None:
    for p in paths:
        assert_not_test_set_path(p)


def assert_no_text_leak(
    obj: Any,
    *,
    allow_labels: Iterable[str] = (),
    forbidden_texts: Iterable[str] = (),
    _path: str = "root",
) -> None:
    """Screen / summary payloads may only carry ids, labels, counts and stats.

    Any string that is not an id-like token or an allow-listed label is treated
    as prose and rejected; error messages never echo the offending value.
    """
    allowed = frozenset(str(x) for x in allow_labels)
    forbidden = tuple(str(x) for x in forbidden_texts if str(x))
    stack: list[tuple[Any, str]] = [(obj, _path)]
    while stack:
        cur, path = stack.pop()
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                stack.append((v, f"{path}.{k}"))
        elif isinstance(cur, (list, tuple)):
            for i, v in enumerate(cur):
                stack.append((v, f"{path}[{i}]"))
        elif isinstance(cur, str):
            for f in forbidden:
                if f in cur:
                    raise AssertionError(f"forbidden text at {path} (len={len(cur)})")
            if cur in allowed:
                continue
            if not _ID_RE.match(cur):
                raise AssertionError(f"text-like value at {path} (len={len(cur)})")
        elif cur is None or isinstance(cur, (int, float, bool)):
            continue
        else:
            raise AssertionError(f"unsupported type at {path}: {type(cur).__name__}")


def assert_grader_packages() -> dict[str, str]:
    got: dict[str, str] = {}
    for name, want in EXPECTED_GRADER_PACKAGES.items():
        try:
            got[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"missing grader package {name}") from exc
        if got[name] != want:
            raise RuntimeError(f"grader package {name}={got[name]} expected {want}")
    return got
