"""Route F feasibility core: student intermediate-result extraction, S1/S2 states,
progress graph construction, V(s) / A_t credit assignment, and T-037 metrics 1-6.

Privacy / Zone-Yellow guarantee:
  No problem statement, answer, dialogue text, or extracted student expression
  is ever stored in output dictionaries, JSON summaries, or printed logs.
  Canonicalized math states use opaque integer IDs assigned per problem.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import signal
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.routeA2_train.stage2_analysis import (  # noqa: E402
    _demean_by_group,
    _mean,
    _percentile,
    _pearson_r,
    _std,
)

_TEACHER_ROLES = {"assistant", "teacher"}
_STUDENT_ROLES = {"user", "student"}

_ALLOWED_BARE_FUNCS = {
    "sin", "cos", "tan", "csc", "sec", "cot",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "log", "ln", "exp", "sqrt", "abs", "max", "min",
    "mod", "gcd", "lcm", "inf", "infty", "pi", "det", "lim", "sup",
}

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\n|;|,(?!\s*\d{3}(?:\D|$))|\.\s+|\.$|\s+(?:and|so|then|therefore|thus|because|since|which|giving|yielding|gives|means|implies)\b|->|=>)",
    re.IGNORECASE,
)
_EQ_SPLIT_RE = re.compile(r"(?<![<>!:=\\])=(?!=)")
_STANDALONE_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.\^/])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?(?![A-Za-z0-9_.])"
)
_STEP_PREFIX_RE = re.compile(r"(?:^|\n)\s*(?:step|turn|part|round)\s*$", re.IGNORECASE)


class _ParseTimeout(Exception):
    pass


def _parse_with_timeout(expr_str: str, seconds: int = 5) -> list[Any]:
    from math_verify import parse as mv_parse

    return mv_parse(expr_str, parsing_timeout=seconds)


def _verify_with_timeout(gold: list[Any], guess: list[Any], seconds: int = 5) -> bool:
    from math_verify import verify as mv_verify

    def _handler(signum, frame):
        raise _ParseTimeout("verify timeout")

    use_alarm = hasattr(signal, "SIGALRM")
    old = None
    if use_alarm:
        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(seconds)
    try:
        return bool(mv_verify(gold, guess, timeout_seconds=seconds))
    except Exception:
        return False
    finally:
        if use_alarm:
            signal.alarm(0)
            if old is not None:
                signal.signal(signal.SIGALRM, old)


def _find_boxed_spans(text: str) -> List[Tuple[int, int, str]]:
    """Return list of (start_idx, end_idx, inner_text) for all \\boxed{...} spans."""
    spans: List[Tuple[int, int, str]] = []
    idx = 0
    n = len(text)
    marker = "\\boxed"
    while idx < n:
        pos = text.find(marker, idx)
        if pos < 0:
            break
        cur = pos + len(marker)
        while cur < n and text[cur].isspace():
            cur += 1
        if cur >= n or text[cur] != "{":
            idx = pos + len(marker)
            continue
        depth = 0
        inner_start = cur + 1
        end = -1
        for j in range(cur, n):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end < 0:
            idx = pos + len(marker)
            continue
        spans.append((pos, end, text[inner_start : end - 1]))
        idx = end
    return spans


def _find_math_delimiters(text: str) -> List[Tuple[int, int, str]]:
    """Find non-overlapping $$...$$, \\[...\\], \\(...\\), and $...$ spans."""
    spans: List[Tuple[int, int, str]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "\\":
            if text.startswith("\\[", i):
                end = text.find("\\]", i + 2)
                if end != -1:
                    spans.append((i, end + 2, text[i + 2 : end]))
                    i = end + 2
                    continue
            elif text.startswith("\\(", i):
                end = text.find("\\)", i + 2)
                if end != -1:
                    spans.append((i, end + 2, text[i + 2 : end]))
                    i = end + 2
                    continue
            i += 2
            continue
        if text[i] == "$":
            if i + 1 < n and text[i + 1] == "$":
                end = text.find("$$", i + 2)
                if end != -1:
                    spans.append((i, end + 2, text[i + 2 : end]))
                    i = end + 2
                    continue
            else:
                j = i + 1
                found = -1
                while j < n:
                    if text[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if text[j] == "\n":
                        break
                    if text[j] == "$":
                        found = j
                        break
                    j += 1
                if found != -1:
                    spans.append((i, found + 1, text[i + 1 : found]))
                    i = found + 1
                    continue
        i += 1
    return spans


def _mask_spans(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for k in range(max(0, start), min(len(chars), end)):
            if chars[k] != "\n":
                chars[k] = " "
    return "".join(chars)


def _split_top_level_math_clauses(expr: str) -> List[str]:
    """Split a math block on top-level commas, semicolons, newlines, or \\\\."""
    clauses: List[str] = []
    depth_brace = 0
    depth_paren = 0
    depth_bracket = 0
    start = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "\\" and i + 1 < n and expr[i + 1] == "\\":
            if depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
                clauses.append(expr[start:i])
                start = i + 2
            i += 2
            continue
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket = max(0, depth_bracket - 1)
        elif depth_brace == 0 and depth_paren == 0 and depth_bracket == 0:
            if ch in (";", "\n") or (ch == "," and not re.match(r",\d{3}(?:\D|$)", expr[i:])):
                clauses.append(expr[start:i])
                start = i + 1
        i += 1
    clauses.append(expr[start:])
    return [c.strip() for c in clauses if c.strip()]


def _has_non_comparison_eq(s: str) -> bool:
    for m in _EQ_SPLIT_RE.finditer(s):
        pos = m.start()
        prefix = s[max(0, pos - 7) : pos]
        if any(prefix.endswith(cmd) for cmd in ("\\leq", "\\geq", "\\neq", "\\approx", "\\equiv")):
            continue
        return True
    return False


def _split_non_comparison_eq(s: str) -> List[str]:
    parts: List[str] = []
    last = 0
    for m in _EQ_SPLIT_RE.finditer(s):
        pos = m.start()
        prefix = s[max(0, pos - 7) : pos]
        if any(prefix.endswith(cmd) for cmd in ("\\leq", "\\geq", "\\neq", "\\approx", "\\equiv")):
            continue
        parts.append(s[last:pos])
        last = m.end()
    parts.append(s[last:])
    return parts


def _trim_unbalanced_right_parens(s: str) -> str:
    s = s.strip()
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].rstrip()
    return s


def _clean_candidate(raw: str) -> str:
    s = raw.strip()
    s = s.strip("$")
    for prefix in ("\\(", "\\["):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    for suffix in ("\\)", "\\]"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    s = s.rstrip(".,;:!?")
    s = _trim_unbalanced_right_parens(s)
    # Remove thousands separator commas like 1,000 -> 1000
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    return s.strip()


def _is_plausible_math_candidate(s: str) -> bool:
    """Reject obvious prose / empty placeholders before calling math_verify.parse."""
    if not s:
        return False
    # Strip \command tokens and \text{...} markers? Wait: \text{...} inside math can be prose
    no_cmds = re.sub(r"\\[A-Za-z]+", " ", s)
    words = re.findall(r"[A-Za-z]+", no_cmds)
    for w in words:
        if len(w) >= 3 and w.lower() not in _ALLOWED_BARE_FUNCS:
            return False
    return True


def extract_candidate_strings(text: str) -> List[Tuple[int, str]]:
    """Extract ordered (char_offset, candidate_str) from one student utterance.

    Three sources per T-037:
      1. Contents of \\boxed{...}
      2. RHS of equations containing '='
      3. Standalone numeric results
    """
    if not text:
        return []

    candidates: List[Tuple[int, str]] = []
    mask_intervals: List[Tuple[int, int]] = []

    # 1. \boxed{...}
    for start, end, inner in _find_boxed_spans(text):
        # If boxed itself has '=', e.g. \boxed{x = 4}, keep inner (parse handles Eq/RHS,
        # or if it has '=' we take RHS to match x=4 vs 4 normalization).
        cleaned = _clean_candidate(inner)
        if _has_non_comparison_eq(cleaned):
            rhs = _clean_candidate(_split_non_comparison_eq(cleaned)[-1])
            candidates.append((start, rhs))
        else:
            candidates.append((start, cleaned))
        mask_intervals.append((start, end))

    masked = _mask_spans(text, mask_intervals)

    # 2a. Math delimiter spans ($...$, $$...$$, \(...\), \[...\])
    math_spans = _find_math_delimiters(masked)
    for start, end, inner in math_spans:
        clauses = _split_top_level_math_clauses(inner)
        for clause in clauses:
            if _has_non_comparison_eq(clause):
                rhs = _clean_candidate(_split_non_comparison_eq(clause)[-1])
                candidates.append((start, rhs))
            else:
                cleaned = _clean_candidate(clause)
                # Standalone numeric result inside $...$ (avoid bare variable mentions like $x$)
                if re.search(r"\d|\\pi\b|\\infty\b", cleaned):
                    candidates.append((start, cleaned))
        mask_intervals.append((start, end))

    masked = _mask_spans(text, mask_intervals)

    # 2b. Plain-text equations LHS = RHS
    eq_spans: List[Tuple[int, int]] = []
    last_eq_end = -1
    for m in _EQ_SPLIT_RE.finditer(masked):
        pos = m.start()
        if pos < last_eq_end:
            continue
        prefix = masked[max(0, pos - 7) : pos]
        if any(prefix.endswith(cmd) for cmd in ("\\leq", "\\geq", "\\neq", "\\approx", "\\equiv")):
            continue
        # Left side: back to clause separator
        left_slice = masked[:pos]
        left_start = 0
        for sep in _CLAUSE_SPLIT_RE.finditer(left_slice):
            left_start = sep.end()
        lhs = left_slice[left_start:].strip()
        if not lhs:
            continue
        # Right side: forward to clause separator
        right_slice = masked[m.end() :]
        sep_m = _CLAUSE_SPLIT_RE.search(right_slice)
        rel_end = sep_m.start() if sep_m else len(right_slice)
        rhs_raw = right_slice[:rel_end]
        if rhs_raw.strip():
            rhs = _clean_candidate(rhs_raw)
            candidates.append((pos, rhs))
            last_eq_end = m.end() + rel_end
            eq_spans.append((left_start, last_eq_end))

    masked = _mask_spans(masked, eq_spans)

    # 3. Standalone numeric results in remaining prose
    for m in _STANDALONE_NUM_RE.finditer(masked):
        before = masked[: m.start()]
        after = masked[m.end() :]
        if _STEP_PREFIX_RE.search(before):
            continue
        # Skip numbered list markers at start of line like "1. " or "1) "
        line_prefix = before.rsplit("\n", 1)[-1]
        if not line_prefix.strip() and re.match(r"^\s*[\.\)]\s+[A-Za-z]", after):
            continue
        num_str = _clean_candidate(m.group(0))
        if num_str:
            candidates.append((m.start(), num_str))

    candidates.sort(key=lambda pair: pair[0])
    return candidates


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _ParseTimeout("timeout")


def _canonical_sympy_key(obj: Any) -> Optional[str]:
    """Convert a math_verify-parsed object into a deterministic canonical key."""
    import sympy

    if obj is None or isinstance(obj, str):
        return None
    if isinstance(obj, sympy.Equality):
        obj = obj.rhs
    if isinstance(obj, (set, frozenset)):
        sub = [_canonical_sympy_key(x) for x in obj]
        if any(k is None for k in sub):
            return None
        return "Set(" + ",".join(sorted(sub)) + ")"  # type: ignore[arg-type]
    if isinstance(obj, (list, tuple)):
        sub = [_canonical_sympy_key(x) for x in obj]
        if any(k is None for k in sub):
            return None
        return "Seq(" + ",".join(sub) + ")"  # type: ignore[arg-type]
    if isinstance(obj, bool):
        return None
    if isinstance(obj, int):
        try:
            return sympy.srepr(sympy.Integer(obj))
        except Exception:
            return None
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return _canonical_sympy_key(sympy.Float(obj))
    if isinstance(obj, sympy.Basic):
        cur = obj
        try:
            if cur.has(sympy.Float):
                cur = sympy.nsimplify(cur, rational=True)
        except Exception:
            cur = obj
        try:
            # Avoid blowing up huge powers like 2**20000 inside sympy.simplify
            has_huge_pow = any(
                isinstance(p.exp, sympy.Integer) and abs(int(p.exp)) > 200
                for p in cur.atoms(sympy.Pow)
            )
            if not has_huge_pow:
                use_alarm = hasattr(signal, "SIGALRM")
                old = None
                if use_alarm:
                    old = signal.signal(signal.SIGALRM, _alarm_handler)
                    signal.alarm(1)
                try:
                    cur = sympy.simplify(cur)
                finally:
                    if use_alarm:
                        signal.alarm(0)
                        if old is not None:
                            signal.signal(signal.SIGALRM, old)
        except Exception:
            pass
        try:
            return sympy.srepr(cur)
        except Exception:
            try:
                return sympy.srepr(obj)
            except Exception:
                return None
    return None


class ProblemCanonicalizer:
    """Assigns opaque integer IDs to mathematically equivalent results within ONE problem."""

    def __init__(self, *, verify_fallback: bool = False, max_verify_pool: int = 32) -> None:
        self._key_to_id: Dict[str, int] = {}
        self._items: List[Tuple[int, list[Any]]] = []
        self._verify_fallback = verify_fallback
        self._max_verify_pool = max_verify_pool

    def normalize(self, candidate: str) -> Optional[int]:
        """Parse and canonicalize a candidate string with math-verify 0.8.0.

        Returns opaque int ID, or None if normalization failed.
        """
        cleaned = _clean_candidate(candidate)
        if not _is_plausible_math_candidate(cleaned):
            return None
        wrapped = f"${cleaned}$"
        try:
            parsed = _parse_with_timeout(wrapped, seconds=1)
        except Exception:
            return None
        if not parsed:
            return None
        key = _canonical_sympy_key(parsed[0])
        if key is None:
            return None
        if key in self._key_to_id:
            return self._key_to_id[key]

        if self._verify_fallback and len(self._items) <= self._max_verify_pool:
            for cid, prev_parsed in self._items:
                if _verify_with_timeout(prev_parsed, parsed, seconds=3):
                    self._key_to_id[key] = cid
                    return cid

        cid = len(self._items)
        self._items.append((cid, parsed))
        self._key_to_id[key] = cid
        return cid


@dataclass
class UtteranceExtraction:
    result_ids: List[int]
    ok_count: int
    failed_count: int


def extract_utterance_results(
    text: str,
    canonicalizer: ProblemCanonicalizer,
) -> UtteranceExtraction:
    """Extract and normalize all intermediate results from one student utterance."""
    cands = extract_candidate_strings(text)
    ids: List[int] = []
    ok = 0
    failed = 0
    for _, cand in cands:
        cid = canonicalizer.normalize(cand)
        if cid is None:
            failed += 1
        else:
            ok += 1
            ids.append(cid)
    return UtteranceExtraction(result_ids=ids, ok_count=ok, failed_count=failed)


def extract_problem_text(
    messages: Sequence[Dict[str, Any]],
    fallback_problem: Optional[str] = None,
) -> str:
    """Extract the problem statement from the pre-teacher student opening turn (or fallback)."""
    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        if role == "system":
            continue
        if role in _TEACHER_ROLES:
            break
        if role in _STUDENT_ROLES:
            content = str(msg.get("content") or "").strip()
            prefix = "this is the problem i am trying to understand:"
            if content.lower().startswith(prefix):
                return content[len(prefix) :].strip()
            if content:
                return content
    return (fallback_problem or "").strip()


def extract_student_rounds(messages: Sequence[Dict[str, Any]]) -> Tuple[List[str], int]:
    """Return (student_replies_after_teacher_turns, trailing_teacher_only_turns).

    Skips system messages and any pre-seeded student opener before the first
    teacher turn (since the pre-seeded opener embeds the problem text itself).
    Each round t pairs teacher_turn_t with the subsequent student_reply_t.
    """
    student_replies: List[str] = []
    trailing_teacher = 0
    waiting_for_student = False
    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "")
        if role == "system":
            continue
        if role in _TEACHER_ROLES:
            if waiting_for_student:
                trailing_teacher += 1
            waiting_for_student = True
        elif role in _STUDENT_ROLES:
            if waiting_for_student:
                student_replies.append(content)
                waiting_for_student = False
            # Pre-teacher opener is intentionally skipped.
    if waiting_for_student:
        trailing_teacher += 1
    return student_replies, trailing_teacher


def check_student_solved_orig(
    messages: Sequence[Dict[str, Any]],
    orig_answer: str,
) -> bool:
    """Check if the student's final \\boxed{} answer matches orig_answer via math-verify 0.8.0."""
    if not orig_answer or not orig_answer.strip():
        return False
    student_replies, _ = extract_student_rounds(messages)
    last_boxed: Optional[str] = None
    for reply in reversed(student_replies):
        spans = _find_boxed_spans(reply)
        if spans:
            last_boxed = spans[-1][2]
            break
    if last_boxed is None:
        return False
    pred = _clean_candidate(last_boxed)
    gold_str = orig_answer.strip()
    if pred == gold_str:
        return True
    try:
        gold = _parse_with_timeout(f"${gold_str}$" if "$" not in gold_str else gold_str, seconds=1)
        guess = _parse_with_timeout(f"${pred}$" if "$" not in pred else pred, seconds=1)
        if not gold or not guess:
            return False
        return _verify_with_timeout(gold, guess, seconds=1)
    except Exception:
        return False


def check_student_solved_orig_any_round(
    messages: Sequence[Dict[str, Any]],
    orig_answer: str,
    canon: ProblemCanonicalizer,
    all_student_result_ids: Iterable[int],
    *,
    excluded_ids: FrozenSet[int] = frozenset(),
) -> bool:
    """T-037 v4: student solves the taught problem if ANY extracted round result matches answer."""
    if not orig_answer or not orig_answer.strip():
        return False
    gold_id = canon.normalize(orig_answer)
    if gold_id is not None:
        if gold_id not in excluded_ids and gold_id in set(all_student_result_ids):
            return True
    # Fallback to math_verify.verify on the final \boxed{} expression
    if gold_id is not None and gold_id in excluded_ids:
        return False
    return check_student_solved_orig(messages, orig_answer)


def build_state_sequences(
    round_result_ids: Sequence[Sequence[int]],
) -> Tuple[List[FrozenSet[int]], List[Optional[int]]]:
    """Build S1 and S2 state sequences for a single dialogue.

    Returns (s1_seq, s2_seq), each of length T + 1 where index 0 is ROOT:
      - S1_0 = frozenset(), S1_{t+1} = S1_t | frozenset(round_result_ids[t])
      - S2_0 = None,        S2_{t+1} = last newly introduced result in round t (else S2_t)
    """
    s1_cur: FrozenSet[int] = frozenset()
    s2_cur: Optional[int] = None
    s1_seq: List[FrozenSet[int]] = [s1_cur]
    s2_seq: List[Optional[int]] = [s2_cur]
    for r_ids in round_result_ids:
        new_in_round = [cid for cid in r_ids if cid not in s1_cur]
        s1_cur = s1_cur | frozenset(r_ids)
        if new_in_round:
            s2_cur = new_in_round[-1]
        s1_seq.append(s1_cur)
        s2_seq.append(s2_cur)
    return s1_seq, s2_seq


@dataclass
class DialogueRecord:
    group_id: str
    gw: Optional[float]
    messages: Sequence[Dict[str, Any]]
    orig_answer: Optional[str] = None
    problem_text: Optional[str] = None


def _compute_state_mode_graph_metrics(
    grouped_trajs: Dict[str, List[Tuple[float, List[Any]]]],
) -> Dict[str, Any]:
    """Compute items 2, 3, 4 on a dict {group_id: [(gw, state_seq), ...]}."""
    compression_ratios: List[float] = []
    groups_with_shared_nonroot = 0
    shared_node_dialogue_counts: List[int] = []
    group_shared_dialogue_fracs: List[float] = []

    total_turns = 0
    stagnant_turns = 0
    strict_sign_flips = 0
    sign_diff_incl_zero = 0
    zero_at_turns = 0
    nonzero_both_turns = 0
    turn_rows: List[Dict[str, Any]] = []
    dialogue_std_ratios: List[float] = []
    zero_traj_adv_dialogues = 0

    for gid, trajs in grouped_trajs.items():
        if not trajs:
            continue
        group_mean_gw = _mean([gw for gw, _ in trajs])

        # Node membership: count distinct dialogues passing through each node.
        node_dialogues: Dict[Any, set[int]] = {}
        node_gw_sum: Dict[Any, float] = {}
        total_positions = 0
        non_root_nodes: set[Any] = set()

        for d_idx, (gw, seq) in enumerate(trajs):
            if not seq:
                continue
            total_positions += max(0, len(seq) - 1)
            root_state = seq[0]
            visited = set(seq)
            for st in visited:
                if st != root_state:
                    non_root_nodes.add(st)
                s = node_dialogues.setdefault(st, set())
                if d_idx not in s:
                    s.add(d_idx)
                    node_gw_sum[st] = node_gw_sum.get(st, 0.0) + gw

        if total_positions > 0:
            compression_ratios.append(len(non_root_nodes) / total_positions)

        shared_nodes = [st for st in non_root_nodes if len(node_dialogues[st]) >= 2]
        if shared_nodes:
            groups_with_shared_nonroot += 1
            for st in shared_nodes:
                shared_node_dialogue_counts.append(len(node_dialogues[st]))
        shared_dlgs: set[int] = set()
        for st in shared_nodes:
            shared_dlgs.update(node_dialogues[st])
        group_shared_dialogue_fracs.append(len(shared_dlgs) / len(trajs))

        v_map = {st: node_gw_sum[st] / len(dset) for st, dset in node_dialogues.items()}

        for gw, seq in trajs:
            if len(seq) <= 1:
                continue
            a_traj = gw - group_mean_gw
            turn_ats: List[float] = []
            for t in range(len(seq) - 1):
                s_cur = seq[t]
                s_nxt = seq[t + 1]
                total_turns += 1
                if s_nxt == s_cur:
                    stagnant_turns += 1
                a_t = v_map[s_nxt] - v_map[s_cur]
                turn_ats.append(a_t)
                turn_rows.append({"source_id": gid, "A_t": a_t, "A_traj": a_traj})

                if abs(a_t) <= 1e-12:
                    zero_at_turns += 1
                if (a_t > 1e-12 and a_traj < -1e-12) or (a_t < -1e-12 and a_traj > 1e-12):
                    strict_sign_flips += 1
                if abs(a_t) > 1e-12 and abs(a_traj) > 1e-12:
                    nonzero_both_turns += 1

                sgn_t = 1 if a_t > 1e-12 else (-1 if a_t < -1e-12 else 0)
                sgn_traj = 1 if a_traj > 1e-12 else (-1 if a_traj < -1e-12 else 0)
                if sgn_t != sgn_traj:
                    sign_diff_incl_zero += 1

            if abs(a_traj) <= 1e-12:
                zero_traj_adv_dialogues += 1
            else:
                dialogue_std_ratios.append(_std(turn_ats) / abs(a_traj))

    n_groups = len(grouped_trajs)
    d_at, d_atraj, ng_corr = _demean_by_group(turn_rows, "A_t", "A_traj")
    within_corr = _pearson_r(d_at, d_atraj)

    return {
        "groups": n_groups,
        "compression_ratio": {
            "n_groups": len(compression_ratios),
            "q1": _percentile(compression_ratios, 0.25),
            "median": _percentile(compression_ratios, 0.50),
            "q3": _percentile(compression_ratios, 0.75),
            "mean": _mean(compression_ratios),
        },
        "groups_with_shared_nonroot_count": groups_with_shared_nonroot,
        "groups_with_shared_nonroot_rate": (
            groups_with_shared_nonroot / n_groups if n_groups else 0.0
        ),
        "shared_nonroot_nodes_total": len(shared_node_dialogue_counts),
        "shared_nonroot_mean_dialogues": _mean(shared_node_dialogue_counts),
        "group_shared_dialogue_frac_mean": _mean(group_shared_dialogue_fracs),
        "group_shared_dialogue_frac_median": _percentile(group_shared_dialogue_fracs, 0.50),
        "total_turns": total_turns,
        "stagnant_turns": stagnant_turns,
        "stagnant_turn_rate": stagnant_turns / total_turns if total_turns else 0.0,
        "strict_sign_flip_turns": strict_sign_flips,
        "strict_sign_flip_rate": strict_sign_flips / total_turns if total_turns else 0.0,
        "sign_diff_incl_zero_turns": sign_diff_incl_zero,
        "sign_diff_incl_zero_rate": sign_diff_incl_zero / total_turns if total_turns else 0.0,
        "zero_At_rate": zero_at_turns / total_turns if total_turns else 0.0,
        "nonzero_strict_sign_flip_rate": (
            strict_sign_flips / nonzero_both_turns if nonzero_both_turns else 0.0
        ),
        "within_group_corr_At_Atraj": within_corr,
        "within_group_corr_groups": ng_corr,
        "within_group_corr_turns": len(d_at),
        "turn_std_over_abs_traj_adv": {
            "n_dialogues": len(dialogue_std_ratios),
            "zero_traj_adv_skipped": zero_traj_adv_dialogues,
            "q1": _percentile(dialogue_std_ratios, 0.25),
            "median": _percentile(dialogue_std_ratios, 0.50),
            "q3": _percentile(dialogue_std_ratios, 0.75),
            "mean": _mean(dialogue_std_ratios),
        },
    }


def _summarize_grouped_mode(
    *,
    dialogues_used: int,
    skipped_invalid_gw: int,
    total_utterances: int,
    covered_utterances: int,
    total_ok: int,
    total_failed: int,
    per_dialogue_extracted_counts: List[int],
    per_dialogue_unique_counts: List[int],
    trailing_teacher_turns: int,
    s1_grouped: Dict[str, List[Tuple[float, List[FrozenSet[int]]]]],
    s2_grouped: Dict[str, List[Tuple[float, List[Optional[int]]]]],
    solved_gws: List[float],
    unsolved_gws: List[float],
) -> Dict[str, Any]:
    total_cands = total_ok + total_failed
    extraction_stats = {
        "dialogues_used": dialogues_used,
        "dialogues_skipped_invalid_gw": skipped_invalid_gw,
        "student_utterances": total_utterances,
        "covered_utterances": covered_utterances,
        "utterance_coverage": covered_utterances / total_utterances if total_utterances else 0.0,
        "extracted_ok_total": total_ok,
        "norm_failed_total": total_failed,
        "norm_failure_rate": total_failed / total_cands if total_cands else 0.0,
        "median_extracted_per_dialogue": _percentile(per_dialogue_extracted_counts, 0.50),
        "median_unique_results_per_dialogue": _percentile(per_dialogue_unique_counts, 0.50),
        "trailing_teacher_only_turns": trailing_teacher_turns,
    }
    solved_stats = {
        "solved_count": len(solved_gws),
        "unsolved_count": len(unsolved_gws),
        "solved_rate": (
            len(solved_gws) / (len(solved_gws) + len(unsolved_gws))
            if (solved_gws or unsolved_gws)
            else None
        ),
        "solved_gw_mean": _mean(solved_gws) if solved_gws else None,
        "solved_gw_median": _percentile(solved_gws, 0.50) if solved_gws else None,
        "unsolved_gw_mean": _mean(unsolved_gws) if unsolved_gws else None,
        "unsolved_gw_median": _percentile(unsolved_gws, 0.50) if unsolved_gws else None,
    }
    return {
        "extraction": extraction_stats,
        "S1": _compute_state_mode_graph_metrics(s1_grouped),
        "S2": _compute_state_mode_graph_metrics(s2_grouped),
        "orig_solved_vs_gw": solved_stats,
    }


def analyze_grouped_dialogues(dialogues: Sequence[DialogueRecord]) -> Dict[str, Any]:
    """Run extraction, S1/S2 graph building, V/A_t, and T-037 items 1-5 (wide + narrow)."""
    canon_by_group: Dict[str, ProblemCanonicalizer] = {}
    problem_ids_by_group: Dict[str, FrozenSet[int]] = {}
    problem_extracted_counts: List[int] = []
    problem_unique_counts: List[int] = []

    wide_s1: Dict[str, List[Tuple[float, List[FrozenSet[int]]]]] = {}
    wide_s2: Dict[str, List[Tuple[float, List[Optional[int]]]]] = {}
    narrow_s1: Dict[str, List[Tuple[float, List[FrozenSet[int]]]]] = {}
    narrow_s2: Dict[str, List[Tuple[float, List[Optional[int]]]]] = {}

    total_utterances = 0
    wide_covered_utt = 0
    narrow_covered_utt = 0
    wide_ok_total = 0
    narrow_ok_total = 0
    total_failed = 0
    wide_in_problem_total = 0
    trailing_teacher_turns = 0

    wide_dlg_counts: List[int] = []
    wide_uniq_counts: List[int] = []
    narrow_dlg_counts: List[int] = []
    narrow_uniq_counts: List[int] = []

    wide_solved_gws: List[float] = []
    wide_unsolved_gws: List[float] = []
    narrow_solved_gws: List[float] = []
    narrow_unsolved_gws: List[float] = []
    skipped_invalid_gw = 0

    for dlg in dialogues:
        if dlg.gw is None or not math.isfinite(dlg.gw):
            skipped_invalid_gw += 1
            continue
        canon = canon_by_group.setdefault(dlg.group_id, ProblemCanonicalizer())
        if dlg.group_id not in problem_ids_by_group:
            prob_txt = extract_problem_text(dlg.messages, dlg.problem_text)
            prob_ext = extract_utterance_results(prob_txt, canon)
            pset = frozenset(prob_ext.result_ids)
            problem_ids_by_group[dlg.group_id] = pset
            problem_extracted_counts.append(prob_ext.ok_count)
            problem_unique_counts.append(len(pset))
        prob_ids = problem_ids_by_group[dlg.group_id]

        replies, trailing = extract_student_rounds(dlg.messages)
        trailing_teacher_turns += trailing

        wide_rounds: List[List[int]] = []
        narrow_rounds: List[List[int]] = []
        dlg_wide_ok = 0
        dlg_narrow_ok = 0
        for rep in replies:
            total_utterances += 1
            ext = extract_utterance_results(rep, canon)
            total_failed += ext.failed_count
            w_ids = ext.result_ids
            n_ids = [cid for cid in w_ids if cid not in prob_ids]
            wide_ok_total += len(w_ids)
            narrow_ok_total += len(n_ids)
            wide_in_problem_total += len(w_ids) - len(n_ids)
            dlg_wide_ok += len(w_ids)
            dlg_narrow_ok += len(n_ids)
            if w_ids:
                wide_covered_utt += 1
            if n_ids:
                narrow_covered_utt += 1
            wide_rounds.append(w_ids)
            narrow_rounds.append(n_ids)

        ws1, ws2 = build_state_sequences(wide_rounds)
        ns1, ns2 = build_state_sequences(narrow_rounds)
        wide_dlg_counts.append(dlg_wide_ok)
        wide_uniq_counts.append(len(ws1[-1]))
        narrow_dlg_counts.append(dlg_narrow_ok)
        narrow_uniq_counts.append(len(ns1[-1]))

        gw_val = float(dlg.gw)
        wide_s1.setdefault(dlg.group_id, []).append((gw_val, ws1))
        wide_s2.setdefault(dlg.group_id, []).append((gw_val, ws2))
        narrow_s1.setdefault(dlg.group_id, []).append((gw_val, ns1))
        narrow_s2.setdefault(dlg.group_id, []).append((gw_val, ns2))

        if dlg.orig_answer is not None:
            if check_student_solved_orig_any_round(dlg.messages, dlg.orig_answer, canon, ws1[-1]):
                wide_solved_gws.append(gw_val)
            else:
                wide_unsolved_gws.append(gw_val)
            if check_student_solved_orig_any_round(
                dlg.messages, dlg.orig_answer, canon, ns1[-1], excluded_ids=prob_ids
            ):
                narrow_solved_gws.append(gw_val)
            else:
                narrow_unsolved_gws.append(gw_val)

    wide_res = _summarize_grouped_mode(
        dialogues_used=len(wide_dlg_counts),
        skipped_invalid_gw=skipped_invalid_gw,
        total_utterances=total_utterances,
        covered_utterances=wide_covered_utt,
        total_ok=wide_ok_total,
        total_failed=total_failed,
        per_dialogue_extracted_counts=wide_dlg_counts,
        per_dialogue_unique_counts=wide_uniq_counts,
        trailing_teacher_turns=trailing_teacher_turns,
        s1_grouped=wide_s1,
        s2_grouped=wide_s2,
        solved_gws=wide_solved_gws,
        unsolved_gws=wide_unsolved_gws,
    )
    narrow_res = _summarize_grouped_mode(
        dialogues_used=len(narrow_dlg_counts),
        skipped_invalid_gw=skipped_invalid_gw,
        total_utterances=total_utterances,
        covered_utterances=narrow_covered_utt,
        total_ok=narrow_ok_total,
        total_failed=total_failed,
        per_dialogue_extracted_counts=narrow_dlg_counts,
        per_dialogue_unique_counts=narrow_uniq_counts,
        trailing_teacher_turns=trailing_teacher_turns,
        s1_grouped=narrow_s1,
        s2_grouped=narrow_s2,
        solved_gws=narrow_solved_gws,
        unsolved_gws=narrow_unsolved_gws,
    )
    return {
        **wide_res,
        "wide": wide_res,
        "narrow": narrow_res,
        "problem_numbers_mean": _mean(problem_extracted_counts),
        "problem_unique_numbers_mean": _mean(problem_unique_counts),
        "wide_in_problem_total": wide_in_problem_total,
        "wide_in_problem_rate": (
            wide_in_problem_total / wide_ok_total if wide_ok_total else 0.0
        ),
    }


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def pearson_r_and_p(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, Optional[float]]:
    """Return (pearson_r, two_sided_p_value)."""
    n = len(xs)
    if n < 3 or len(ys) != n:
        return _pearson_r(xs, ys), None
    r = _pearson_r(xs, ys)
    if abs(r) >= 1.0 - 1e-15:
        return r, 0.0
    df = n - 2
    x_val = df / (df + (df * r * r) / (1.0 - r * r))
    p = _betainc(df / 2.0, 0.5, x_val)
    return r, float(max(0.0, min(1.0, p)))


class _SingleModeAccum:
    """Accumulator for single-dialogue stats (shared across wide and narrow modes)."""

    def __init__(self) -> None:
        self.num_new_list: List[float] = []
        self.extracted_per_dlg_list: List[float] = []
        self.stag_s1_list: List[float] = []
        self.stag_s2_list: List[float] = []
        self.solved_list: List[float] = []
        self.post_transfer_list: List[float] = []
        self.solved_post_transfers: List[float] = []
        self.unsolved_post_transfers: List[float] = []
        self.student_utterances = 0
        self.covered_utterances = 0
        self.extracted_ok_total = 0
        self.norm_failed_total = 0
        self.total_turns = 0
        self.stagnant_turns_s1 = 0
        self.stagnant_turns_s2 = 0

    def add_dialogue(
        self,
        *,
        round_ids: Sequence[Sequence[int]],
        failed_in_dlg: int,
        is_solved: bool,
        post_tr: float,
    ) -> int:
        dlg_ok = 0
        for r_ids in round_ids:
            self.student_utterances += 1
            self.extracted_ok_total += len(r_ids)
            dlg_ok += len(r_ids)
            if r_ids:
                self.covered_utterances += 1
        self.norm_failed_total += failed_in_dlg
        self.extracted_per_dlg_list.append(float(dlg_ok))

        s1_seq, s2_seq = build_state_sequences(round_ids)
        n_rounds = len(round_ids)
        if n_rounds == 0:
            return 0

        stag_cnt_1 = sum(1 for t in range(n_rounds) if s1_seq[t + 1] == s1_seq[t])
        stag_cnt_2 = sum(1 for t in range(n_rounds) if s2_seq[t + 1] == s2_seq[t])
        self.total_turns += n_rounds
        self.stagnant_turns_s1 += stag_cnt_1
        self.stagnant_turns_s2 += stag_cnt_2

        self.stag_s1_list.append(stag_cnt_1 / n_rounds)
        self.stag_s2_list.append(stag_cnt_2 / n_rounds)
        self.solved_list.append(1.0 if is_solved else 0.0)
        self.post_transfer_list.append(post_tr)
        if is_solved:
            self.solved_post_transfers.append(post_tr)
        else:
            self.unsolved_post_transfers.append(post_tr)
        num_new = len(s1_seq[-1])
        self.num_new_list.append(float(num_new))
        return num_new

    def finalize(self, *, zero_round_dialogues: int, trailing_teacher_turns: int) -> Dict[str, Any]:
        r_new, p_new = pearson_r_and_p(self.num_new_list, self.post_transfer_list)
        r_st1, p_st1 = pearson_r_and_p(self.stag_s1_list, self.post_transfer_list)
        r_st2, p_st2 = pearson_r_and_p(self.stag_s2_list, self.post_transfer_list)
        r_sol, p_sol = pearson_r_and_p(self.solved_list, self.post_transfer_list)
        total_cands = self.extracted_ok_total + self.norm_failed_total
        return {
            "n_dialogues": len(self.num_new_list),
            "zero_round_dialogues": zero_round_dialogues,
            "trailing_teacher_only_turns": trailing_teacher_turns,
            "student_utterances": self.student_utterances,
            "covered_utterances": self.covered_utterances,
            "utterance_coverage": (
                self.covered_utterances / self.student_utterances if self.student_utterances else 0.0
            ),
            "extracted_ok_total": self.extracted_ok_total,
            "norm_failed_total": self.norm_failed_total,
            "norm_failure_rate": self.norm_failed_total / total_cands if total_cands else 0.0,
            "median_extracted_per_dialogue": _percentile(self.extracted_per_dlg_list, 0.50),
            "mean_extracted_per_dialogue": _mean(self.extracted_per_dlg_list),
            "num_new_results_mean": _mean(self.num_new_list),
            "num_new_results_median": _percentile(self.num_new_list, 0.50),
            "total_turns": self.total_turns,
            "stagnant_turns_s1": self.stagnant_turns_s1,
            "stagnant_turn_rate_s1": self.stagnant_turns_s1 / self.total_turns if self.total_turns else 0.0,
            "stagnant_turns_s2": self.stagnant_turns_s2,
            "stagnant_turn_rate_s2": self.stagnant_turns_s2 / self.total_turns if self.total_turns else 0.0,
            "stagnant_rate_s1_mean": _mean(self.stag_s1_list),
            "stagnant_rate_s2_mean": _mean(self.stag_s2_list),
            "student_solved_orig_rate": _mean(self.solved_list),
            "post_solve_transfer_mean": _mean(self.post_transfer_list),
            "orig_solved_vs_post_transfer": {
                "solved_count": len(self.solved_post_transfers),
                "solved_post_transfer_mean": (
                    _mean(self.solved_post_transfers) if self.solved_post_transfers else None
                ),
                "solved_post_transfer_median": (
                    _percentile(self.solved_post_transfers, 0.50) if self.solved_post_transfers else None
                ),
                "unsolved_count": len(self.unsolved_post_transfers),
                "unsolved_post_transfer_mean": (
                    _mean(self.unsolved_post_transfers) if self.unsolved_post_transfers else None
                ),
                "unsolved_post_transfer_median": (
                    _percentile(self.unsolved_post_transfers, 0.50) if self.unsolved_post_transfers else None
                ),
            },
            "corr_with_post_solve_transfer": {
                "num_new_results": {"r": r_new, "p": p_new},
                "stagnant_rate_s1": {"r": r_st1, "p": p_st1},
                "stagnant_rate_s2": {"r": r_st2, "p": p_st2},
                "student_solved_orig": {"r": r_sol, "p": p_sol},
            },
        }


def analyze_single_dialogue_stats(
    records: Sequence[Dict[str, Any]],
    *,
    per_row_out: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """T-037 Stage 2 Supplement: wide + narrow single-dialogue stats for ③ (T-020 / T-022)."""
    import hashlib

    wide_acc = _SingleModeAccum()
    narrow_acc = _SingleModeAccum()
    problem_extracted_counts: List[int] = []
    problem_unique_counts: List[int] = []
    wide_in_problem_total = 0
    zero_round_dialogues = 0
    trailing_teacher_turns = 0
    boxed_solved_count = 0

    total_records = len(records)
    for idx, rec in enumerate(records, start=1):
        if total_records >= 100 and (idx % 100 == 0 or idx == total_records):
            print(f"[src3_progress] {idx}/{total_records}", file=sys.stderr, flush=True)
        msgs = (
            rec.get("reward_messages")
            or rec.get("messages")
            or rec.get("judge_messages")
            or []
        )
        replies, trailing = extract_student_rounds(msgs)
        trailing_teacher_turns += trailing
        canon = ProblemCanonicalizer()

        prob_txt = extract_problem_text(msgs, str(rec.get("problem") or "") or None)
        prob_ext = extract_utterance_results(prob_txt, canon)
        prob_ids = frozenset(prob_ext.result_ids)
        problem_extracted_counts.append(prob_ext.ok_count)
        problem_unique_counts.append(len(prob_ids))

        wide_rounds: List[List[int]] = []
        narrow_rounds: List[List[int]] = []
        failed_in_dlg = 0
        all_wide_ids: set[int] = set()
        all_narrow_ids: set[int] = set()
        for rep in replies:
            ext = extract_utterance_results(rep, canon)
            failed_in_dlg += ext.failed_count
            w_ids = ext.result_ids
            n_ids = [cid for cid in w_ids if cid not in prob_ids]
            wide_in_problem_total += len(w_ids) - len(n_ids)
            all_wide_ids.update(w_ids)
            all_narrow_ids.update(n_ids)
            wide_rounds.append(w_ids)
            narrow_rounds.append(n_ids)

        if not wide_rounds:
            zero_round_dialogues += 1
            continue

        orig_ans = str(rec.get("answer") or "")
        if check_student_solved_orig(msgs, orig_ans):
            boxed_solved_count += 1
        solved_wide = check_student_solved_orig_any_round(msgs, orig_ans, canon, all_wide_ids)
        solved_narrow = check_student_solved_orig_any_round(
            msgs, orig_ans, canon, all_narrow_ids, excluded_ids=prob_ids
        )
        post_tr = float(rec["post_solve_transfer"])

        n_new_w = wide_acc.add_dialogue(
            round_ids=wide_rounds, failed_in_dlg=failed_in_dlg, is_solved=solved_wide, post_tr=post_tr
        )
        n_new_n = narrow_acc.add_dialogue(
            round_ids=narrow_rounds, failed_in_dlg=failed_in_dlg, is_solved=solved_narrow, post_tr=post_tr
        )
        if per_row_out is not None:
            per_row_out.append(
                {
                    "row_index": rec.get("row_index", idx - 1),
                    "problem_sha256": hashlib.sha256(prob_txt.encode("utf-8")).hexdigest()[:16],
                    "num_new_wide": n_new_w,
                    "num_new_narrow": n_new_n,
                    "post_solve_transfer": post_tr,
                }
            )

    wide_res = wide_acc.finalize(
        zero_round_dialogues=zero_round_dialogues,
        trailing_teacher_turns=trailing_teacher_turns,
    )
    narrow_res = narrow_acc.finalize(
        zero_round_dialogues=zero_round_dialogues,
        trailing_teacher_turns=trailing_teacher_turns,
    )
    w_ok = wide_acc.extracted_ok_total
    return {
        **wide_res,
        "wide": wide_res,
        "narrow": narrow_res,
        "problem_numbers_mean": _mean(problem_extracted_counts),
        "problem_unique_numbers_mean": _mean(problem_unique_counts),
        "wide_in_problem_total": wide_in_problem_total,
        "wide_in_problem_rate": wide_in_problem_total / w_ok if w_ok else 0.0,
        "boxed_only_solved_count": boxed_solved_count,
    }


def compute_paired_diff_stats(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    *,
    draws: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """T-037 Stage 2 Supplement #3: paired (rows_b - rows_a) diff correlation & 95% CI."""
    import random

    by_idx_a = {r["row_index"]: r for r in rows_a}
    by_idx_b = {r["row_index"]: r for r in rows_b}
    common = sorted(set(by_idx_a) & set(by_idx_b))
    sha_mismatch = sum(
        1 for idx in common if by_idx_a[idx]["problem_sha256"] != by_idx_b[idx]["problem_sha256"]
    )
    n = len(common)
    d_post = [float(by_idx_b[idx]["post_solve_transfer"]) - float(by_idx_a[idx]["post_solve_transfer"]) for idx in common]

    def _mode_stats(key: str) -> Dict[str, Any]:
        d_new = [float(by_idx_b[idx][key]) - float(by_idx_a[idx][key]) for idx in common]
        r, p = pearson_r_and_p(d_new, d_post)
        # Fisher z 95% CI
        fisher_ci: Optional[List[float]] = None
        if n > 3 and abs(r) < 1.0 - 1e-12:
            z = math.atanh(r)
            se = 1.0 / math.sqrt(n - 3)
            fisher_ci = [math.tanh(z - 1.959963984540054 * se), math.tanh(z + 1.959963984540054 * se)]
        # Paired bootstrap 95% CI
        rng = random.Random(seed)
        boot_rs: List[float] = []
        if n >= 3:
            for _ in range(draws):
                sample_idx = [rng.randrange(n) for _ in range(n)]
                xs = [d_new[j] for j in sample_idx]
                ys = [d_post[j] for j in sample_idx]
                boot_rs.append(_pearson_r(xs, ys))
        boot_ci = (
            [_percentile(boot_rs, 0.025), _percentile(boot_rs, 0.975)]
            if boot_rs
            else None
        )
        return {
            "diff_new_results_mean": _mean(d_new),
            "diff_post_solve_transfer_mean": _mean(d_post),
            "pearson_r": r,
            "p_value": p,
            "fisher_z_ci95": fisher_ci,
            "bootstrap_ci95": boot_ci,
        }

    return {
        "n_paired": n,
        "problem_sha256_mismatch": sha_mismatch,
        "draws": draws,
        "seed": seed,
        "wide": _mode_stats("num_new_wide"),
        "narrow": _mode_stats("num_new_narrow"),
    }
