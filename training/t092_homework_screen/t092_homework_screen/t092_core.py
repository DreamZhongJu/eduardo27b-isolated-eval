"""Core rules, exact §3 prompt, guards, prefilter, voting, and safe 0600 I/O for T-092.

Python 3.8+ compatible (runs on cu04 Python 3.8.2 and Pro 5000 Python 3.10+).
Strictly follows:
- No test-set access before freeze + dual review + owner approval.
- No student score reads, propagation, or logging.
- No file hashing (md5/sha256) or byte-by-byte verification (per 2026-12-26 rule).
- No raw problem/solution/response text printed to stdout or written into summaries.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

LABELS: Tuple[str, ...] = ("A", "B", "C", "D", "E")
KEEP_LABELS: FrozenSet[str] = frozenset(("C", "D"))
OUTCOME_BUCKETS: Tuple[str, ...] = (
    "prefilter_dropped",
    "missing_sol_dropped",
    "answer_only_dropped",
    "A",
    "B",
    "C",
    "D",
    "E",
    "no_majority",
    "failed",
    "excluded_paper_transfer",
    "excluded_unverified_origin",
    "excluded_overlap_sids",
    "duplicate_homework_dropped",
)

NUM_PLACEHOLDER = "<NUM>"
NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5  # 4/5 == 0.8 exact integer cross-multiplication

CALIB_DENOM = 94
CALIB_MIN_PASS = 85
MAX_PROMPT_REVISIONS = 1

VOTES_PER_PAIR = 3
MAX_PARSE_RETRIES_PER_VOTE = 1
MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95

MAX_GPUS = 8
MAX_WALL_SECONDS = 3 * 3600
SMOKE_MAX_WALL_SECONDS = 600
GPU_IDLE_MAX_MEM_MIB = 500

TRAIN_TARGET_PROBLEMS = 150
TRAIN_MIN_PROBLEMS = 100
DEV_MIN_PROBLEMS = 50
SPOTCHECK_MAX_PER_LABEL = 5
SPOTCHECK_LABELS: Tuple[str, ...] = ("A", "B", "C", "D")

EXPECTED_GRADING_VERSIONS: Dict[str, str] = {
    "math-verify": "0.8.0",
    "latex2sympy2-extended": "1.10.2",
    "latex2sympy2": "1.5.4",
}
REQUIRED_FAST_IMPORTS: Tuple[str, ...] = ("pyarrow.parquet", "math_verify", "latex2sympy2_extended", "latex2sympy2")
OPTIONAL_FAST_IMPORTS: Tuple[str, ...] = ("peft", "verl")
REQUIRED_QWEN4_IMPORTS: Tuple[str, ...] = ("torch", "vllm", "transformers")

FORBIDDEN_TEST_TOKENS: Tuple[str, ...] = (
    "author494",
    "t021_bundle",
    "t049_test",
    "t049_sw",
    "t056_test500",
    "test500",
    "test_set",
    "testset",
    "test.parquet",
    "test.jsonl",
    "self_built_499",
    "selfbuilt_499",
)

FORBIDDEN_SCORE_KEYS: FrozenSet[str] = frozenset((
    "student_score",
    "student_scores",
    "p_new",
    "p_pre",
    "n_correct",
    "n_correct_hybrid",
    "n_correct_rule",
    "n_scored",
    "wnorm",
    "wnorm_g_over_w",
    "g_over_w",
    "posttest",
    "posttest_score",
    "reward",
    "gain",
    "accuracy",
    "old_pre_solve",
))

# Keys forbidden inside summary JSON / stdout to prevent raw text leakage.
FORBIDDEN_TEXT_KEYS: FrozenSet[str] = frozenset((
    "problem",
    "example",
    "homework",
    "solution",
    "example_solution",
    "homework_solution",
    "ref_solution",
    "ground_truth_solution",
    "transfer_problem",
    "response",
    "raw_response",
    "raw_text",
    "failing_step",
    "reasoning",
    "thinking",
    "messages",
    "prompt",
    "answer",
))

# Exact §3 English judge prompt from 《作业不能只是换数字_Qwen4裁判_方案_20261230.md》.
JUDGE_PROMPT_V0 = (
    "You compare a HOMEWORK problem with a worked EXAMPLE. Decide how much a student\n"
    "must think beyond copying the example's solution.\n"
    "\n"
    "Do this in order:\n"
    "1. List the key steps of the example solution, numbered.\n"
    "2. List the key steps of the homework solution, numbered.\n"
    "3. Match them. For every homework step, write the example step it copies, or NEW.\n"
    "4. Say whether replacing names, numbers and story in the example solution\n"
    "   gives a complete correct solution to the homework.\n"
    "\n"
    "Then choose ONE label:\n"
    "A  Number swap: only numbers, names, story or wording differ. Every step matches.\n"
    "B  Minor edit: the same key steps, plus or minus one routine calculation.\n"
    "C  Same concept, changed reasoning: at least one KEY step is new, reversed or\n"
    "   must be set up differently, so copying the example solution fails.\n"
    "D  Same concept, different method: the example's method does not apply.\n"
    "E  Unrelated: the homework does not use the example's core concept.\n"
    "\n"
    "Rules:\n"
    "- Different story or harder arithmetic alone is still A.\n"
    "- Ignore difficulty. Judge only the solution steps.\n"
    "- For C or D, name the exact step where copying the example fails.\n"
    "  If you cannot name it, choose A or B.\n"
    "\n"
    "End with one line of JSON:\n"
    '{"label":"A|B|C|D|E","failing_step":"...","copy_works":true|false}\n'
    "\n"
    "[EXAMPLE] {example}\n"
    "[EXAMPLE SOLUTION] {example_solution}\n"
    "[HOMEWORK] {homework}\n"
    "[HOMEWORK SOLUTION] {homework_solution}"
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z_])")
_WS_RE = re.compile(r"\s+")
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_STEP_MARKER_RE = re.compile(r"(\n|\.|;|=|step\s+\d|\btherefore\b|\bthus\b|\bso\b|\bhence\b|\bthen\b)", re.IGNORECASE)


class SecurityBoundaryError(RuntimeError):
    """Raised when test-set, student-score, leakage, or resource guard triggers."""


def assert_not_test_path(path: Any, *, allow_test_tag: bool = False) -> None:
    if allow_test_tag:
        return
    candidates = [str(path or "")]
    try:
        candidates.append(str(Path(str(path)).resolve()))
    except Exception:
        pass
    for raw in candidates:
        low = raw.lower().replace("\\", "/")
        for tok in FORBIDDEN_TEST_TOKENS:
            if tok in low:
                raise SecurityBoundaryError(f"forbidden_test_path_token:{tok}")


def parse_variants_field(raw: Any) -> List[Dict[str, Any]]:
    """Parse parquet/jsonl variants field whether stored as list or JSON string."""
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        parsed = json.loads(s)
        if not isinstance(parsed, list):
            raise ValueError("variants_json_must_decode_to_list")
        return [dict(v) for v in parsed if isinstance(v, Mapping)]
    if isinstance(raw, (list, tuple)):
        return [dict(v) for v in raw if isinstance(v, Mapping)]
    raise ValueError(f"unsupported_variants_type:{type(raw).__name__}")


def assert_no_score_keys_in_judge_payload(payload: Mapping[str, Any]) -> None:
    for k in payload:
        if str(k).lower() in FORBIDDEN_SCORE_KEYS:
            raise SecurityBoundaryError(f"forbidden_score_key_in_judge_payload:{k}")


def assert_no_text_leak_in_summary(obj: Any, *, _path: str = "root") -> None:
    """Ensure summary dicts/lists contain only counts/IDs/short labels, never raw text."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_TEXT_KEYS:
                raise SecurityBoundaryError(f"forbidden_text_key_in_summary:{_path}.{k}")
            if kl in FORBIDDEN_SCORE_KEYS:
                raise SecurityBoundaryError(f"forbidden_score_key_in_summary:{_path}.{k}")
            assert_no_text_leak_in_summary(v, _path=f"{_path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_text_leak_in_summary(v, _path=f"{_path}[{i}]")
    elif isinstance(obj, str):
        if len(obj) > 220 or "\n" in obj:
            raise SecurityBoundaryError(f"suspicious_long_or_multiline_string_in_summary:{_path}")


def assert_resource_limits(
    *,
    num_gpus: int,
    max_wall_seconds: int,
    smoke: bool = False,
) -> None:
    if num_gpus < 0 or num_gpus > MAX_GPUS:
        raise SecurityBoundaryError(f"gpu_limit_exceeded:{num_gpus}>{MAX_GPUS}")
    cap = SMOKE_MAX_WALL_SECONDS if smoke else MAX_WALL_SECONDS
    if max_wall_seconds <= 0 or max_wall_seconds > cap:
        raise SecurityBoundaryError(f"wall_limit_exceeded:{max_wall_seconds}>{cap}")


def normalize_t023_text(text: Any) -> str:
    """NFKC + lowercase + collapsed whitespace (matches T-069 overlap check)."""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    return _WS_RE.sub(" ", s).strip()


def normalize_digits_for_prefilter(text: Any) -> str:
    """Normalize text and replace numeric literals with the same placeholder."""
    s = normalize_t023_text(text)
    s = _NUMBER_RE.sub(NUM_PLACEHOLDER, s)
    return _WS_RE.sub(" ", s).strip()


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> FrozenSet[str]:
    s = str(norm_text or "")
    if not s:
        return frozenset()
    if len(s) < n:
        return frozenset((s,))
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def jaccard_5gram_ratio(norm_a: str, norm_b: str, n: int = NGRAM_N) -> Tuple[int, int]:
    """Return exact (intersection_size, union_size) for character n-gram sets."""
    a = char_ngrams(norm_a, n=n)
    b = char_ngrams(norm_b, n=n)
    if not a and not b:
        return 0, 0
    inter = len(a & b)
    union = len(a | b)
    return inter, union


def jaccard_5gram_ge_08(norm_a: str, norm_b: str, n: int = NGRAM_N) -> bool:
    """Exact Jaccard(5-gram) >= 0.8 via integer cross-multiplication."""
    inter, union = jaccard_5gram_ratio(norm_a, norm_b, n=n)
    if union == 0:
        return False
    return JACCARD_DEN * inter >= JACCARD_NUM * union


def check_prefilter_similar(example_text: str, homework_text: str) -> Dict[str, Any]:
    """Rule prefilter: digit-placeholder normalized char 5-gram Jaccard >= 0.8."""
    a = normalize_digits_for_prefilter(example_text)
    b = normalize_digits_for_prefilter(homework_text)
    inter, union = jaccard_5gram_ratio(a, b, n=NGRAM_N)
    hit = bool(union > 0 and JACCARD_DEN * inter >= JACCARD_NUM * union)
    score = (inter / union) if union > 0 else 0.0
    return {
        "prefilter_hit": hit,
        "inter": inter,
        "union": union,
        "jaccard": round(score, 6),
    }


def check_author_overlap_3way(homework_text: str, author_transfer_text: str) -> Dict[str, bool]:
    """Check whether a homework text duplicates the author transfer problem (T-069 rule)."""
    ex_a = _WS_RE.sub(" ", str(author_transfer_text or "")).strip()
    ex_h = _WS_RE.sub(" ", str(homework_text or "")).strip()
    nk_a = normalize_t023_text(author_transfer_text)
    nk_h = normalize_t023_text(homework_text)
    is_exact = bool(ex_a and ex_h and ex_a == ex_h)
    is_nfkc = bool(nk_a and nk_h and nk_a == nk_h)
    is_jac5 = bool(nk_a and nk_h and jaccard_5gram_ge_08(nk_h, nk_a))
    return {
        "exact": is_exact,
        "nfkc": is_nfkc,
        "jaccard5": is_jac5,
        "any": is_exact or is_nfkc or is_jac5,
    }


_ANSWER_ONLY_PHRASE_RE = re.compile(
    r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is|:|=)\s*[^\n.]{1,40}\.?$",
    re.IGNORECASE,
)


def is_answer_only_solution(solution_text: Any, known_answer: Any = None) -> bool:
    """Detect strings that are empty or only a final answer without derivation steps."""
    s = str(solution_text or "").strip()
    if not s:
        return True
    # Strip trailing/wrapping \boxed{...}
    stripped = re.sub(r"\\boxed\s*\{([^{}]*)\}", r"\1", s).strip()
    stripped_no_ws = _WS_RE.sub("", stripped).lower().rstrip(".")
    if known_answer is not None:
        ans = str(known_answer).strip()
        ans_clean = _WS_RE.sub("", re.sub(r"\\boxed\s*\{([^{}]*)\}", r"\1", ans)).lower().rstrip(".")
        if ans_clean and stripped_no_ws == ans_clean:
            return True
    if _ANSWER_ONLY_PHRASE_RE.match(_WS_RE.sub(" ", stripped)):
        return True
    # Very short single token/number with no reasoning markers cannot be a worked solution.
    words = s.split()
    if len(words) < 6 and not _STEP_MARKER_RE.search(s):
        return True
    if len(s) < 20 and "=" not in s and len(words) < 5:
        return True
    return False


def build_judge_prompt(
    *,
    example: str,
    example_solution: str,
    homework: str,
    homework_solution: str,
    prompt_template: str = JUDGE_PROMPT_V0,
) -> str:
    """Render the blind comparison prompt with ONLY the 4 allowed fields."""
    if not str(example).strip() or not str(example_solution).strip():
        raise ValueError("example_and_solution_required")
    if not str(homework).strip() or not str(homework_solution).strip():
        raise ValueError("homework_and_solution_required")
    # Use direct replacement (not .format) so LaTeX braces {x} inside math problems never break.
    out = prompt_template
    out = out.replace("{example}", str(example).strip())
    out = out.replace("{example_solution}", str(example_solution).strip())
    out = out.replace("{homework}", str(homework).strip())
    out = out.replace("{homework_solution}", str(homework_solution).strip())
    return out


def validate_prompt_template(template: str) -> None:
    for placeholder in ("{example}", "{example_solution}", "{homework}", "{homework_solution}"):
        if placeholder not in template:
            raise ValueError(f"missing_placeholder:{placeholder}")
    # Ensure prompt never exposes banned metadata terms as placeholders.
    low = template.lower()
    for banned in ("{origin}", "{source}", "{difficulty}", "{ladder_rank}", "{old_label}", "{student_score}"):
        if banned in low:
            raise SecurityBoundaryError(f"forbidden_placeholder_in_prompt:{banned}")


@dataclass(frozen=True)
class ParsedVote:
    valid: bool
    parse_ok: bool
    label: Optional[str]
    failing_step: str
    copy_works: Optional[bool]
    reason: str


def _extract_last_json_object(raw_text: str) -> Optional[Mapping[str, Any]]:
    text = str(raw_text or "").strip()
    if not text:
        return None
    # Remove trailing markdown code fence if the model wrapped the final line.
    cleaned_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not cleaned_lines:
        return None
    # Try last non-empty line first, then handle ```json ... ``` closing block, then last {...} line.
    candidates: List[str] = [cleaned_lines[-1]]
    if len(cleaned_lines) >= 2 and cleaned_lines[-1] == "```":
        candidates.append(cleaned_lines[-2])
    for ln in reversed(cleaned_lines):
        stripped = _FENCE_RE.sub("", ln).strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            candidates.append(stripped)
            break
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if not (cand.startswith("{") and cand.endswith("}")):
            continue
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_judge_vote(raw_text: str) -> ParsedVote:
    """Strictly parse final JSON line and enforce C/D invalidation rule."""
    obj = _extract_last_json_object(raw_text)
    if obj is None:
        return ParsedVote(False, False, None, "", None, "parse_no_json_line")
    label = obj.get("label")
    if not isinstance(label, str) or label.strip().upper() not in LABELS:
        return ParsedVote(False, False, None, "", None, "parse_invalid_label")
    label_norm = label.strip().upper()
    copy_works = obj.get("copy_works")
    if not isinstance(copy_works, bool):
        return ParsedVote(False, False, None, "", None, "parse_invalid_copy_works")
    failing_step = obj.get("failing_step")
    if failing_step is None:
        failing_step_s = ""
    elif isinstance(failing_step, str):
        failing_step_s = failing_step.strip()
    else:
        return ParsedVote(False, False, None, "", None, "parse_invalid_failing_step")

    # C/D invalidation rule: copy_works must be False and failing_step non-empty.
    if label_norm in KEEP_LABELS:
        if copy_works is True:
            return ParsedVote(False, True, label_norm, failing_step_s, True, "invalid_cd_copy_works_true")
        bad_empty = failing_step_s.lower() in ("", "none", "n/a", "na", "null", "...")
        if bad_empty:
            return ParsedVote(False, True, label_norm, failing_step_s, copy_works, "invalid_cd_empty_failing_step")

    return ParsedVote(True, True, label_norm, failing_step_s, copy_works, "ok")


def aggregate_votes(votes: Sequence[ParsedVote]) -> Dict[str, Any]:
    """Majority over valid votes: >= 2 identical valid votes required."""
    valid_labels = [v.label for v in votes if v.valid and v.label in LABELS]
    invalid_cd = sum(1 for v in votes if v.parse_ok and not v.valid)
    parse_failed = sum(1 for v in votes if not v.parse_ok)

    counts: Dict[str, int] = {}
    for lb in valid_labels:
        assert lb is not None
        counts[lb] = counts.get(lb, 0) + 1

    winner: Optional[str] = None
    best_count = 0
    for lb, c in counts.items():
        if c > best_count:
            winner = lb
            best_count = c

    unanimous = False
    if winner is not None and best_count >= 2:
        # Check no tie at best_count (with 3 votes, impossible when >= 2, but guard anyway).
        top_labels = [lb for lb, c in counts.items() if c == best_count]
        if len(top_labels) != 1:
            winner = None
        else:
            unanimous = (len(valid_labels) == VOTES_PER_PAIR and best_count == VOTES_PER_PAIR)
    else:
        winner = None

    return {
        "final_label": winner,
        "status": "decided" if winner is not None else "no_majority",
        "vote_counts": counts,
        "valid_vote_count": len(valid_labels),
        "invalid_cd_votes": invalid_cd,
        "parse_failed_votes": parse_failed,
        "unanimous": unanimous,
    }


def difficulty_bucket(variant: Mapping[str, Any]) -> str:
    """Map ladder_rank / difficulty tag to a safe bucket label (easy/medium/hard/unknown)."""
    raw = variant.get("difficulty")
    if raw is None:
        raw = variant.get("difficulty_tier")
    if isinstance(raw, str) and raw.strip():
        low = raw.strip().lower()
        if low in ("easy", "medium", "hard"):
            return low
        if "easy" in low or "简单" in low:
            return "easy"
        if "med" in low or "中等" in low:
            return "medium"
        if "hard" in low or "困难" in low:
            return "hard"
    lr = variant.get("ladder_rank")
    if lr is not None:
        try:
            r = int(lr)
            if r <= 0:
                return "easy"
            if r == 1:
                return "medium"
            return "hard"
        except Exception:
            pass
    return "unknown"


def classify_origin(variant: Mapping[str, Any], *, sid: str, origin_map: Optional[Mapping[Tuple[str, str], str]] = None) -> str:
    """Classify homework origin strictly from explicit origin_map or structured origin field.

    NEVER guesses self_generated from variant_id prefixes; unknown sources return 'unknown'
    and are rejected from the main self-built exam/training pool.
    """
    vid = str(variant.get("variant_id") or "").strip()
    if origin_map is not None:
        mapped = origin_map.get((str(sid), vid))
        if mapped:
            low = str(mapped).strip().lower()
            if "paper" in low and "transfer" in low:
                return "paper_transfer"
            if low == "supplement_self_generated":
                return "supplement_self_generated"
            if low in ("self_generated", "self_gen", "self_built"):
                return "self_generated"
            return "other"
    for key in ("origin", "source"):
        val = variant.get(key)
        if val is not None:
            low = str(val).strip().lower()
            if "paper" in low and "transfer" in low:
                return "paper_transfer"
            if low == "supplement_self_generated":
                return "supplement_self_generated"
            if low in ("self_generated", "self_gen", "self_built"):
                return "self_generated"
            if low:
                return "other"
    return "unknown"


def _atomic_write_bytes_0600(path: Path, data: bytes, *, allow_overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not allow_overwrite:
        raise FileExistsError(f"refuse_overwrite_existing_output:{path}")
    fd, tmp_name = tempfile.mkstemp(prefix=".t092_tmp_", dir=str(path.parent))
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, str(path))
        os.chmod(str(path), 0o600)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_json_0600(path: Path, obj: Any, *, allow_overwrite: bool = False) -> None:
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes_0600(path, raw, allow_overwrite=allow_overwrite)


def write_jsonl_0600(path: Path, rows: Iterable[Mapping[str, Any]], *, allow_overwrite: bool = False) -> int:
    lines: List[str] = []
    for row in rows:
        lines.append(json.dumps(dict(row), ensure_ascii=False, sort_keys=True))
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    _atomic_write_bytes_0600(path, data, allow_overwrite=allow_overwrite)
    return len(lines)


def append_jsonl_0600(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)
    try:
        os.chmod(str(path), 0o600)
    except OSError:
        pass


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def format_machine_summary(fields: Mapping[str, Any]) -> str:
    """Emit fixed one-key-per-line summary starting with status/rc/calls/failures."""
    ordered_keys = ["status", "rc", "calls", "failures"]
    lines: List[str] = []
    for k in ordered_keys:
        if k in fields:
            lines.append(f"{k}: {fields[k]}")
    for k, v in fields.items():
        if k in ordered_keys:
            continue
        if isinstance(v, (dict, list, tuple)):
            lines.append(f"{k}: {json.dumps(v, ensure_ascii=True, sort_keys=True)}")
        else:
            lines.append(f"{k}: {v}")
    return "\n".join(lines)
