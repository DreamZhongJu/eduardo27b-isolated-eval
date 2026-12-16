"""T-069 core: constants, pinned hashes, seeds, disjointness checks, reading
rules, and test-set / zero-text-leak guards.

Import time is stdlib only so cu04 unit tests need no Pro 5000 environment.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent

SFT_ARM = "CS-BSP-27B-SFT"
PA0_ARM = "PA-0"
PA3_ARM = "PA-3"

EXPLANATIONS_PER_PROBLEM = 8
MIN_PAIRED_SLOTS = 6
MAX_EXCLUDED_PROBLEMS = 10
MAX_VISIBLE_TOKENS = 8192
DIALOGUES_PER_PROBLEM = 4
TOTAL_ATTEMPTS = 16

EX_SLOTS = tuple(range(1, EXPLANATIONS_PER_PROBLEM + 1))
EX_ARMS = tuple(f"EX-{j}" for j in EX_SLOTS)
CLEAN_EX_ARMS = tuple(f"CLEAN-EX-{j}" for j in EX_SLOTS)
RAW_EX_ARMS = tuple(f"RAW-EX-{j}" for j in EX_SLOTS)

DIALOGUE_ARMS = (SFT_ARM,)
STATIC_NOTE_ARMS = (PA0_ARM, PA3_ARM)
ALL_ARM_NAMES = STATIC_NOTE_ARMS + CLEAN_EX_ARMS + RAW_EX_ARMS + DIALOGUE_ARMS

LINES = ("self_built", "author")
DEFAULT_SEED = 42
DEFAULT_DRAWS = 10000
POSITIVE_CONTROL_THRESHOLD = 0.20
T065_GATE_MIN_TWO_LINE_MEAN = 0.02

SEED_PREFIX = "t069"
SEED_MASK = (1 << 63) - 1

# Audited T-053 kit v5 builder lock (identical to T-064; never copied or rewritten).
T053_BATCH_N_CLIENTS_REL = "training/cs_bsp_t052/batch_n_clients.py"
T053_BATCH_N_CLIENTS_SHA256 = (
    "947a39c670a1ad5fdbea022551e33d8a0472cbd9d073ff7cc02fcb86f47e39ce"
)
T053_KIT_V5_SHA256 = (
    "5b30d5c4e59c415f8d130be4277ca616f60c1e22eaf8ae46d7ba4b7624bf5aa9"
)

INPUT_KEYS = (
    "val_parquet",
    "ref_solutions",
    "author_lookup",
    "t063_rejudge",
    "t053_sft",
)

# All five inputs are identical to T-064 (same hashes locked in T-064 stage 0).
EXPECTED_INPUT_SHA256 = {
    "val_parquet": "9a6808eacdf3facfdeb39566dce26f13f6b46c8b9c332e1fd2853709f398355f",
    "ref_solutions": "2816082b0eb4136b5716c2d217e46e7aeedf84a90900ea25e07636ad08a35279",
    "author_lookup": "4747764f1ed578b712d67093ebbbb6b1a55f8d7497fb05580c334293a95bdbe9",
    "t063_rejudge": "2c1b630ef6fd9daa7b6247eb1ad1ddabb446212cb47ec19159a66bba7e408a11",
    "t053_sft": "e0e45baec2fae6c03b9be29286cd560803e4ed44cb2511756e15c3d85170de1e",
}

# T-063 posttest records sha256 (same pin as T-064 stage 0; read-only for old-batch recompute)
EXPECTED_T063_POSTTEST_SHA256 = (
    "77b16f27485ab887427c0a1b7bd50bcc0f585c8e29e6097ca4dd8b82b8008490"
)
EXPECTED_T023_MEASURED_SHA256 = (
    "9ff8449b781906290f9b671bc5be1982ca31e5401ebfba485474d475a60752ce"
)
NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5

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


class InputPinMissing(RuntimeError):
    """An input file has no pinned sha256 yet; the run must not start."""


class InputHashMismatch(RuntimeError):
    """An input file does not match its pinned sha256."""


class DialogueLayoutError(RuntimeError):
    """A T-053 transcript file does not hold the expected dialogues."""


class VariantOverlapError(AssertionError):
    """Self-built homework variants overlap with the author transfer problem."""


class SeedCollisionError(AssertionError):
    """Duplicate or cross-line overlapping post-test seeds detected."""


class BudgetMismatchError(AssertionError):
    """Per-variant attempt allocation does not match T-064's 16-attempt budget."""


def clean_arm_name(slot: int) -> str:
    return f"CLEAN-EX-{int(slot)}"


def raw_arm_name(slot: int) -> str:
    return f"RAW-EX-{int(slot)}"


def ex_arm_name(slot: int) -> str:
    return f"EX-{int(slot)}"


def parse_explanation_arm(arm: str) -> Optional[tuple]:
    """Return ('CLEAN'|'RAW', slot_int) for explanation arms, else None."""
    s = str(arm or "")
    for prefix, kind in (("CLEAN-EX-", "CLEAN"), ("RAW-EX-", "RAW")):
        if s.startswith(prefix):
            tail = s[len(prefix) :]
            if tail.isdigit():
                return kind, int(tail)
    return None


def file_sha256(path: Any) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Any) -> list:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"missing input file: {p.name}")
    out = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                out.append(json.loads(raw))
    return out


# ── post-test seeds ─────────────────────────────────────────────────────────


def posttest_seed(
    *,
    line: str,
    arm: str,
    source_id: str,
    dialogue_idx: int,
    variant_id: str,
    attempt_idx: int,
) -> int:
    """Deterministic per-answer seed with ``t069|`` prefix."""
    key = (
        f"{SEED_PREFIX}|{line}|{arm}|{source_id}|d{int(dialogue_idx)}"
        f"|{variant_id}|{int(attempt_idx)}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & SEED_MASK


def _t065_seed_local(
    *,
    stage: str,
    line: str,
    arm: str,
    sid: str,
    context_idx: int,
    variant_id: str,
    attempt_idx: int,
) -> int:
    key = (
        f"t065|{stage}|{line}|{arm}|{sid}|c{int(context_idx)}"
        f"|{variant_id}|{int(attempt_idx)}"
    )
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & SEED_MASK


def assert_seed_sets_disjoint(a: Iterable[int], b: Iterable[int]) -> None:
    sa, sb = set(int(x) for x in a), set(int(x) for x in b)
    overlap = sa & sb
    if overlap:
        raise SeedCollisionError(f"post-test seed sets overlap on {len(overlap)} seeds")


def assert_seeds_disjoint_from_prior_tasks(
    *,
    source_ids: Sequence[str],
    variant_id: str = "v1",
    attempt_idx: int = 0,
) -> dict:
    """Assert T-069 seeds never collide with T-063, T-064, or T-065 seeds."""
    from training.t063_example_homework.t063_core import posttest_seed as t063_seed
    from training.t064_same_batch_sft.t064_core import posttest_seed as t064_seed

    t069_seeds: set = set()
    t063_seeds: set = set()
    t064_seeds: set = set()
    t065_seeds: set = set()

    for sid in source_ids:
        for line in LINES:
            for arm in ALL_ARM_NAMES:
                d_indices = range(DIALOGUES_PER_PROBLEM) if arm == SFT_ARM else (0,)
                for d_idx in d_indices:
                    s69 = posttest_seed(
                        line=line,
                        arm=arm,
                        source_id=sid,
                        dialogue_idx=d_idx,
                        variant_id=variant_id,
                        attempt_idx=attempt_idx,
                    )
                    t069_seeds.add(s69)
                    t063_seeds.add(
                        t063_seed(
                            line=line,
                            arm=arm,
                            source_id=sid,
                            variant_id=variant_id,
                            attempt_idx=attempt_idx,
                        )
                    )
                    t064_seeds.add(
                        t064_seed(
                            line=line,
                            arm=arm,
                            source_id=sid,
                            dialogue_idx=d_idx,
                            variant_id=variant_id,
                            attempt_idx=attempt_idx,
                        )
                    )
                    for stage in ("stage1", "stage2"):
                        t065_seeds.add(
                            _t065_seed_local(
                                stage=stage,
                                line=line,
                                arm=arm,
                                sid=sid,
                                context_idx=d_idx,
                                variant_id=variant_id,
                                attempt_idx=attempt_idx,
                            )
                        )
            for old_arm in EX_ARMS + ("EX-pickA", "EX-pickS"):
                t063_seeds.add(
                    t063_seed(
                        line=line,
                        arm=old_arm,
                        source_id=sid,
                        variant_id=variant_id,
                        attempt_idx=attempt_idx,
                    )
                )
                t064_seeds.add(
                    t064_seed(
                        line=line,
                        arm=old_arm,
                        source_id=sid,
                        dialogue_idx=0,
                        variant_id=variant_id,
                        attempt_idx=attempt_idx,
                    )
                )

    assert_seed_sets_disjoint(t069_seeds, t063_seeds)
    assert_seed_sets_disjoint(t069_seeds, t064_seeds)
    assert_seed_sets_disjoint(t069_seeds, t065_seeds)
    return {
        "t069_checked": len(t069_seeds),
        "t063_checked": len(t063_seeds),
        "t064_checked": len(t064_seeds),
        "t065_checked": len(t065_seeds),
    }


# ── variant non-overlap & card v3 3-way filtering ────────────────────────────

import re as _re
import unicodedata as _unicodedata

_LATEX_SPACE_RE = _re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
_WS_RE = _re.compile(r"\s+")


def _norm_text(text: Any) -> str:
    return " ".join(str(text or "").split()).strip()


def _norm_t023(text: Any) -> str:
    s = str(text or "")
    if not s:
        return ""
    s = _unicodedata.normalize("NFKC", s)
    s = _LATEX_SPACE_RE.sub("", s)
    return _WS_RE.sub("", s)


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> frozenset:
    """Character n-gram set matching T-041 overlap_check.py."""
    s = str(norm_text or "")
    if not s:
        return frozenset()
    if len(s) < int(n):
        return frozenset((s,))
    return frozenset(s[i : i + int(n)] for i in range(len(s) - int(n) + 1))


def jaccard_5gram_score(norm_a: str, norm_b: str, n: int = NGRAM_N) -> float:
    a = char_ngrams(norm_a, n=n)
    b = char_ngrams(norm_b, n=n)
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def jaccard_5gram_ge(
    norm_a: str,
    norm_b: str,
    *,
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
    n: int = NGRAM_N,
) -> bool:
    """Exact integer comparison |A & B| / |A | B| >= num / den (default 4/5 = 0.8)."""
    a = char_ngrams(norm_a, n=n)
    b = char_ngrams(norm_b, n=n)
    if not a or not b:
        return False
    la, lb = len(a), len(b)
    if la * int(den) < lb * int(num) or lb * int(den) < la * int(num):
        return False
    inter = len(a & b)
    union = la + lb - inter
    return inter * int(den) >= union * int(num)


def load_t023_origin_map(
    path: Any,
    *,
    expected_sha256: Optional[str] = EXPECTED_T023_MEASURED_SHA256,
) -> dict:
    """Read (source_id, variant_id) -> origin from T-023 routeA_stage2_measured.jsonl."""
    p = Path(path)
    assert_not_test_set_path(p)
    if not p.is_file():
        raise FileNotFoundError(f"missing T-023 measured file: {p.name}")
    if expected_sha256:
        sha = file_sha256(p)
        if sha != str(expected_sha256).strip().lower():
            raise InputHashMismatch("t023_measured sha256 mismatch")
    out: dict = {}
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            sid = str(row.get("source_id"))
            for v in row.get("variants") or []:
                vid = str(v.get("variant_id") or "")
                orig = str(v.get("origin") or "").strip()
                if vid and orig:
                    out[(sid, vid)] = orig
    return out


def classify_variant_origin(
    v: Mapping[str, Any],
    *,
    sid: Optional[str] = None,
    origin_map: Optional[Mapping[tuple, str]] = None,
) -> str:
    """Classify a self-built variant's origin into a safe ID-like label."""
    if origin_map is not None and sid is not None:
        vid0 = str(v.get("variant_id") or "")
        mapped = origin_map.get((str(sid), vid0))
        if mapped:
            low = str(mapped).strip().lower().replace(" ", "_")
            return _re.sub(r"[^A-Za-z0-9_.-]+", "_", low)[:40] or "other"
    for key in ("origin", "source", "generation_tier", "tier"):
        val = str(v.get(key) or "").strip()
        if val:
            low = val.lower().replace(" ", "_")
            if "paper_transfer" in low or ("paper" in low and "transfer" in low):
                return "paper_transfer"
            if "self_generated" in low or "self_gen" in low:
                return "self_generated"
            return _re.sub(r"[^A-Za-z0-9_.-]+", "_", low)[:40] or "other"
    vid = str(v.get("variant_id") or "").lower()
    if "paper_transfer" in vid or "transfer" in vid:
        return "paper_transfer"
    if "self_generated" in vid or "self_gen" in vid or vid.startswith("self"):
        return "self_generated"
    for tier in ("easier", "nearby", "harder"):
        if tier in vid:
            return tier
    return "other"


def _variant_overlap_flags(v_problem: Any, auth_problem: Any) -> tuple:
    """Return (is_exact, is_nfkc, is_jaccard5) against the author transfer problem."""
    a_exact = _norm_text(auth_problem)
    a_nfkc = _norm_t023(auth_problem)
    v_exact = _norm_text(v_problem)
    v_nfkc = _norm_t023(v_problem)
    is_exact = bool(a_exact and v_exact and v_exact == a_exact)
    is_nfkc = bool(a_nfkc and v_nfkc and v_nfkc == a_nfkc)
    is_jac5 = bool(a_nfkc and v_nfkc and jaccard_5gram_ge(v_nfkc, a_nfkc))
    return is_exact, is_nfkc, is_jac5


def inspect_two_line_variants(
    problems: Mapping[str, Mapping[str, Any]],
    author_lookup: Mapping[str, Mapping[str, Any]],
    sids: Sequence[str],
    *,
    origin_map: Optional[Mapping[tuple, str]] = None,
) -> dict:
    """Counts-only 3-way diagnostic of self-built vs author variant overlap.

    Checks exact whitespace-normalized equality, T-023 NFKC equality, and
    character 5-gram Jaccard >= 0.8 on normalized text, plus layout checks.
    """
    n_problems = 0
    n_self_variants = 0
    n_author_variants = 0
    empty_self = 0
    dup_id_probs = 0
    auth_id_coll_probs = 0
    exact_overlap_probs = 0
    exact_overlap_vars = 0
    nfkc_overlap_probs = 0
    nfkc_overlap_vars = 0
    jac5_overlap_probs = 0
    jac5_overlap_vars = 0
    any_overlap_probs = 0
    any_overlap_vars = 0
    overlap_paper_transfer_id = 0
    nonoverlap_self_vars_total = 0
    probs_with_nonoverlap_self = 0
    by_origin: dict = {}

    for sid in sids:
        n_problems += 1
        prob = problems[str(sid)]
        self_vars = list(prob.get("variants") or [])
        if not self_vars:
            empty_self += 1
            continue
        seen_ids: set = set()
        has_dup = False
        auth = author_lookup.get(str(sid)) or {}
        auth_raw = auth.get("transfer_problem")
        if _norm_text(auth_raw):
            n_author_variants += 1

        p_exact = p_nfkc = p_jac5 = p_any = False
        prob_nonoverlap = 0

        for idx, v in enumerate(self_vars):
            n_self_variants += 1
            orig = classify_variant_origin(v, sid=str(sid), origin_map=origin_map)
            by_origin[orig] = by_origin.get(orig, 0) + 1
            vid = str(v.get("variant_id") or f"v{idx}")
            if vid in seen_ids:
                has_dup = True
            seen_ids.add(vid)

            is_exact, is_nfkc, is_jac5 = _variant_overlap_flags(v.get("problem"), auth_raw)
            if is_exact:
                exact_overlap_vars += 1
                p_exact = True
            if is_nfkc:
                nfkc_overlap_vars += 1
                p_nfkc = True
            if is_jac5:
                jac5_overlap_vars += 1
                p_jac5 = True
            if is_exact or is_nfkc or is_jac5:
                any_overlap_vars += 1
                p_any = True
                if orig == "paper_transfer":
                    overlap_paper_transfer_id += 1
            else:
                prob_nonoverlap += 1

        if has_dup:
            dup_id_probs += 1
        if _norm_text(auth_raw) and "author_transfer" in seen_ids:
            auth_id_coll_probs += 1
        if p_exact:
            exact_overlap_probs += 1
        if p_nfkc:
            nfkc_overlap_probs += 1
        if p_jac5:
            jac5_overlap_probs += 1
        if p_any:
            any_overlap_probs += 1
        nonoverlap_self_vars_total += prob_nonoverlap
        if prob_nonoverlap > 0:
            probs_with_nonoverlap_self += 1

    overlaps = empty_self + dup_id_probs + auth_id_coll_probs + any_overlap_vars
    return {
        "problems_checked": n_problems,
        "self_variants_checked": n_self_variants,
        "author_variants_checked": n_author_variants,
        "empty_self_variants_problems": empty_self,
        "duplicate_self_variant_id_problems": dup_id_probs,
        "author_id_collision_problems": auth_id_coll_probs,
        "exact_text_overlap_problems": exact_overlap_probs,
        "exact_text_overlap_variants": exact_overlap_vars,
        "nfkc_overlap_problems": nfkc_overlap_probs,
        "nfkc_overlap_variants": nfkc_overlap_vars,
        "jaccard5_overlap_problems": jac5_overlap_probs,
        "jaccard5_overlap_variants": jac5_overlap_vars,
        "any_overlap_problems": any_overlap_probs,
        "any_overlap_variants": any_overlap_vars,
        "overlap_with_paper_transfer_id": overlap_paper_transfer_id,
        "nonoverlap_self_variants_total": nonoverlap_self_vars_total,
        "problems_with_nonoverlap_self_variant": probs_with_nonoverlap_self,
        "by_origin": dict(sorted(by_origin.items())),
        "overlaps": overlaps,
        "has_overlap": bool(overlaps > 0),
    }


def filter_self_built_variants(
    problems: Mapping[str, Mapping[str, Any]],
    author_lookup: Mapping[str, Mapping[str, Any]],
    sids: Sequence[str],
    *,
    origin_map: Optional[Mapping[tuple, str]] = None,
) -> dict:
    """Card v3 pre-run filter: drop self-built variants matching the problem's
    author transfer problem under exact, NFKC, OR 5-gram Jaccard >= 0.8.

    Re-runs all three overlap assertions on the filtered retained set (must be 0).
    Returns counts and origin breakdown only in ``summary`` (zero prose).
    """
    ordered_sids = [str(s) for s in sids]
    before_by_origin: dict = {}
    after_by_origin: dict = {}
    dropped_by_origin: dict = {}
    before_total = 0
    after_total = 0
    dropped_total = 0
    dropped_exact = 0
    dropped_nfkc = 0
    dropped_jac5 = 0
    dropped_jac5_only = 0
    dropped_nfkc_only = 0

    filtered_problems: dict = {}
    kept_variant_ids_per_problem: dict = {}
    retained_sids: list = []
    empty_after_filter_sids: list = []

    for sid in ordered_sids:
        prob = dict(problems[sid])
        auth_raw = (author_lookup.get(sid) or {}).get("transfer_problem")
        kept: list = []
        for idx, v in enumerate(prob.get("variants") or []):
            before_total += 1
            orig = classify_variant_origin(v, sid=str(sid), origin_map=origin_map)
            before_by_origin[orig] = before_by_origin.get(orig, 0) + 1
            is_exact, is_nfkc, is_jac5 = _variant_overlap_flags(v.get("problem"), auth_raw)
            if is_exact or is_nfkc or is_jac5:
                dropped_total += 1
                dropped_by_origin[orig] = dropped_by_origin.get(orig, 0) + 1
                if is_exact:
                    dropped_exact += 1
                if is_nfkc:
                    dropped_nfkc += 1
                if is_jac5:
                    dropped_jac5 += 1
                if is_nfkc and not is_exact:
                    dropped_nfkc_only += 1
                if is_jac5 and not is_exact and not is_nfkc:
                    dropped_jac5_only += 1
            else:
                kept.append(dict(v))
                after_total += 1
                after_by_origin[orig] = after_by_origin.get(orig, 0) + 1
        prob["variants"] = kept
        filtered_problems[sid] = prob
        kept_variant_ids_per_problem[sid] = [
            str(v.get("variant_id") or f"v{i}") for i, v in enumerate(kept)
        ]
        if kept:
            retained_sids.append(sid)
        else:
            empty_after_filter_sids.append(sid)

    post_check = inspect_two_line_variants(filtered_problems, author_lookup, retained_sids, origin_map=origin_map)
    if post_check["has_overlap"]:
        raise VariantOverlapError(
            f"post-filter overlap remained: {post_check['overlaps']}"
        )

    summary = {
        "problems_input": len(ordered_sids),
        "problems_retained": len(retained_sids),
        "problems_empty_after_filter": len(empty_after_filter_sids),
        "empty_after_filter_sids": list(empty_after_filter_sids),
        "variants_before": before_total,
        "variants_dropped": dropped_total,
        "variants_after": after_total,
        "dropped_exact": dropped_exact,
        "dropped_nfkc": dropped_nfkc,
        "dropped_jaccard5": dropped_jac5,
        "dropped_nfkc_not_exact": dropped_nfkc_only,
        "dropped_jaccard5_only": dropped_jac5_only,
        "before_by_origin": dict(sorted(before_by_origin.items())),
        "dropped_by_origin": dict(sorted(dropped_by_origin.items())),
        "after_by_origin": dict(sorted(after_by_origin.items())),
        "post_filter_exact_overlaps": post_check["exact_text_overlap_variants"],
        "post_filter_nfkc_overlaps": post_check["nfkc_overlap_variants"],
        "post_filter_jaccard5_overlaps": post_check["jaccard5_overlap_variants"],
        "post_filter_total_overlaps": post_check["overlaps"],
    }
    assert_no_text_leak(summary)
    return {
        "filtered_problems": filtered_problems,
        "retained_sids": retained_sids,
        "empty_after_filter_sids": empty_after_filter_sids,
        "kept_variant_ids_per_problem": kept_variant_ids_per_problem,
        "summary": summary,
        "post_check": post_check,
    }


def assert_two_line_variants_disjoint(
    problems: Mapping[str, Mapping[str, Any]],
    author_lookup: Mapping[str, Mapping[str, Any]],
    sids: Sequence[str],
) -> dict:
    """Assert self-built variants have 0 exact, NFKC, and 5-gram Jaccard >= 0.8
    overlaps with the author transfer problem, and valid unique variant_ids.
    """
    info = inspect_two_line_variants(problems, author_lookup, sids)
    if info["has_overlap"]:
        raise VariantOverlapError(
            f"variant overlap detected: exact={info['exact_text_overlap_variants']} "
            f"nfkc={info['nfkc_overlap_variants']} jac5={info['jaccard5_overlap_variants']} "
            f"dup_id={info['duplicate_self_variant_id_problems']} "
            f"auth_id={info['author_id_collision_problems']} empty={info['empty_self_variants_problems']}"
        )
    return info


# ── T-053 SFT dialogue loader ────────────────────────────────────────────────


def load_t053_sft_dialogues(
    rows: Sequence[Mapping[str, Any]],
    *,
    arms: Sequence[str] = DIALOGUE_ARMS,
    dialogues_per_problem: int = DIALOGUES_PER_PROBLEM,
) -> dict:
    """Per arm -> problem -> [{dialogue_idx, messages}], validated."""
    want = set(str(a) for a in arms)
    acc: dict = {a: {} for a in want}
    for rec in rows:
        arm = str(rec.get("arm_id"))
        if arm not in want:
            continue
        sid = str(rec.get("source_id"))
        d_idx = int(rec.get("dialogue_idx"))
        messages = rec.get("messages")
        if not isinstance(messages, list) or not messages:
            raise DialogueLayoutError(
                f"{arm} {sid} dialogue {d_idx} has no message list"
            )
        per = acc[arm].setdefault(sid, {})
        if d_idx in per:
            raise DialogueLayoutError(f"{arm} {sid} repeats dialogue {d_idx}")
        per[d_idx] = list(messages)
    out: dict = {}
    for arm, per_sid in acc.items():
        out[arm] = {}
        for sid, by_idx in per_sid.items():
            idxs = sorted(by_idx)
            if len(idxs) != int(dialogues_per_problem):
                raise DialogueLayoutError(
                    f"{arm} {sid} has {len(idxs)} dialogues, "
                    f"expected {int(dialogues_per_problem)}"
                )
            if idxs != list(range(int(dialogues_per_problem))):
                raise DialogueLayoutError(f"{arm} {sid} dialogue indices are {idxs}")
            out[arm][sid] = [
                {"dialogue_idx": i, "messages": by_idx[i]} for i in idxs
            ]
    return out


def dialogue_counts(dialogues: Mapping[str, Mapping[str, Sequence[Any]]]) -> dict:
    out: dict = {}
    for arm, per_sid in dialogues.items():
        sizes = [len(v) for v in per_sid.values()]
        out[arm] = {
            "problems": len(per_sid),
            "dialogues_total": int(sum(sizes)),
            "min_per_problem": (min(sizes) if sizes else 0),
            "max_per_problem": (max(sizes) if sizes else 0),
            "problems_not_4": sum(1 for s in sizes if s != DIALOGUES_PER_PROBLEM),
        }
    return out


# ── author-line p_pre ───────────────────────────────────────────────────────


def assert_shared_author_p_pre(
    records: Sequence[Mapping[str, Any]],
    *,
    tol: float = 1e-9,
) -> int:
    """Every arm on a problem must carry the exact same author-line ``p_pre``."""
    by_sid: dict = {}
    for rec in records:
        auth = rec.get("author")
        if auth is None:
            continue
        pp = auth.get("p_pre")
        if pp is None:
            continue
        by_sid.setdefault(str(rec.get("sid")), []).append(float(pp))
    for sid, vals in by_sid.items():
        lo, hi = min(vals), max(vals)
        if hi - lo > float(tol):
            raise AssertionError(
                f"author p_pre differs across arms on {len(vals)} records"
            )
    return len(by_sid)


# ── input hash pins ────────────────────────────────────────────────────────


def verify_input_hashes(
    paths: Mapping[str, Any],
    *,
    expected: Optional[Mapping[str, Optional[str]]] = None,
) -> dict:
    """sha256 of every input; stop when a pin is missing or does not match."""
    pins = dict(EXPECTED_INPUT_SHA256 if expected is None else expected)
    got: dict = {}
    for key in INPUT_KEYS:
        path = Path(paths[key])
        sha = file_sha256(path)
        want = pins.get(key)
        if want is None:
            raise InputPinMissing(f"input {key} has no pinned sha256 yet")
        if sha != want:
            raise InputHashMismatch(f"input {key} sha256 mismatch")
        got[key] = sha
    return got


# ── reading rules (card v2) ────────────────────────────────────────────────


def read_delta_clean(
    result: Mapping[str, Any],
    *,
    positive_control_passed: bool,
    stop_line_triggered: bool = False,
) -> str:
    """Card v2 main judge reading rule.

    Only Delta_clean decides. On No-Go, it only states clean explanations did
    not win in this batch (never attributes T-064's lead to thinking).
    """
    if stop_line_triggered:
        return "not_read_stop_line"
    if not positive_control_passed:
        return "not_read_positive_control_failed"
    main = result or {}
    if main.get("mean") is None:
        return "not_read_no_valid_problems"
    if main.get("ci_lo") is not None and float(main["ci_lo"]) > 0.0:
        return "go"
    if float(main["mean"]) > 0.0:
        return "conditional"
    return "no_go"


def read_t065_gate(
    selection_gain: Mapping[str, Any],
    *,
    positive_control_passed: bool,
    stop_line_triggered: bool = False,
    min_two_line_mean: float = T065_GATE_MIN_TWO_LINE_MEAN,
) -> dict:
    """Card v2 T-065 gate (read independently of main judge).

    Not read if any stop line triggered or either line PA-3 - PA-0 < +0.20.
    Otherwise passes iff CLEAN (EX-pick - EX-mean) has point estimate > 0 on
    BOTH lines AND two-line average >= +0.02.
    """
    if stop_line_triggered:
        return {
            "verdict": "not_read_stop_line",
            "passed": False,
            "readable": False,
            "min_two_line_mean": float(min_two_line_mean),
        }
    if not positive_control_passed:
        return {
            "verdict": "not_read_positive_control_failed",
            "passed": False,
            "readable": False,
            "min_two_line_mean": float(min_two_line_mean),
        }
    per_line = (selection_gain or {}).get("per_line") or {}
    self_mean = (per_line.get("self_built") or {}).get("mean")
    auth_mean = (per_line.get("author") or {}).get("mean")
    two_line_mean = ((selection_gain or {}).get("two_line_mean") or {}).get("mean")
    if self_mean is None or auth_mean is None or two_line_mean is None:
        return {
            "verdict": "not_read_no_valid_problems",
            "passed": False,
            "readable": False,
            "min_two_line_mean": float(min_two_line_mean),
        }
    both_pos = (float(self_mean) > 0.0) and (float(auth_mean) > 0.0)
    above_thresh = float(two_line_mean) >= float(min_two_line_mean)
    passed = bool(both_pos and above_thresh)
    return {
        "verdict": ("pass_queue_t065" if passed else "fail_stop_for_user"),
        "passed": passed,
        "readable": True,
        "self_built_mean": float(self_mean),
        "author_mean": float(auth_mean),
        "two_line_mean": float(two_line_mean),
        "both_lines_positive": both_pos,
        "above_threshold": above_thresh,
        "min_two_line_mean": float(min_two_line_mean),
    }


# ── guards ─────────────────────────────────────────────────────────────────


def assert_not_test_set_path(path: Any) -> None:
    s = str(path).lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in s:
            raise RuntimeError(f"forbidden test-set path token {tok!r} in {path}")


def assert_paths_safe(paths: Iterable[Any]) -> None:
    for p in paths:
        assert_not_test_set_path(p)


def assert_no_text_leak(obj: Any) -> None:
    """Reuse T-063's sentinel so receipts and summaries never carry prose."""
    from training.t063_example_homework.t063_core import assert_no_text_leak as _guard

    _guard(obj)
