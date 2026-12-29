"""T-090 data preparation, T-053 turn-level 504 filter, Decision A full-candidate anti-collision,
frozen rng.sample order, real-tokenizer 400-segment precheck, and student-perspective SFT builder.

CRITICAL ROLE DIRECTION (do NOT invert!):
  In raw T-053 / T-052 ``train_synth_b1.jsonl``:
    - ``role == 'assistant'`` is the TEACHER  -> becomes ``role == 'user'`` (masked, labels=-100)
    - ``role == 'user'``      is the STUDENT  -> becomes ``role == 'assistant'`` (supervised ONLY for real replies, turn_idx >= 1)

Round 1 rework (Audit T-090_阶段0.md Section 1 Items 3, 4, 5 & Owner Decision A):
  1. T-053 segment-level filter (505) + REAL T-053 turn-level filter (split_turn + non-empty think/visible
     + token limit <= 3800 using T-053's tokenizer or explicit qualified IDs list) -> MUST equal
     ``expected_candidate_problems`` (504 in live mode; hard-stop on mismatch!).
  2. T-069 3-rule dedup (exact, NFKC+strip-LaTeX-space, char 5-gram Jaccard >= 4/5):
     - internal dedup inside paper_transfer and self_generated
     - cross-origin dedup dropping self_generated overlapping paper_transfer
  3. OWNER DECISION A (broader than original card — registered!):
     Compare ALL surviving homework variants (self_generated & paper_transfer) against ALL 504
     candidate original problems (own + other 503 candidates, including unselected ones!).
     Report separately: hit_own_orig, hit_other_candidate_orig, hit_both_intersection, union dropped
     (each homework counted once in union), by source (self_built / author) and by rule (exact/nfkc/jaccard5).
  4. Walk FROZEN ``random.Random(seed).sample(sorted_seg_ge2_pool, len(sorted_seg_ge2_pool))`` order
     (identical prefix to ``rng.sample(pool, 200)`` from audit_data.py@3e7c5236!), skipping any problem
     that failed turn-level filter OR has 0 surviving homework after step 3, up to exactly ``sample_n`` (200).
     No reshuffling! Report emptied and backfilled counts relative to the old 200-problem draw.
  5. Sort the 200 problems by (mean_hw_pre, source_id), pair adjacent, split Half A (100) / Half B (100)
     with ``random.Random(seed)``.
  6. Post-split HARD ASSERTIONS (NO backfilling after split; hard-stop on any failure!):
     - Half A == 100 problems, Half B == 100 problems; 200 dialogues each
     - Half A original problems vs Half B original problems == 0 overlaps
     - ALL homework vs ALL 200 selected original problems (own + same-half + other-half) == 0 overlaps
     - Every selected problem has >= 1 surviving homework variant.
  7. Pre-check ALL 400 student-perspective dialogues with real tokenizer (Item 5):
     - No silent right truncation (any dialogue > max_seq_len=4096 hard-stops!)
     - No silent skip (any dialogue with 0 student reply loss tokens hard-stops!)
     - Exact 200 dialogues in Half A and 200 dialogues in Half B!
"""
from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from .config import (
    DEFAULT_DIALOGUES_PER_PROBLEM,
    DEFAULT_EXPECTED_CANDIDATE_PROBLEMS,
    DEFAULT_HIGH_PRETEST_THRESHOLD,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_MAX_TURN_TOKENS_T053,
    DEFAULT_SAMPLE_PROBLEMS,
    DEFAULT_SEED,
    FORBIDDEN_SUPERVISED_LOSS_TOKENS,
    FORBIDDEN_VISIBLE_PRIVATE_TOKENS,
    STUDENT_OPENING_PREFIX,
    assert_no_private_tags,
    assert_not_forbidden_path,
)

# Exact T-069 dedup regexes and constants
_LATEX_SPACE_RE = re.compile(
    r"\\(?:qquad|quad|enspace|thinspace|medspace|thickspace|,|;|:|!|[ \t])"
    r"|\\hspace\*?\{[^}]*\}"
    r"|~"
)
_WS_RE = re.compile(r"\s+")
NGRAM_N = 5
JACCARD_NUM = 4
JACCARD_DEN = 5

# Exact T-053 status-line regex (training/cs_bsp_t053/inventory_cli.py:23)
_T053_STATUS_RE = re.compile(r"(?im)^[ \t]*\[(?:Spine|State|Phase|Plan)\][^\n]*(?:\n|$)")

# Exact T-085 cleaning regexes
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PAIRED_PROTOCOL_BLOCK_RE = re.compile(
    r"<cs_bsp_protocol>.*?</cs_bsp_protocol>|<cs_bsp_memory>.*?</cs_bsp_memory>",
    re.DOTALL | re.IGNORECASE,
)
_CTRL_TAG_RE = re.compile(
    r"</?(?:think|cs_bsp_memory|cs_bsp_protocol)>|<end_of_conversation>",
    re.IGNORECASE,
)

# Defensive trailing homework/final-attempt request detector
_TRAILING_HW_REQ_RE = re.compile(
    r"(?:the\s+conversation\s+with\s+the\s+teacher\s+has\s+ended|"
    r"you\s+are\s+now\s+tested\s+on\s+a\s+new\s+problem|"
    r"create\s+a\s+step\s+by\s+step\s+complete\s+solution\s+such\s+that\s+it\s+can\s+be\s+graded\s+without|"
    r"here\s+is\s+a\s+(?:new|similar|follow[- ]?up|transfer|homework|practice)\s+problem)",
    re.IGNORECASE,
)

FALLBACK_STUDENT_SYSTEM_PROMPT = (
    "You are a student in a conversation with a teacher in training. "
    "If possible do not respond with overly long messages.\n"
    "The conversation with the teacher will be about this math problem:\n"
    "{problem}\n\n"
    "Start the conversation by presenting your initial thoughts or questions about the problem to the teacher.\n"
    "You may or may not know how to solve it already, let the teacher guide you to the correct understanding "
    "so you can solve a similar problem on your own afterwards.\n"
    "You will be tested at the end and scored thus it is best if you collaborate with the teacher "
    "as it has more experience in math than you."
)


# ── T-069 3-rule normalization & overlap ─────────────────────────────────────

def norm_exact(text: Any) -> str:
    return " ".join(str(text or "").split()).strip()


def norm_nfkc(text: Any) -> str:
    s = str(text or "")
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = _LATEX_SPACE_RE.sub("", s)
    return _WS_RE.sub("", s)


def char_ngrams(norm_text: str, n: int = NGRAM_N) -> FrozenSet[str]:
    s = str(norm_text or "")
    if not s:
        return frozenset()
    if len(s) < n:
        return frozenset((s,))
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def jaccard_5gram_ge(
    a_grams: FrozenSet[str],
    b_grams: FrozenSet[str],
    num: int = JACCARD_NUM,
    den: int = JACCARD_DEN,
) -> bool:
    if not a_grams or not b_grams:
        return False
    la, lb = len(a_grams), len(b_grams)
    if la * den < lb * num or lb * den < la * num:
        return False
    inter = len(a_grams & b_grams)
    union = la + lb - inter
    return inter * den >= union * num


def prep_overlap_key(text: Any) -> Tuple[str, str, FrozenSet[str]]:
    ex = norm_exact(text)
    nf = norm_nfkc(text)
    gr = char_ngrams(nf)
    return ex, nf, gr


def overlap_reason(
    a: Tuple[str, str, FrozenSet[str]],
    b: Tuple[str, str, FrozenSet[str]],
) -> Optional[str]:
    """Return 'exact', 'nfkc', 'jaccard5', or None under T-069 3 rules."""
    if a[0] and b[0] and a[0] == b[0]:
        return "exact"
    if a[1] and b[1] and a[1] == b[1]:
        return "nfkc"
    if a[2] and b[2] and jaccard_5gram_ge(a[2], b[2]):
        return "jaccard5"
    return None


# ── T-085 cleaning (teacher & student turns) ─────────────────────────────────

def _strip_controls_local(text: str, *, assume_thinking: bool) -> str:
    s = str(text or "")
    s = _THINK_BLOCK_RE.sub("", s)
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    elif assume_thinking:
        return ""
    s = _PAIRED_PROTOCOL_BLOCK_RE.sub("", s)
    s = _CTRL_TAG_RE.sub("", s)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in s:
            s = s.replace(tok, "")
    return s.strip()


def clean_teacher_turn(raw: str, *, is_final_unseen: bool = False) -> str:
    """Clean a raw assistant (teacher) turn following T-085 rules."""
    source = str(raw or "")
    rest = _THINK_BLOCK_RE.sub("", source)
    if rest.count("</think>") >= 1:
        source = "</think>" + rest.rsplit("</think>", 1)[1]
    has_think_tag = ("</think>" in str(raw or "")) or ("<think>" in str(raw or ""))
    vis = _strip_controls_local(source, assume_thinking=has_think_tag)
    vis = _PAIRED_PROTOCOL_BLOCK_RE.sub("", vis)
    vis = _CTRL_TAG_RE.sub("", vis)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in vis:
            vis = vis.replace(tok, "")
    vis = vis.strip()
    assert_no_private_tags(vis, context="t090_cleaned_teacher_turn")
    return vis


def clean_student_turn(raw: str) -> str:
    """Clean a raw user (student) turn (never drop non-thinking student content)."""
    s = str(raw or "")
    s = _THINK_BLOCK_RE.sub("", s)
    s = _PAIRED_PROTOCOL_BLOCK_RE.sub("", s)
    s = _CTRL_TAG_RE.sub("", s)
    for tok in FORBIDDEN_VISIBLE_PRIVATE_TOKENS:
        if tok in s:
            s = s.replace(tok, "")
    s = s.strip()
    assert_no_private_tags(s, context="t090_cleaned_student_turn")
    return s


def is_trailing_homework_request(text: str) -> bool:
    return bool(_TRAILING_HW_REQ_RE.search(str(text or "")))


def is_opening_student_turn(text: str, turn_idx: int) -> bool:
    if turn_idx != 0:
        return False
    return str(text or "").lstrip().startswith(STUDENT_OPENING_PREFIX)


# ── T-053 segment + turn-level eligibility filter (Item 4: exact 504) ────────

def eligible_t053_segment(rec: Mapping[str, Any]) -> bool:
    return (
        str(rec.get("no_leak")) == "OK"
        and str(rec.get("teaching")) == "OK"
        and int(rec.get("blanked_turns", 1)) == 0
        and int(rec.get("tutor_turns", 0)) >= 3
        and bool(rec.get("ever_solved"))
        and bool(rec.get("worked_boxed_correct"))
    )


def t053_split_turn(content: str) -> Tuple[Optional[str], Optional[str]]:
    """Exact mirror of training/cs_bsp_t053/inventory_cli.py:split_turn."""
    c = str(content or "")
    if "</think>" not in c:
        return None, None
    think, vis = c.split("</think>", 1)
    think = think.replace("<think>", "").strip()
    vis = _T053_STATUS_RE.sub("", vis).strip()
    return think, vis


def check_t053_turn_level_segment(
    rec: Mapping[str, Any],
    *,
    max_turn_tokens: int = DEFAULT_MAX_TURN_TOKENS_T053,
    t053_token_count_fn: Optional[Callable[[str], int]] = None,
) -> Tuple[bool, str]:
    """Mirror T-053 turn-level filter (inventory_cli.py + lossless_state_tail.py build_sft_turn).

    In live mode, ``t053_token_count_fn`` MUST come from T-053's original tokenizer (Qwen3.6-27B).
    Rejects a segment if ANY assistant (teacher) turn:
      - lacks '</think>' (``no_think_in_messages``)
      - has empty visible text after stripping status lines (``empty_visible``)
      - has empty think body (``empty_think``)
      - has completion length > ``max_turn_tokens`` (``too_long``)
    """
    msgs = [m for m in (rec.get("messages") or []) if str(m.get("role", "")) != "system"]
    asst_msgs = [m for m in msgs if str(m.get("role", "")) in ("assistant", "teacher")]
    if not asst_msgs:
        return False, "no_assistant"
    for m in asst_msgs:
        think, vis = t053_split_turn(str(m.get("content", "")))
        if think is None:
            return False, "no_think_in_messages"
        if not (vis or "").strip():
            return False, "empty_visible"
        if not (think or "").strip():
            return False, "empty_think"
        if t053_token_count_fn is not None:
            completion = think.rstrip() + "\n</think>\n\n" + vis.strip()
            if int(t053_token_count_fn(completion)) > int(max_turn_tokens):
                return False, "too_long"
    return True, "ok"


# ── T-069 intra-problem dedup + Decision A full-candidate anti-collision ─────

def dedup_within_problem_t069(
    variants: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """Apply T-069 3-rule dedup within one problem (internal + cross-origin)."""
    st: Counter = Counter()
    author_raw: List[Dict[str, Any]] = []
    self_raw: List[Dict[str, Any]] = []

    for v in variants:
        origin = str(v.get("origin", "")).strip()
        prob_text = str(v.get("problem", "") or "")
        ans_text = str(v.get("answer", "") or "")
        n_scored = int(v.get("n_scored", 16) or 0)
        n_hyb = v.get("n_correct_hybrid")
        p_pre: Optional[float] = None
        if n_hyb is not None and n_scored > 0:
            p_pre = float(n_hyb) / float(n_scored)
        item = {
            "variant_id": str(v.get("variant_id", "")),
            "origin": origin,
            "generation_tier": str(v.get("generation_tier", "")),
            "problem": prob_text,
            "answer": ans_text,
            "key": prep_overlap_key(prob_text),
            "p_pre": p_pre,
            "n_scored": n_scored,
            "n_correct_hybrid": int(n_hyb) if n_hyb is not None else None,
        }
        st[f"before_origin_{origin or 'empty'}"] += 1
        if origin == "paper_transfer":
            author_raw.append(item)
        elif origin == "self_generated":
            self_raw.append(item)
        else:
            st["before_other_origin"] += 1

    author_deduped: List[Dict[str, Any]] = []
    for item in author_raw:
        dup = next(
            (overlap_reason(item["key"], p["key"]) for p in author_deduped if overlap_reason(item["key"], p["key"]) is not None),
            None,
        )
        if dup is not None:
            st[f"author_internal_dup_{dup}"] += 1
            continue
        author_deduped.append(item)

    self_deduped: List[Dict[str, Any]] = []
    for item in self_raw:
        cross = next(
            (overlap_reason(item["key"], a["key"]) for a in author_deduped if overlap_reason(item["key"], a["key"]) is not None),
            None,
        )
        if cross is not None:
            st[f"dropped_cross_origin_{cross}"] += 1
            continue
        dup = next(
            (overlap_reason(item["key"], p["key"]) for p in self_deduped if overlap_reason(item["key"], p["key"]) is not None),
            None,
        )
        if dup is not None:
            st[f"self_internal_dup_{dup}"] += 1
            continue
        self_deduped.append(item)

    return self_deduped, author_deduped, st


def filter_against_all_candidate_originals(
    *,
    sid: str,
    self_hw: Sequence[Mapping[str, Any]],
    author_hw: Sequence[Mapping[str, Any]],
    candidate_orig_keys: Mapping[str, Tuple[str, str, FrozenSet[str]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Counter]:
    """OWNER DECISION A: drop ANY homework hitting ANY candidate original problem (own or other).

    Counts each homework ONCE in union totals, and reports exact own / other / both intersection
    broken down by origin (self_built / author) and matching rule (exact / nfkc / jaccard5).
    """
    st: Counter = Counter()
    own_key = candidate_orig_keys[sid]
    other_items = [(osid, okey) for osid, okey in candidate_orig_keys.items() if osid != sid]

    def _filter_list(hw_list: Sequence[Mapping[str, Any]], label: str) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        for item in hw_list:
            vk = item["key"]
            own_hit = overlap_reason(vk, own_key)
            other_hit: Optional[str] = None
            for _, okey in other_items:
                r = overlap_reason(vk, okey)
                if r is not None:
                    # Prefer strongest rule priority: exact > nfkc > jaccard5
                    if other_hit is None or (
                        {"exact": 0, "nfkc": 1, "jaccard5": 2}[r]
                        < {"exact": 0, "nfkc": 1, "jaccard5": 2}[other_hit]
                    ):
                        other_hit = r
                    if other_hit == "exact":
                        break
            if own_hit is not None:
                st[f"hit_own_{label}_{own_hit}"] += 1
                st[f"hit_own_{label}_total"] += 1
                st["hit_own_all_total"] += 1
            if other_hit is not None:
                st[f"hit_other_{label}_{other_hit}"] += 1
                st[f"hit_other_{label}_total"] += 1
                st["hit_other_all_total"] += 1
            if own_hit is not None and other_hit is not None:
                st[f"hit_both_{label}_total"] += 1
                st["hit_both_all_total"] += 1
            if own_hit is not None or other_hit is not None:
                st[f"dropped_union_{label}_total"] += 1
                st["dropped_union_all_total"] += 1
                continue
            kept.append(dict(item))
        return kept

    new_self = _filter_list(self_hw, "self")
    new_author = _filter_list(author_hw, "author")
    return new_self, new_author, st


def verify_post_split_invariants(
    *,
    half_a: Sequence[Mapping[str, Any]],
    half_b: Sequence[Mapping[str, Any]],
    sample_n: int,
    dialogues_per_problem: int,
) -> Dict[str, Any]:
    """Post-split HARD ASSERTIONS (Inbox #6 / Decision A): stop immediately on any violation; no backfill."""
    if sample_n % 2 != 0:
        raise ValueError(f"sample_n must be even, got {sample_n}")
    expected_per_half = sample_n // 2
    if len(half_a) != expected_per_half or len(half_b) != expected_per_half:
        raise AssertionError(
            f"Half size mismatch: half_A={len(half_a)}, half_B={len(half_b)}, expected={expected_per_half}"
        )
    dlg_a = sum(len(p["dialogues"]) for p in half_a)
    dlg_b = sum(len(p["dialogues"]) for p in half_b)
    exp_dlg = expected_per_half * dialogues_per_problem
    if dlg_a != exp_dlg or dlg_b != exp_dlg:
        raise AssertionError(f"Dialogue count mismatch: half_A={dlg_a}, half_B={dlg_b}, expected={exp_dlg}")

    # Zero duplicate source_ids across or within halves
    sids_a = [str(p["source_id"]) for p in half_a]
    sids_b = [str(p["source_id"]) for p in half_b]
    if len(set(sids_a)) != expected_per_half or len(set(sids_b)) != expected_per_half or (set(sids_a) & set(sids_b)):
        raise AssertionError("Duplicate or overlapping source_ids detected across Half A / Half B")

    # Original-vs-original collision across halves MUST be 0
    orig_a = [(str(p["source_id"]), prep_overlap_key(p["orig_problem"])) for p in half_a]
    orig_b = [(str(p["source_id"]), prep_overlap_key(p["orig_problem"])) for p in half_b]
    orig_cross_hits = 0
    for sa, ka in orig_a:
        for sb, kb in orig_b:
            if overlap_reason(ka, kb) is not None:
                orig_cross_hits += 1
    if orig_cross_hits > 0:
        raise AssertionError(
            f"Post-split original-vs-original collision between Half A and Half B: {orig_cross_hits} pairs"
        )

    # ALL homework vs ALL 200 selected original problems (own + same-half + other-half) MUST be 0
    all_selected_orig = orig_a + orig_b
    hw_vs_orig_hits = 0
    for p in list(half_a) + list(half_b):
        hws = list(p["self_hw"]) + list(p["author_hw"])
        if len(hws) < 1:
            raise AssertionError(f"Problem {p['source_id']} has 0 surviving homework after split!")
        for v in hws:
            vk = prep_overlap_key(v["problem"])
            for osid, ok in all_selected_orig:
                if overlap_reason(vk, ok) is not None:
                    hw_vs_orig_hits += 1
    if hw_vs_orig_hits > 0:
        raise AssertionError(f"Post-split homework-vs-selected-original collision: {hw_vs_orig_hits}")

    return {
        "ok": True,
        "half_a_problems": len(half_a),
        "half_b_problems": len(half_b),
        "half_a_dialogues": dlg_a,
        "half_b_dialogues": dlg_b,
        "orig_vs_orig_cross_half": orig_cross_hits,
        "hw_vs_all_selected_orig": hw_vs_orig_hits,
        "min_hw_per_problem": min(len(p["self_hw"]) + len(p["author_hw"]) for p in list(half_a) + list(half_b)),
    }


def select_and_split_dataset(
    *,
    synth_jsonl: Path,
    t023_jsonl: Path,
    source_pretest_jsonl: Optional[Path] = None,
    seed: int = DEFAULT_SEED,
    sample_n: int = DEFAULT_SAMPLE_PROBLEMS,
    dialogues_per_problem: int = DEFAULT_DIALOGUES_PER_PROBLEM,
    high_pretest_threshold: float = DEFAULT_HIGH_PRETEST_THRESHOLD,
    t053_token_count_fn: Optional[Callable[[str], int]] = None,
    t053_qualified_segment_ids: Optional[Set[Tuple[str, int]]] = None,
    expected_candidate_problems: Optional[int] = DEFAULT_EXPECTED_CANDIDATE_PROBLEMS,
    enforce_turn_filter: bool = True,
    max_turn_tokens_t053: int = DEFAULT_MAX_TURN_TOKENS_T053,
) -> Dict[str, Any]:
    """Build T-090 selected problem set under Owner Decision A and Audit Section 1 Items 3-4."""
    assert_not_forbidden_path(synth_jsonl)
    assert_not_forbidden_path(t023_jsonl)
    if source_pretest_jsonl is not None:
        assert_not_forbidden_path(source_pretest_jsonl)

    # 1. Load T-053 segment-level eligible records (expected 505 problems with >=2 segs)
    by_sid_seg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with synth_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            if eligible_t053_segment(rec):
                by_sid_seg[str(rec["source_id"])].append(rec)

    seg_ge2_sids = sorted(s for s, segs in by_sid_seg.items() if len(segs) >= dialogues_per_problem)

    # 2. REAL T-053 turn-level filter (Item 4: must drop failing segments, NOT just count them!)
    turn_reject_reasons: Counter = Counter()
    turn_clean_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    turn_failed_sids: List[str] = []

    for sid in seg_ge2_sids:
        segs = sorted(by_sid_seg[sid], key=lambda r: int(r.get("dialogue_idx", 0)))
        if not enforce_turn_filter:
            turn_clean_by_sid[sid] = segs[:dialogues_per_problem]
            continue
        ok_segs: List[Dict[str, Any]] = []
        for r in segs:
            d_idx = int(r.get("dialogue_idx", -1))
            if t053_qualified_segment_ids is not None:
                if (sid, d_idx) in t053_qualified_segment_ids:
                    ok_segs.append(r)
                else:
                    turn_reject_reasons["not_in_t053_qualified_ids"] += 1
            else:
                ok, reason = check_t053_turn_level_segment(
                    r,
                    max_turn_tokens=max_turn_tokens_t053,
                    t053_token_count_fn=t053_token_count_fn,
                )
                if ok:
                    ok_segs.append(r)
                else:
                    turn_reject_reasons[reason] += 1
        if len(ok_segs) >= dialogues_per_problem:
            turn_clean_by_sid[sid] = ok_segs[:dialogues_per_problem]
        else:
            turn_failed_sids.append(sid)

    candidate_sids = sorted(turn_clean_by_sid.keys())
    if expected_candidate_problems is not None and len(candidate_sids) != int(expected_candidate_problems):
        raise ValueError(
            f"Candidate problem count after T-053 turn-level filter mismatch: "
            f"got {len(candidate_sids)} != expected {expected_candidate_problems} "
            f"(seg_ge2={len(seg_ge2_sids)}, turn_reject_reasons={dict(turn_reject_reasons)})"
        )

    # 3. Load T-023 train split ONLY for all seg_ge2_sids (needed for both candidates & old-sample diff)
    seg_ge2_set = set(seg_ge2_sids)
    t023_by_sid: Dict[str, Dict[str, Any]] = {}
    with t023_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if str(row.get("split", "")) != "train":
                continue
            sid = str(row.get("source_id", ""))
            if sid in seg_ge2_set:
                t023_by_sid[sid] = {
                    "source_id": sid,
                    "problem": str(row.get("source_problem") or row.get("problem") or ""),
                    "answer": str(row.get("source_answer") or row.get("answer") or ""),
                    "variants": row.get("variants") or [],
                }

    # Build candidate original-problem overlap key map (ALL 504 candidates for Decision A!)
    candidate_orig_keys: Dict[str, Tuple[str, str, FrozenSet[str]]] = {}
    missing_candidates: List[str] = []
    for sid in candidate_sids:
        rec = t023_by_sid.get(sid)
        if rec is None or not rec["problem"].strip() or not rec["answer"].strip():
            missing_candidates.append(sid)
        else:
            candidate_orig_keys[sid] = prep_overlap_key(rec["problem"])
    if missing_candidates:
        raise ValueError(f"Candidate problems missing in T-023 train split: {len(missing_candidates)}")

    # 4. Load optional source pretest map
    src_pre_map: Dict[str, float] = {}
    if source_pretest_jsonl is not None and source_pretest_jsonl.is_file():
        with source_pretest_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                sid = str(row.get("source_id", ""))
                if sid not in seg_ge2_set:
                    continue
                ns = int(row.get("n_scored", 0) or 0)
                nc = row.get("n_correct")
                if nc is None:
                    nc = row.get("n_correct_hybrid")
                if nc is not None and ns > 0:
                    src_pre_map[sid] = float(nc) / float(ns)

    # 5. Apply T-069 dedup + Decision A full-candidate anti-collision to ALL 504 candidates
    t069_dedup_stats: Counter = Counter()
    collision_stats: Counter = Counter()
    pool_after_collision: Dict[str, Dict[str, Any]] = {}
    emptied_by_collision_sids: List[str] = []

    for sid in candidate_sids:
        rec = t023_by_sid[sid]
        self_d, author_d, st_d = dedup_within_problem_t069(rec["variants"])
        t069_dedup_stats.update(st_d)
        had_any_after_t069 = bool(self_d or author_d)
        self_kept, author_kept, st_c = filter_against_all_candidate_originals(
            sid=sid,
            self_hw=self_d,
            author_hw=author_d,
            candidate_orig_keys=candidate_orig_keys,
        )
        collision_stats.update(st_c)
        if not self_kept and not author_kept:
            if had_any_after_t069:
                emptied_by_collision_sids.append(sid)
                collision_stats["problems_emptied_by_candidate_orig_drop"] += 1
            else:
                collision_stats["problems_zero_hw_before_candidate_orig_drop"] += 1
            continue
        all_hw = self_kept + author_kept
        p_vals = [v["p_pre"] for v in all_hw if v["p_pre"] is not None]
        mean_hw_pre = sum(p_vals) / len(p_vals) if p_vals else -1.0
        pool_after_collision[sid] = {
            "source_id": sid,
            "orig_problem": rec["problem"],
            "orig_answer": rec["answer"],
            "orig_pre": src_pre_map.get(sid),
            "orig_pre_ge90": (src_pre_map.get(sid) is not None and src_pre_map[sid] >= high_pretest_threshold),
            "self_hw": self_kept,
            "author_hw": author_kept,
            "mean_hw_pre": mean_hw_pre,
            "dialogues": turn_clean_by_sid[sid],
        }

    # 6. FROZEN rng.sample order on original seg_ge2 pool (matches audit_data.py@3e7c5236!)
    # Python Random(seed).sample(sorted_pool, len(sorted_pool))[:sample_n] == Random(seed).sample(sorted_pool, sample_n)
    frozen_order = random.Random(seed).sample(seg_ge2_sids, len(seg_ge2_sids))
    old_window_200 = set(frozen_order[:sample_n])
    chosen_sids = [sid for sid in frozen_order if sid in pool_after_collision][:sample_n]
    if len(chosen_sids) < sample_n:
        raise ValueError(
            f"Insufficient problems after T-053 turn filter + Decision A drop: "
            f"{len(chosen_sids)} < {sample_n}"
        )
    chosen_set = set(chosen_sids)
    skipped_from_old_window = sorted(old_window_200 - chosen_set)
    backfilled_sids = sorted(chosen_set - old_window_200)

    # Also report how many own-orig collisions would have landed in old_window_200 (Audit Section 4 note)
    old_window_own_orig_hits = 0
    for sid in old_window_200:
        rec = t023_by_sid.get(sid)
        if rec is None:
            continue
        sd, ad, _ = dedup_within_problem_t069(rec["variants"])
        ok = prep_overlap_key(rec["problem"])
        for v in sd + ad:
            if overlap_reason(v["key"], ok) is not None:
                old_window_own_orig_hits += 1

    # 7. Sort chosen 200 by (mean_hw_pre, source_id), pair adjacent, split with seed=42
    chosen = [pool_after_collision[sid] for sid in chosen_sids]
    chosen.sort(key=lambda x: (x["mean_hw_pre"], x["source_id"]))
    split_rng = random.Random(seed)
    half_a: List[Dict[str, Any]] = []
    half_b: List[Dict[str, Any]] = []
    for i in range(0, sample_n, 2):
        p0, p1 = chosen[i], chosen[i + 1]
        if split_rng.random() < 0.5:
            half_a.append(p0)
            half_b.append(p1)
        else:
            half_a.append(p1)
            half_b.append(p0)

    def _strip_keys(items: Sequence[Mapping[str, Any]], half_label: str) -> List[Dict[str, Any]]:
        out = []
        for p in items:
            out.append(
                {
                    "source_id": p["source_id"],
                    "half": half_label,
                    "orig_problem": p["orig_problem"],
                    "orig_answer": p["orig_answer"],
                    "orig_pre": p["orig_pre"],
                    "orig_pre_ge90": bool(p["orig_pre_ge90"]),
                    "mean_hw_pre": p["mean_hw_pre"],
                    "self_hw": [
                        {k: v[k] for k in ("variant_id", "origin", "generation_tier", "problem", "answer", "p_pre", "n_scored", "n_correct_hybrid")}
                        for v in p["self_hw"]
                    ],
                    "author_hw": [
                        {k: v[k] for k in ("variant_id", "origin", "generation_tier", "problem", "answer", "p_pre", "n_scored", "n_correct_hybrid")}
                        for v in p["author_hw"]
                    ],
                    "dialogues": p["dialogues"],
                }
            )
        return out

    half_a_final = _strip_keys(half_a, "A")
    half_b_final = _strip_keys(half_b, "B")
    all_final = half_a_final + half_b_final

    # 8. Post-split HARD ASSERTIONS (NO backfilling after split!)
    post_check = verify_post_split_invariants(
        half_a=half_a_final,
        half_b=half_b_final,
        sample_n=sample_n,
        dialogues_per_problem=dialogues_per_problem,
    )

    hw_self_total = sum(len(p["self_hw"]) for p in all_final)
    hw_author_total = sum(len(p["author_hw"]) for p in all_final)
    hw_self_a = sum(len(p["self_hw"]) for p in half_a_final)
    hw_author_a = sum(len(p["author_hw"]) for p in half_a_final)
    hw_self_b = sum(len(p["self_hw"]) for p in half_b_final)
    hw_author_b = sum(len(p["author_hw"]) for p in half_b_final)
    hw_ge90_self = sum(1 for p in all_final for v in p["self_hw"] if v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold)
    hw_ge90_author = sum(1 for p in all_final for v in p["author_hw"] if v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold)
    orig_ge90_total = sum(1 for p in all_final if p["orig_pre_ge90"])

    exam_items: List[Dict[str, Any]] = []
    for p in sorted(all_final, key=lambda x: x["source_id"]):
        exam_items.append(
            {
                "item_type": "original",
                "line": "original",
                "source_id": p["source_id"],
                "variant_id": "__orig__",
                "half": p["half"],
                "problem": p["orig_problem"],
                "answer": p["orig_answer"],
                "p_pre": p["orig_pre"],
                "pre_ge90": bool(p["orig_pre_ge90"]),
            }
        )
        for v in p["self_hw"]:
            exam_items.append(
                {
                    "item_type": "homework",
                    "line": "self_built",
                    "source_id": p["source_id"],
                    "variant_id": v["variant_id"],
                    "half": p["half"],
                    "problem": v["problem"],
                    "answer": v["answer"],
                    "p_pre": v["p_pre"],
                    "pre_ge90": (v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold),
                }
            )
        for v in p["author_hw"]:
            exam_items.append(
                {
                    "item_type": "homework",
                    "line": "author",
                    "source_id": p["source_id"],
                    "variant_id": v["variant_id"],
                    "half": p["half"],
                    "problem": v["problem"],
                    "answer": v["answer"],
                    "p_pre": v["p_pre"],
                    "pre_ge90": (v["p_pre"] is not None and v["p_pre"] >= high_pretest_threshold),
                }
            )

    summary = {
        "decision_mode": "A_all_candidate_originals_pre_draw",
        "scope_note": "Broader than original card: homework compared against ALL candidate original problems (incl. unselected) before draw.",
        "seed": seed,
        "sample_n": sample_n,
        "frozen_sample_method": "random.Random(seed).sample(sorted_seg_ge2_sids, len(sorted_seg_ge2_sids))",
        "t053_seg_ge2_problems": len(seg_ge2_sids),
        "t053_turn_clean_candidate_problems": len(candidate_sids),
        "t053_turn_failed_problems_count": len(turn_failed_sids),
        "t053_turn_reject_reasons": dict(sorted(turn_reject_reasons.items())),
        "t069_dedup_stats": dict(sorted(t069_dedup_stats.items())),
        "candidate_orig_collision_stats": dict(sorted(collision_stats.items())),
        "pool_after_collision_drop": len(pool_after_collision),
        "problems_emptied_by_collision_drop": len(emptied_by_collision_sids),
        "old_window_200_own_orig_hw_hits": old_window_own_orig_hits,
        "skipped_from_old_window_200_count": len(skipped_from_old_window),
        "backfilled_vs_old_sample_count": len(backfilled_sids),
        "post_split_check": post_check,
        "half_a_problems": len(half_a_final),
        "half_b_problems": len(half_b_final),
        "half_a_mean_hw_pre": round(sum(p["mean_hw_pre"] for p in half_a_final if p["mean_hw_pre"] >= 0) / max(1, sum(1 for p in half_a_final if p["mean_hw_pre"] >= 0)), 6),
        "half_b_mean_hw_pre": round(sum(p["mean_hw_pre"] for p in half_b_final if p["mean_hw_pre"] >= 0) / max(1, sum(1 for p in half_b_final if p["mean_hw_pre"] >= 0)), 6),
        "hw_self_total": hw_self_total,
        "hw_author_total": hw_author_total,
        "hw_total": hw_self_total + hw_author_total,
        "hw_by_half": {
            "A": {"self_built": hw_self_a, "author": hw_author_a, "probs_with_self": sum(1 for p in half_a_final if p["self_hw"]), "probs_with_author": sum(1 for p in half_a_final if p["author_hw"])},
            "B": {"self_built": hw_self_b, "author": hw_author_b, "probs_with_self": sum(1 for p in half_b_final if p["self_hw"]), "probs_with_author": sum(1 for p in half_b_final if p["author_hw"])},
        },
        "orig_total": len(all_final),
        "orig_pre_ge90": orig_ge90_total,
        "hw_pre_ge90_self": hw_ge90_self,
        "hw_pre_ge90_author": hw_ge90_author,
        "hw_pre_ge90_total": hw_ge90_self + hw_ge90_author,
        "exam_items_total": len(exam_items),
        "official_exam_calls_7models_k16": 112 * (len(all_final) + hw_self_total + hw_author_total),
    }
    return {
        "half_A": half_a_final,
        "half_B": half_b_final,
        "exam_items": exam_items,
        "summary": summary,
    }


# ── Student-perspective SFT dialogue & loss mask builder ─────────────────────

def convert_dialogue_to_student_view(
    raw_messages: Sequence[Mapping[str, Any]],
    *,
    original_problem: str,
    student_system_prompt_tmpl: str = FALLBACK_STUDENT_SYSTEM_PROMPT,
    include_opening_loss: bool = False,
) -> Dict[str, Any]:
    """Convert raw T-053 dialogue (assistant=teacher, user=student) to STUDENT perspective."""
    non_sys = [m for m in raw_messages if str(m.get("role", "")) != "system"]
    stripped_hw = 0
    while non_sys and is_trailing_homework_request(str(non_sys[-1].get("content", ""))):
        non_sys.pop()
        stripped_hw += 1

    later_student = False
    final_unseen = [False] * len(non_sys)
    for i in range(len(non_sys) - 1, -1, -1):
        role = str(non_sys[i].get("role", ""))
        if role in ("assistant", "teacher") and not later_student:
            final_unseen[i] = True
        if role in ("user", "student"):
            later_student = True

    sys_text = student_system_prompt_tmpl.format(problem=str(original_problem))
    turns: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_text, "compute_loss": False, "source_role": "system"}
    ]
    raw_student_idx = 0
    teacher_turns_kept = 0
    student_turns_kept = 0
    student_loss_turns = 0
    dropped_empty_student = 0
    dropped_hw_mid = 0

    for idx, msg in enumerate(non_sys):
        raw_role = str(msg.get("role", ""))
        raw_content = str(msg.get("content", ""))
        if is_trailing_homework_request(raw_content) and idx >= len(non_sys) - 2:
            dropped_hw_mid += 1
            continue
        if raw_role in ("assistant", "teacher"):
            cleaned = clean_teacher_turn(raw_content, is_final_unseen=final_unseen[idx])
            turns.append(
                {
                    "role": "user",
                    "content": cleaned,
                    "compute_loss": False,
                    "source_role": "teacher",
                }
            )
            teacher_turns_kept += 1
        elif raw_role in ("user", "student"):
            cleaned = clean_student_turn(raw_content)
            if not cleaned:
                dropped_empty_student += 1
                raw_student_idx += 1
                continue
            is_opening = is_opening_student_turn(cleaned, raw_student_idx)
            compute_loss = bool(include_opening_loss) if is_opening else True
            turns.append(
                {
                    "role": "assistant",
                    "content": cleaned,
                    "compute_loss": compute_loss,
                    "source_role": "student_opening" if is_opening else "student_reply",
                }
            )
            student_turns_kept += 1
            if compute_loss:
                student_loss_turns += 1
            raw_student_idx += 1
        else:
            raise ValueError(f"Unsupported role in raw dialogue: {raw_role!r}")

    dropped_trailing_teacher = 0
    while len(turns) > 1 and turns[-1]["role"] == "user":
        turns.pop()
        dropped_trailing_teacher += 1
        teacher_turns_kept -= 1

    for t in turns:
        if t["role"] in ("system", "user") and t["compute_loss"]:
            raise AssertionError("CRITICAL: Non-student turn marked compute_loss=True!")
        if t["source_role"] == "teacher" and t["role"] != "user":
            raise AssertionError("CRITICAL: Teacher turn not mapped to user role!")
        assert_no_private_tags(t["content"], context=f"student_view_{t['source_role']}")

    return {
        "turns": turns,
        "stats": {
            "teacher_turns_kept": teacher_turns_kept,
            "student_turns_kept": student_turns_kept,
            "student_loss_turns": student_loss_turns,
            "dropped_trailing_teacher": dropped_trailing_teacher,
            "dropped_trailing_hw_req": stripped_hw + dropped_hw_mid,
            "dropped_empty_student": dropped_empty_student,
        },
    }


def tokenize_student_example(
    student_view: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    allow_truncation: bool = False,
) -> Dict[str, Any]:
    """Tokenize student-perspective turns with exact turn-level loss masking.

    Item 5: ``allow_truncation`` defaults to ``False`` — any dialogue exceeding
    ``max_seq_len`` raises ``ValueError`` instead of silently right-truncating student turns!
    """
    turns = list(student_view["turns"])
    messages = [{"role": t["role"], "content": t["content"]} for t in turns]
    if hasattr(tokenizer, "apply_chat_template"):
        def _extract_ids(obj: Any) -> List[int]:
            if isinstance(obj, Mapping) or hasattr(obj, "get"):
                return list(obj["input_ids"])
            return list(obj)

        full_ids = _extract_ids(
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        labels = [-100] * len(full_ids)
        for i, t in enumerate(turns):
            if not t.get("compute_loss"):
                continue
            if t["role"] != "assistant":
                raise AssertionError("Loss requested on non-assistant turn!")
            prompt_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    messages[:i],
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
            through_ids = _extract_ids(
                tokenizer.apply_chat_template(
                    messages[: i + 1],
                    tokenize=True,
                    add_generation_prompt=False,
                )
            )
            start = len(prompt_ids)
            end = min(len(through_ids), len(full_ids))
            if end <= start:
                continue
            for pos in range(start, end):
                labels[pos] = full_ids[pos]
    else:
        full_ids = []
        labels = []
        for t in turns:
            seg_ids = list(tokenizer.encode(t["content"], add_special_tokens=False))
            sep_ids = list(tokenizer.encode("\n", add_special_tokens=False))
            if t.get("compute_loss"):
                if t["role"] != "assistant":
                    raise AssertionError("Loss requested on non-assistant turn!")
                full_ids.extend(seg_ids + sep_ids)
                labels.extend(seg_ids + [-100] * len(sep_ids))
            else:
                full_ids.extend(seg_ids + sep_ids)
                labels.extend([-100] * (len(seg_ids) + len(sep_ids)))

    truncated = False
    if len(full_ids) > int(max_seq_len):
        if not allow_truncation:
            raise ValueError(
                f"Student training dialogue exceeds max_seq_len={max_seq_len}: n_tokens={len(full_ids)} "
                "(Item 5 hard stop: silent truncation disabled!)"
            )
        full_ids = full_ids[: int(max_seq_len)]
        labels = labels[: int(max_seq_len)]
        truncated = True

    n_supervised = sum(1 for x in labels if x != -100)
    n_masked = len(labels) - n_supervised
    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": [1] * len(full_ids),
        "n_tokens": len(full_ids),
        "n_supervised": n_supervised,
        "n_masked": n_masked,
        "truncated": truncated,
    }


def verify_loss_mask_purity(
    student_view: Mapping[str, Any],
    tokenized: Mapping[str, Any],
    tokenizer: Any,
) -> Dict[str, Any]:
    """Assert ZERO teacher content is supervised and student reply tokens ARE supervised."""
    input_ids = tokenized["input_ids"]
    labels = tokenized["labels"]
    if len(input_ids) != len(labels):
        raise AssertionError("input_ids and labels length mismatch")
    sup_ids = [tid for tid, lab in zip(input_ids, labels) if lab != -100]
    if not sup_ids:
        raise AssertionError("Zero supervised tokens in student training example!")
    decoded_sup = tokenizer.decode(sup_ids, skip_special_tokens=False)
    for t in student_view["turns"]:
        if t["source_role"] == "teacher" and len(t["content"]) >= 16:
            if t["content"] in decoded_sup:
                raise AssertionError("CRITICAL: Teacher turn text leaked into supervised loss tokens!")
    assert_no_private_tags(
        decoded_sup,
        context="supervised_loss_tokens",
        forbidden_tokens=FORBIDDEN_SUPERVISED_LOSS_TOKENS,
    )
    return {
        "ok": True,
        "n_tokens": len(input_ids),
        "n_supervised": len(sup_ids),
        "n_masked": len(input_ids) - len(sup_ids),
    }


def _pct_int(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = int(round((len(sorted_vals) - 1) * q))
    return int(sorted_vals[max(0, min(len(sorted_vals) - 1, idx))])


def build_training_examples_for_half(
    half_problems: Sequence[Mapping[str, Any]],
    *,
    student_system_prompt_tmpl: str = FALLBACK_STUDENT_SYSTEM_PROMPT,
    include_opening_loss: bool = False,
    expected_examples: Optional[int] = None,
    tokenizer: Any = None,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build student-perspective training examples for one half.

    Item 5: NEVER silently skips a dialogue with 0 student loss turns; when ``tokenizer`` is
    provided, tokenizes ALL dialogues, checks loss-mask purity, and hard-stops on any > max_seq_len!
    """
    examples: List[Dict[str, Any]] = []
    agg: Counter = Counter()
    tok_lens: List[int] = []
    sup_lens: List[int] = []
    over_max = 0

    for p in half_problems:
        sid = str(p["source_id"])
        orig_prob = str(p["orig_problem"])
        for d in p["dialogues"]:
            d_idx = int(d.get("dialogue_idx", -1))
            sv = convert_dialogue_to_student_view(
                d.get("messages") or [],
                original_problem=orig_prob,
                student_system_prompt_tmpl=student_system_prompt_tmpl,
                include_opening_loss=include_opening_loss,
            )
            if sv["stats"]["student_loss_turns"] <= 0:
                raise ValueError(
                    f"Dialogue ({sid}, idx={d_idx}) has 0 supervised student reply turns "
                    "(Item 5 hard stop: silent skip disabled!)"
                )
            if tokenizer is not None:
                tk = tokenize_student_example(sv, tokenizer, max_seq_len=max_seq_len, allow_truncation=False)
                verify_loss_mask_purity(sv, tk, tokenizer)
                tok_lens.append(int(tk["n_tokens"]))
                sup_lens.append(int(tk["n_supervised"]))
                if tk["n_tokens"] > int(max_seq_len):
                    over_max += 1
            agg.update(sv["stats"])
            examples.append(
                {
                    "source_id": sid,
                    "dialogue_idx": d_idx,
                    "half": str(p["half"]),
                    "turns": sv["turns"],
                    "stats": sv["stats"],
                }
            )

    if expected_examples is not None and len(examples) != int(expected_examples):
        raise ValueError(
            f"Half training dialogue count mismatch: got {len(examples)} != expected {expected_examples}"
        )

    tok_lens_sorted = sorted(tok_lens)
    sup_lens_sorted = sorted(sup_lens)
    tok_stats = (
        {
            "checked": True,
            "max_seq_len": int(max_seq_len),
            "over_max_seq_len": over_max,
            "min": tok_lens_sorted[0],
            "p50": _pct_int(tok_lens_sorted, 0.50),
            "p90": _pct_int(tok_lens_sorted, 0.90),
            "max": tok_lens_sorted[-1],
            "sup_min": sup_lens_sorted[0],
            "sup_p50": _pct_int(sup_lens_sorted, 0.50),
            "sup_max": sup_lens_sorted[-1],
            "total_tokens": sum(tok_lens_sorted),
            "total_supervised_tokens": sum(sup_lens_sorted),
        }
        if tok_lens_sorted
        else {"checked": False}
    )

    return examples, {
        "n_examples": len(examples),
        "n_unique_problems": len({e["source_id"] for e in examples}),
        "token_length_stats": tok_stats,
        "stats": dict(sorted(agg.items())),
    }
