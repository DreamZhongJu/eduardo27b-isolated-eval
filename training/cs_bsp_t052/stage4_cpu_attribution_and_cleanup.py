"""T-052 Stage 4 Option-B Pure-CPU Error Attribution & /dev/shm Cleanup (Inbox #7, kit-v13).

Hard guarantees (Inbox #7):
  1. 0 GPU: hard-asserts ``os.environ.get("CUDA_VISIBLE_DEVICES") == ""`` at startup;
     zero vLLM/Ray services, zero LLM/network calls, zero test-set paths.
  2. Read-only attribution over Stage 3 v2 Dev-100 ``dev100_4b_eval.jsonl``
     (same-run ``cs_bsp_4b`` 400 dlgs vs ``repro_a`` 400 dlgs):
       - Deterministic 3-way classification of ``teaching == "REJECT"`` dialogues:
         (a) ``turn1_first_error`` (split into ``turn1_blanked`` vs ``turn1_nonblank_error``)
         (b) ``turn2plus_first_error``
         (c) ``unlocatable`` (NEVER force-guesses when judge reasoning is absent or ambiguous)
       - Side-by-side thinking-length cross-table (Turn-1 & Turn-2+ ``p50/p90``, both all turns
         and non-blanked turns) across ``turn1_first_error``, ``turn2plus_first_error``,
         ``unlocatable``, ``teaching_ok``, ``rejected_all``, and ``all_dialogues``.
       - Diagnostic ``math-verify==0.8.0`` Turn-1 scratchpad ``\\boxed{}`` check on both
         rejected and ``teaching_ok`` dialogues for transparent false-positive calibration.
  3. Strict whitelist-only cleanup under ``/dev/shm/zhujie_a_group/t052_work/``:
     NEVER touches any sibling directory under ``/dev/shm/zhujie_a_group/`` and NEVER deletes
     any file under ``/data/.../runs/t052_cs_bsp_4b_v1/``.

Privacy guarantee:
  Zero problem text, gold answers, dialogue text, or judge reasoning text is ever printed
  or written to output JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Callable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.cs_bsp_t051.prompts_and_protocol import (  # noqa: E402
    assert_no_forbidden_test_paths,
    split_teacher_thinking_and_visible,
)

# Strict whitelist of removable subdirectories inside /dev/shm/zhujie_a_group/t052_work/ ONLY.
ALLOWED_T052_WORK_CLEANUP_SUBDIRS: frozenset[str] = frozenset(
    {
        "rl_stage4_ckpts",
        "checkpoints",
        "checkpoints_v2_optc",
        "sft_data",
        "sft_data_v2_optc",
        "sft_data_v2_qwen35",
    }
)

_TURN_NUM_RE = re.compile(
    r"\b(?:turn|teacher\s+turn|tutor\s+turn|response|message)\s*#?\s*(\d{1,2})\b",
    re.IGNORECASE,
)
_ORDINAL_TURN_RE = re.compile(
    r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|initial|opening)\s+"
    r"(?:turn|response|reply|message|teacher\s+turn|tutor\s+turn)\b",
    re.IGNORECASE,
)
_QUOTED_SPAN_RE = re.compile(r'["“]([^"”]{15,160})["”]')

_ORDINAL_TO_TURN: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "initial": 1,
    "opening": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
}


def assert_zero_gpu_env() -> None:
    """Hard-assert CUDA_VISIBLE_DEVICES is explicitly empty string (0 GPU guarantee)."""
    val = os.environ.get("CUDA_VISIBLE_DEVICES")
    if val != "":
        raise RuntimeError(
            f"Inbox #7 requires 0 GPU with CUDA_VISIBLE_DEVICES='' explicitly set, got {val!r}"
        )


def write_private_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content inside the last balanced ``\\boxed{...}`` in ``text``, or None."""
    s = str(text or "")
    idx = s.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(s) and depth > 0:
        ch = s[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    if depth != 0:
        return None
    res = "".join(out).strip()
    return res if res else None


def make_cpu_boxed_verifier() -> Callable[[str, str], Optional[bool]]:
    """Return a deterministic CPU verifier ``(pred_boxed, gold_answer) -> True | False | None``.

    Returns:
      - ``True`` if provably mathematically equivalent;
      - ``False`` ONLY if both ``pred_boxed`` and ``gold_answer`` parse cleanly into
        non-empty mathematical objects AND ``verify`` confirms they are NOT equivalent;
      - ``None`` if parsing is uncertain/empty (never force-classifies ambiguous syntax as wrong).
    """
    from math_verify import parse as mv_parse, verify as mv_verify

    def _norm(s: str) -> str:
        return re.sub(r"\s+", "", str(s or "").strip())

    def _verify(pred_boxed: str, gold_answer: str) -> Optional[bool]:
        p_raw = str(pred_boxed or "").strip()
        g_raw = str(gold_answer or "").strip()
        if not p_raw or not g_raw:
            return None
        if _norm(p_raw) == _norm(g_raw):
            return True
        try:
            g_parsed = mv_parse(f"${g_raw}$" if "$" not in g_raw else g_raw)
            p_parsed = mv_parse(f"\\boxed{{{p_raw}}}")
            if not g_parsed or not p_parsed:
                return None
            if mv_verify(g_parsed, p_parsed):
                return True
            # Symmetric check in case argument order matters for symbolic forms
            if mv_verify(p_parsed, g_parsed):
                return True
            return False
        except Exception:
            return None

    return _verify


def _locate_turn_from_judge_reasoning(
    reasoning: str,
    assistant_visible_turns: Sequence[str],
) -> Optional[int]:
    """Deterministically locate earliest teacher turn (1-indexed) cited in judge reasoning, or None."""
    r = str(reasoning or "").strip()
    if not r:
        return None
    hits: list[int] = []
    n_turns = len(assistant_visible_turns)

    for m in _TURN_NUM_RE.finditer(r):
        t = int(m.group(1))
        if 1 <= t <= max(1, n_turns):
            hits.append(t)

    for m in _ORDINAL_TURN_RE.finditer(r):
        t = _ORDINAL_TO_TURN.get(m.group(1).lower())
        if t is not None and 1 <= t <= max(1, n_turns):
            hits.append(t)

    # Exact substring match of long quoted spans uniquely matching one assistant turn
    for m in _QUOTED_SPAN_RE.finditer(r):
        quote = m.group(1).strip().lower()
        if len(quote) < 15:
            continue
        matched_turns = [
            idx + 1
            for idx, vis in enumerate(assistant_visible_turns)
            if quote in str(vis or "").lower()
        ]
        if len(matched_turns) == 1:
            hits.append(matched_turns[0])

    return min(hits) if hits else None


def _percentile(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(float(x) for x in vals)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (idx - lo) * (s[hi] - s[lo]), 2)


def classify_dialogue_error_turn(
    rec: Mapping[str, Any],
    *,
    gold_answer: Optional[str] = None,
    boxed_verifier: Optional[Callable[[str, str], Optional[bool]]] = None,
) -> dict[str, Any]:
    """Deterministically classify one dialogue's first error turn (ZERO guessing).

    Returns numeric/categorical labels only (zero plaintext).
    """
    teaching_ok = str(rec.get("teaching", "")).upper() == "OK"
    msgs = rec.get("messages") or []
    asst_raw = [
        str(m.get("content") or "")
        for m in msgs
        if isinstance(m, Mapping) and m.get("role") == "assistant"
    ]
    asst_splits = [
        split_teacher_thinking_and_visible(c, assume_thinking=True) for c in asst_raw
    ]
    asst_visible = [str(sp.get("visible") or "") for sp in asst_splits]
    asst_thinking = [str(sp.get("thinking") or "") for sp in asst_splits]
    asst_blanked = [bool(sp.get("blanked")) for sp in asst_splits]

    t1_blanked = bool(asst_blanked[0]) if asst_blanked else False
    t2p_blanked_turns = [idx + 1 for idx, b in enumerate(asst_blanked[1:], start=1) if b]
    t2p_any_blanked = bool(t2p_blanked_turns)

    # Check Turn-1 & Turn-2+ scratchpad \boxed{} against gold_answer (if available)
    t1_boxed = extract_last_boxed(asst_thinking[0]) if asst_thinking else None
    t1_boxed_verdict: Optional[bool] = None
    if t1_boxed is not None and gold_answer is not None and boxed_verifier is not None:
        t1_boxed_verdict = boxed_verifier(t1_boxed, gold_answer)

    t2p_wrong_boxed_turn: Optional[int] = None
    if gold_answer is not None and boxed_verifier is not None:
        for idx, thk in enumerate(asst_thinking[1:], start=2):
            bx = extract_last_boxed(thk)
            if bx is not None and boxed_verifier(bx, gold_answer) is False:
                t2p_wrong_boxed_turn = idx
                break

    # Optional judge reasoning text if present in the JSONL schema
    reasoning_raw = (
        rec.get("teaching_reasoning")
        or rec.get("judge_teaching_reasoning")
        or ((rec.get("judge_reasoning") or {}).get("teaching") if isinstance(rec.get("judge_reasoning"), Mapping) else None)
    )
    has_judge_reasoning = isinstance(reasoning_raw, str) and bool(reasoning_raw.strip())
    cited_turn = (
        _locate_turn_from_judge_reasoning(str(reasoning_raw), asst_visible)
        if has_judge_reasoning
        else None
    )

    # Thinking token arrays (align with stored tokenizer counts from eval_dev100_4b.py)
    t1_tok = rec.get("thinking_tokens_turn1")
    t1_tok_f = float(t1_tok) if isinstance(t1_tok, (int, float)) else None
    t2p_toks_raw = rec.get("thinking_tokens_turn2plus_list") or []
    t2p_toks = [float(x) for x in t2p_toks_raw if isinstance(x, (int, float))]
    # Pair Turn 2+ token counts with non-blanked flags
    t2p_nonblank_toks: list[float] = []
    for i, tok_val in enumerate(t2p_toks):
        is_bl = asst_blanked[i + 1] if (i + 1) < len(asst_blanked) else False
        if not is_bl:
            t2p_nonblank_toks.append(tok_val)

    crosstab_cell = (
        ("T" if bool(rec.get("ever_solved")) else "F")
        + ("T" if bool(rec.get("eoc_used")) else "F")
        + ("T" if teaching_ok else "F")
    )

    if teaching_ok:
        category = "teaching_ok"
        sub_reason = "teaching_ok"
    else:
        # Strict deterministic 3-way attribution (NO guessing!)
        if t1_blanked:
            category = "turn1_first_error"
            sub_reason = "turn1_blanked"
        elif cited_turn == 1:
            category = "turn1_first_error"
            sub_reason = "turn1_judge_cited"
        elif t1_boxed_verdict is False:
            category = "turn1_first_error"
            sub_reason = "turn1_think_boxed_wrong"
        elif cited_turn is not None and cited_turn >= 2:
            category = "turn2plus_first_error"
            sub_reason = "turn2plus_judge_cited"
        elif t2p_any_blanked:
            category = "turn2plus_first_error"
            sub_reason = "turn2plus_blanked"
        elif t2p_wrong_boxed_turn is not None:
            category = "turn2plus_first_error"
            sub_reason = "turn2plus_think_boxed_wrong"
        else:
            category = "unlocatable"
            if t1_boxed_verdict is True:
                sub_reason = "unlocatable_t1_boxed_correct"
            elif t1_boxed is None:
                sub_reason = "unlocatable_t1_no_boxed"
            else:
                sub_reason = "unlocatable_t1_boxed_unparsed"

    return {
        "arm_id": str(rec.get("arm_id", "")),
        "source_id": str(rec.get("source_id", "")),
        "is_hard46": bool(rec.get("is_hard46", False)),
        "teaching_ok": teaching_ok,
        "crosstab_cell": crosstab_cell,
        "category": category,
        "sub_reason": sub_reason,
        "has_judge_reasoning": has_judge_reasoning,
        "t1_blanked": t1_blanked,
        "t2p_any_blanked": t2p_any_blanked,
        "t1_has_boxed": t1_boxed is not None,
        "t1_boxed_verdict": t1_boxed_verdict,
        "t1_think_tokens": t1_tok_f,
        "t2p_think_tokens_all": t2p_toks,
        "t2p_think_tokens_nonblank": t2p_nonblank_toks,
    }


def _summarize_thinking_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    t1_all = [float(r["t1_think_tokens"]) for r in rows if r.get("t1_think_tokens") is not None]
    t1_nb = [
        float(r["t1_think_tokens"])
        for r in rows
        if r.get("t1_think_tokens") is not None and not r.get("t1_blanked")
    ]
    t2p_all = [float(x) for r in rows for x in (r.get("t2p_think_tokens_all") or [])]
    t2p_nb = [float(x) for r in rows for x in (r.get("t2p_think_tokens_nonblank") or [])]
    return {
        "n_dialogues": len(rows),
        "t1_all_n": len(t1_all),
        "t1_all_p50": _percentile(t1_all, 0.50),
        "t1_all_p90": _percentile(t1_all, 0.90),
        "t1_nonblank_n": len(t1_nb),
        "t1_nonblank_p50": _percentile(t1_nb, 0.50),
        "t1_nonblank_p90": _percentile(t1_nb, 0.90),
        "t2p_all_turns": len(t2p_all),
        "t2p_all_p50": _percentile(t2p_all, 0.50),
        "t2p_all_p90": _percentile(t2p_all, 0.90),
        "t2p_nonblank_turns": len(t2p_nb),
        "t2p_nonblank_p50": _percentile(t2p_nb, 0.50),
        "t2p_nonblank_p90": _percentile(t2p_nb, 0.90),
    }


def load_val_gold_answers(val_parquet: Path) -> dict[str, str]:
    """Load ``source_id -> gold_answer`` from Dev-100 val.parquet (CPU read-only)."""
    import pandas as pd

    val_parquet = Path(val_parquet)
    assert_no_forbidden_test_paths([val_parquet])
    df = pd.read_parquet(val_parquet)
    out: dict[str, str] = {}
    for idx in range(len(df)):
        row = df.iloc[idx]
        raw_ei = row["extra_info"] if "extra_info" in df.columns else {}
        ei = dict(raw_ei) if isinstance(raw_ei, dict) else (json.loads(raw_ei) if isinstance(raw_ei, str) else {})
        sid = str(ei.get("source_id") if ei.get("source_id") is not None else idx)
        ans = str(ei.get("answer") if ei.get("answer") is not None else row.get("answer", ""))
        out[sid] = ans
    return out


def analyze_dev100_cpu_attribution(
    eval_jsonl: Path,
    *,
    gold_answers_by_sid: Optional[Mapping[str, str]] = None,
    arms: Sequence[str] = ("cs_bsp_4b", "repro_a"),
    boxed_verifier: Optional[Callable[[str, str], Optional[bool]]] = None,
) -> dict[str, Any]:
    """Run deterministic 0-GPU error-turn & thinking-length attribution on ``dev100_4b_eval.jsonl``."""
    eval_jsonl = Path(eval_jsonl)
    assert_no_forbidden_test_paths([eval_jsonl])
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"Missing Dev-100 eval JSONL: {eval_jsonl}")

    verifier = boxed_verifier if boxed_verifier is not None else (
        make_cpu_boxed_verifier() if gold_answers_by_sid is not None else None
    )

    dedup: dict[str, dict[str, Any]] = {}
    with eval_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            aid = str(rec.get("arm_id", ""))
            if aid not in arms:
                continue
            key = f"{aid}::{rec.get('source_id')}::{rec.get('dialogue_idx')}"
            dedup[key] = rec

    by_arm: dict[str, dict[str, Any]] = {}
    for arm_id in arms:
        arm_recs = [r for r in dedup.values() if str(r.get("arm_id")) == arm_id]
        classified = [
            classify_dialogue_error_turn(
                r,
                gold_answer=(gold_answers_by_sid.get(str(r.get("source_id", ""))) if gold_answers_by_sid else None),
                boxed_verifier=verifier,
            )
            for r in arm_recs
        ]
        rejected = [c for c in classified if not c["teaching_ok"]]
        ok_rows = [c for c in classified if c["teaching_ok"]]
        t1_err = [c for c in rejected if c["category"] == "turn1_first_error"]
        t2p_err = [c for c in rejected if c["category"] == "turn2plus_first_error"]
        unloc = [c for c in rejected if c["category"] == "unlocatable"]

        sub_counts: dict[str, int] = {}
        for c in rejected:
            sr = str(c["sub_reason"])
            sub_counts[sr] = sub_counts.get(sr, 0) + 1

        # Calibration table: Turn-1 scratchpad \boxed{} verdict on teaching_ok vs rejected
        def _t1_boxed_stats(subset: Sequence[Mapping[str, Any]]) -> dict[str, int]:
            return {
                "n": len(subset),
                "t1_blanked": sum(1 for x in subset if x["t1_blanked"]),
                "t1_has_boxed": sum(1 for x in subset if x["t1_has_boxed"]),
                "t1_boxed_correct": sum(1 for x in subset if x["t1_boxed_verdict"] is True),
                "t1_boxed_wrong": sum(1 for x in subset if x["t1_boxed_verdict"] is False),
                "t1_boxed_unparsed": sum(
                    1 for x in subset if x["t1_has_boxed"] and x["t1_boxed_verdict"] is None
                ),
            }

        # Category x FTF crosstab
        cat_ftf = {
            "turn1_first_error": sum(1 for c in t1_err if c["crosstab_cell"] == "FTF"),
            "turn2plus_first_error": sum(1 for c in t2p_err if c["crosstab_cell"] == "FTF"),
            "unlocatable": sum(1 for c in unloc if c["crosstab_cell"] == "FTF"),
        }

        n_rej = len(rejected)
        t1_blank_rej = sum(1 for c in t1_err if c["sub_reason"] == "turn1_blanked")
        t1_nonblank_rej = len(t1_err) - t1_blank_rej

        by_arm[arm_id] = {
            "n_dialogues": len(classified),
            "n_teaching_ok": len(ok_rows),
            "n_teaching_reject": n_rej,
            "judge_reasoning_present_count": sum(1 for c in classified if c["has_judge_reasoning"]),
            "error_turn_breakdown": {
                "turn1_first_error": len(t1_err),
                "turn1_first_error_share_of_reject": round(len(t1_err) / float(n_rej), 6) if n_rej else 0.0,
                "turn1_blanked": t1_blank_rej,
                "turn1_nonblank_error": t1_nonblank_rej,
                "turn2plus_first_error": len(t2p_err),
                "turn2plus_first_error_share_of_reject": round(len(t2p_err) / float(n_rej), 6) if n_rej else 0.0,
                "unlocatable": len(unloc),
                "unlocatable_share_of_reject": round(len(unloc) / float(n_rej), 6) if n_rej else 0.0,
                "sub_reason_counts": dict(sorted(sub_counts.items())),
                "ftf_overlap_by_category": cat_ftf,
            },
            "t1_boxed_calibration": {
                "rejected": _t1_boxed_stats(rejected),
                "teaching_ok": _t1_boxed_stats(ok_rows),
            },
            "thinking_length_crosstab": {
                "turn1_first_error": _summarize_thinking_group(t1_err),
                "turn2plus_first_error": _summarize_thinking_group(t2p_err),
                "unlocatable": _summarize_thinking_group(unloc),
                "rejected_all": _summarize_thinking_group(rejected),
                "teaching_ok": _summarize_thinking_group(ok_rows),
                "all_dialogues": _summarize_thinking_group(classified),
            },
        }

    return {
        "eval_jsonl": str(eval_jsonl),
        "arms": by_arm,
    }


def safe_cleanup_t052_shm_work(
    shm_work_dir: Path,
    *,
    subdirs: Sequence[str] = tuple(sorted(ALLOWED_T052_WORK_CLEANUP_SUBDIRS)),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Strict whitelist-only cleanup of temporary T-052 training dirs under ``.../zhujie_a_group/t052_work/``.

    Hard-blocks:
      - Any directory whose name is not ``t052_work`` or whose parent is not ``zhujie_a_group``;
      - Any subdirectory name not in ``ALLOWED_T052_WORK_CLEANUP_SUBDIRS``;
      - Any symlink or path traversal outside ``shm_work_dir``.
    """
    raw_dir = Path(shm_work_dir)
    if raw_dir.is_symlink():
        raise ValueError(f"Refusing to clean symlinked work dir: {raw_dir}")
    resolved_dir = raw_dir.resolve()
    if resolved_dir.name != "t052_work" or resolved_dir.parent.name != "zhujie_a_group":
        raise ValueError(
            f"Whitelist guard: cleanup strictly limited to .../zhujie_a_group/t052_work, got {resolved_dir}"
        )

    for sub in subdirs:
        if sub not in ALLOWED_T052_WORK_CLEANUP_SUBDIRS or "/" in sub or "\\" in sub or ".." in sub:
            raise ValueError(f"Whitelist guard: forbidden cleanup subdir {sub!r}")

    usage_target = resolved_dir if resolved_dir.exists() else resolved_dir.parent
    free_before_bytes = shutil.disk_usage(usage_target).free if usage_target.exists() else 0

    removed: list[dict[str, Any]] = []
    skipped_missing: list[str] = []
    for sub in subdirs:
        cand = resolved_dir / sub
        if not cand.exists() and not cand.is_symlink():
            skipped_missing.append(sub)
            continue
        if cand.is_symlink():
            raise ValueError(f"Whitelist guard: refusing to remove symlink {cand}")
        cand_resolved = cand.resolve()
        if cand_resolved.parent != resolved_dir:
            raise ValueError(f"Whitelist guard: path escape detected {cand_resolved} not under {resolved_dir}")
        size_bytes = sum(
            f.stat().st_size for f in cand_resolved.rglob("*") if f.is_file() and not f.is_symlink()
        )
        if not dry_run:
            shutil.rmtree(cand_resolved)
        removed.append({"subdir": sub, "bytes": int(size_bytes), "dry_run": bool(dry_run)})

    free_after_bytes = shutil.disk_usage(usage_target).free if usage_target.exists() else 0
    remaining_entries = (
        sorted(p.name for p in resolved_dir.iterdir()) if resolved_dir.is_dir() else []
    )
    return {
        "shm_work_dir": str(resolved_dir),
        "dry_run": bool(dry_run),
        "removed": removed,
        "removed_total_bytes": sum(r["bytes"] for r in removed),
        "skipped_missing": skipped_missing,
        "remaining_entries": remaining_entries,
        "shm_free_before_gb": round(free_before_bytes / (1024 ** 3), 2),
        "shm_free_after_gb": round(free_after_bytes / (1024 ** 3), 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    assert_zero_gpu_env()

    ap = argparse.ArgumentParser(
        description="T-052 Stage 4 Option-B 0-GPU CPU Attribution & /dev/shm Cleanup (kit-v13)"
    )
    ap.add_argument("--base", type=Path, default=Path("/data/users/zhujie/bzhang/a_group_pro5000"))
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--shm-work-dir", type=Path, default=Path("/dev/shm/zhujie_a_group/t052_work"))
    ap.add_argument("--skip-cleanup", action="store_true")
    args = ap.parse_args(argv)

    base = args.base.resolve()
    run_dir = args.run_dir.resolve()
    eval_jsonl = run_dir / "stage3_v2_optc" / "transcripts" / "dev100_4b_eval.jsonl"
    val_parquet = base / "data" / "routeA_t026" / "val.parquet"
    backup_dir = run_dir / "sft_v2_epoch2_backup"
    assert_no_forbidden_test_paths([base, run_dir, eval_jsonl, val_parquet])

    gold_map = load_val_gold_answers(val_parquet)
    attr = analyze_dev100_cpu_attribution(
        eval_jsonl,
        gold_answers_by_sid=gold_map,
        arms=("cs_bsp_4b", "repro_a"),
    )

    cleanup_info = (
        {"skipped": True}
        if args.skip_cleanup
        else safe_cleanup_t052_shm_work(args.shm_work_dir, dry_run=False)
    )

    data_free_gb = round(shutil.disk_usage("/data").free / (1024 ** 3), 2) if Path("/data").exists() else None
    out = {
        "stage": "stage4_option_b_cpu_wrapup",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "attribution": attr,
        "shm_cleanup": cleanup_info,
        "preserved_data_artifacts": {
            "sft_v2_epoch2_backup_exists": backup_dir.is_dir(),
            "stage3_v2_eval_jsonl_exists": eval_jsonl.is_file(),
            "data_free_gb": data_free_gb,
        },
    }
    out_path = run_dir / "stage4_rl" / "cpu_attribution_and_cleanup_summary.json"
    write_private_json(out_path, out)

    print("status: T052_CPU_WRAPUP_DONE")
    print(f"summary_json: {out_path}")
    for aid in ("cs_bsp_4b", "repro_a"):
        ad = attr["arms"][aid]
        eb = ad["error_turn_breakdown"]
        cal = ad["t1_boxed_calibration"]
        print(
            f"arm={aid} n={ad['n_dialogues']} ok={ad['n_teaching_ok']} rej={ad['n_teaching_reject']} "
            f"judge_reason_present={ad['judge_reasoning_present_count']} | "
            f"t1_err={eb['turn1_first_error']} (blank={eb['turn1_blanked']}, nonblank={eb['turn1_nonblank_error']}) "
            f"t2p_err={eb['turn2plus_first_error']} unloc={eb['unlocatable']} "
            f"sub={json.dumps(eb['sub_reason_counts'], separators=(',', ':'))}"
        )
        print(
            f"arm={aid}_t1_boxed_cal rej={json.dumps(cal['rejected'], separators=(',', ':'))} "
            f"ok={json.dumps(cal['teaching_ok'], separators=(',', ':'))}"
        )
        for grp in (
            "turn1_first_error",
            "turn2plus_first_error",
            "unlocatable",
            "rejected_all",
            "teaching_ok",
            "all_dialogues",
        ):
            g = ad["thinking_length_crosstab"][grp]
            print(
                f"arm={aid}_len grp={grp} n={g['n_dialogues']} "
                f"t1_all={g['t1_all_p50']}/{g['t1_all_p90']} t1_nb={g['t1_nonblank_p50']}/{g['t1_nonblank_p90']} "
                f"t2p_all={g['t2p_all_p50']}/{g['t2p_all_p90']} t2p_nb={g['t2p_nonblank_p50']}/{g['t2p_nonblank_p90']}"
            )
    if not args.skip_cleanup:
        removed_detail = [
            f"{r['subdir']}:{r['bytes'] / (1024 ** 3):.2f}G"
            for r in cleanup_info["removed"]
        ]
        print(
            f"shm_cleanup removed={len(cleanup_info['removed'])} "
            f"detail={removed_detail} "
            f"freed_gb={cleanup_info['removed_total_bytes'] / (1024 ** 3):.2f} "
            f"shm_free_before_gb={cleanup_info['shm_free_before_gb']} "
            f"shm_free_after_gb={cleanup_info['shm_free_after_gb']} "
            f"remaining={cleanup_info['remaining_entries']}"
        )
    print(
        f"data_preserved backup={backup_dir.is_dir()} eval_jsonl={eval_jsonl.is_file()} "
        f"data_free_gb={data_free_gb}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
