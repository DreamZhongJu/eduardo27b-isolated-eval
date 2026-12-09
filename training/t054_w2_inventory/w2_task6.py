"""T-054 W2 task 6: 27B per-turn thinking-length distribution (0 GPU, read-only recount).

Reads already-landed transcripts (T-051 27B B1 arm) and, for cross-tokenizer comparability,
the T-052 4B Dev-100 eval records. Never prints dialogue text; emits counts and statistics only.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from training.cs_bsp_t051.prompts_and_protocol import split_teacher_thinking_and_visible

from training.t054_w2_inventory.w2_common import (
    StopLine,
    file_inventory,
    read_jsonl,
    summarize_numbers,
)

DEFAULT_T051_RUN_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t051_cs_bsp_dev100_v1"
)
DEFAULT_T052_RUN_DIR = Path(
    "/data/users/zhujie/bzhang/a_group_pro5000/runs/t052_cs_bsp_4b_v1"
)
LLAMA_TOKENIZER_DIR = Path("/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct")
LLAMA_TOKENIZER_HUB_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
THINKING_ARM_27B = "B1"
REFERENCE_ARMS_4B: tuple[str, ...] = ("cs_bsp_4b", "repro_a")
T052_P50_THRESHOLD = 853.0


def load_llama_tokenizer() -> tuple[Any, str]:
    """Load the card-mandated Meta-Llama-3.1-8B-Instruct tokenizer (CPU, tokenizer files only)."""
    from transformers import AutoTokenizer

    cands: list[Path] = []
    env = os.environ.get("T054_LLAMA_TOKENIZER", "").strip()
    if env:
        cands.append(Path(env))
    cands.append(LLAMA_TOKENIZER_DIR)
    for c in cands:
        if c.is_dir():
            return AutoTokenizer.from_pretrained(str(c), local_files_only=True), str(c)
    try:
        tok = AutoTokenizer.from_pretrained(LLAMA_TOKENIZER_HUB_ID, local_files_only=True)
        return tok, LLAMA_TOKENIZER_HUB_ID
    except Exception as exc:  # noqa: BLE001
        raise StopLine(f"llama_tokenizer_unavailable: {type(exc).__name__}") from exc


def _count_tokens(tokenizer: Any, text: str) -> int:
    if not text:
        return 0
    return int(len(tokenizer(text, add_special_tokens=False)["input_ids"]))


def _turn_thinking(content: str) -> Optional[dict[str, Any]]:
    """Return thinking split for one assistant turn, or None when the turn carries no think tags."""
    raw = content or ""
    if "<think>" not in raw and "</think>" not in raw:
        return None
    sp = split_teacher_thinking_and_visible(raw, assume_thinking=True)
    return {
        "thinking": str(sp.get("thinking") or ""),
        "blanked": bool(sp.get("blanked")),
        "unterminated": bool(sp.get("unterminated_think")),
    }


def _assistant_contents(rec: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for m in rec.get("messages") or []:
        if isinstance(m, Mapping) and m.get("role") == "assistant":
            out.append(str(m.get("content") or ""))
    return out


def _iter_dialogue_turns(
    records: Sequence[Mapping[str, Any]],
) -> Iterator[tuple[str, int, list[Optional[dict[str, Any]]]]]:
    for rec in records:
        sid = str(rec.get("source_id") or "")
        d_idx = int(rec.get("dialogue_idx", 0) or 0)
        turns = [_turn_thinking(c) for c in _assistant_contents(rec)]
        yield sid, d_idx, turns


def _collect(
    records: Sequence[Mapping[str, Any]], tokenizer: Any
) -> dict[str, Any]:
    per_turn: dict[int, list[int]] = {}
    t1_all: list[int] = []
    t1_nb: list[int] = []
    t2p_all: list[int] = []
    t2p_nb: list[int] = []
    n_dialogues = 0
    n_turns_total = 0
    n_turns_with_think = 0
    n_blanked = 0
    n_unterminated = 0
    n_empty_thinking = 0
    sids: set[str] = set()

    for sid, _d_idx, turns in _iter_dialogue_turns(records):
        n_dialogues += 1
        sids.add(sid)
        n_turns_total += len(turns)
        for i, sp in enumerate(turns, start=1):
            if sp is None:
                continue
            n_turns_with_think += 1
            if sp["blanked"]:
                n_blanked += 1
            if sp["unterminated"]:
                n_unterminated += 1
            if not sp["thinking"]:
                n_empty_thinking += 1
            tok = _count_tokens(tokenizer, sp["thinking"])
            per_turn.setdefault(i, []).append(tok)
            if i == 1:
                t1_all.append(tok)
                if not sp["blanked"]:
                    t1_nb.append(tok)
            else:
                t2p_all.append(tok)
                if not sp["blanked"]:
                    t2p_nb.append(tok)

    return {
        "n_problems": len(sids),
        "n_dialogues": n_dialogues,
        "n_assistant_turns": n_turns_total,
        "n_turns_with_think_tags": n_turns_with_think,
        "n_turns_blanked": n_blanked,
        "n_turns_unterminated_think": n_unterminated,
        "n_turns_empty_thinking": n_empty_thinking,
        "per_turn_index": {str(k): summarize_numbers(v) for k, v in sorted(per_turn.items())},
        "turn1_all": summarize_numbers(t1_all),
        "turn1_nonblank": summarize_numbers(t1_nb),
        "turn2plus_all": summarize_numbers(t2p_all),
        "turn2plus_nonblank": summarize_numbers(t2p_nb),
    }


def _stored_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize stored per-turn thinking token counts when the records carry them."""
    t1: list[float] = []
    t2p: list[float] = []
    n_recs = 0
    for r in records:
        if r.get("thinking_tokens_turn1") is None and not r.get("thinking_tokens_turn2plus_list"):
            continue
        n_recs += 1
        v1 = r.get("thinking_tokens_turn1")
        if isinstance(v1, (int, float)):
            t1.append(float(v1))
        for x in r.get("thinking_tokens_turn2plus_list") or []:
            if isinstance(x, (int, float)):
                t2p.append(float(x))
    return {
        "n_records_with_stored_counts": n_recs,
        "turn1": summarize_numbers(t1),
        "turn2plus": summarize_numbers(t2p),
    }


def _find_stored_count_files(run_dir: Path) -> list[Path]:
    out: list[Path] = []
    full = run_dir / "full"
    if not full.is_dir():
        return out
    for p in sorted(full.rglob("*.jsonl")):
        if "transcripts" in p.parts:
            continue
        out.append(p)
    return out


def _read_records(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def _dedup_by_key(records: Sequence[Mapping[str, Any]], key_fields: Sequence[str]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, ...], dict[str, Any]] = {}
    for r in records:
        key = tuple(str(r.get(k, "")) for k in key_fields)
        seen[key] = dict(r)
    return list(seen.values())


def run_task6(ctx: Mapping[str, Any]) -> dict[str, Any]:
    t051_run: Path = ctx.get("t051_run_dir", DEFAULT_T051_RUN_DIR)
    t052_run: Path = ctx.get("t052_run_dir", DEFAULT_T052_RUN_DIR)

    b1_path = t051_run / "full" / "transcripts" / f"{THINKING_ARM_27B}.jsonl"
    if not b1_path.is_file():
        raise StopLine(f"missing_27b_transcripts: {b1_path}")
    b1_records = _read_records(b1_path)
    if not b1_records:
        raise StopLine("empty_27b_transcripts")

    n_with_text = sum(
        1
        for r in b1_records
        if any(_turn_thinking(c) is not None for c in _assistant_contents(r))
    )
    if n_with_text == 0:
        raise StopLine("no_per_turn_thinking_text_in_landed_records")

    tokenizer, tok_source = load_llama_tokenizer()
    out: dict[str, Any] = {
        "status": "OK",
        "tokenizer": {"name": LLAMA_TOKENIZER_HUB_ID, "source": tok_source, "device": "cpu"},
        "inputs": {"27b_transcripts": file_inventory(b1_path)},
        "27b_arm": THINKING_ARM_27B,
        "27b": _collect(b1_records, tokenizer),
    }

    stored_files = _find_stored_count_files(t051_run)
    stored_blocks: list[dict[str, Any]] = []
    for p in stored_files:
        try:
            recs = _read_records(p)
        except Exception:  # noqa: BLE001
            continue
        blk = _stored_counts(recs)
        if blk["n_records_with_stored_counts"]:
            stored_blocks.append({"file": file_inventory(p), **blk})
    out["27b_stored_counts_27b_tokenizer"] = stored_blocks

    eval_path = t052_run / "stage3_v2_optc" / "transcripts" / "dev100_4b_eval.jsonl"
    if eval_path.is_file():
        raw = _read_records(eval_path)
        ref: dict[str, Any] = {"eval_jsonl": file_inventory(eval_path), "arms": {}}
        for arm in REFERENCE_ARMS_4B:
            arm_recs = _dedup_by_key(
                [r for r in raw if str(r.get("arm_id")) == arm],
                ("arm_id", "source_id", "dialogue_idx"),
            )
            if not arm_recs:
                continue
            ref["arms"][arm] = {
                "same_tokenizer_recompute": _collect(arm_recs, tokenizer),
                "stored_counts_4b_tokenizer": _stored_counts(arm_recs),
            }
        out["reference_4b"] = ref
    else:
        out["reference_4b"] = {"eval_jsonl": str(eval_path), "present": False}

    nb = out["27b"]["turn2plus_nonblank"]
    p50_nb = nb.get("p50")
    sd_nb = nb.get("sd")
    n_nb = nb.get("n")
    criterion_p50 = p50_nb is not None and float(p50_nb) > T052_P50_THRESHOLD
    out["readout"] = {
        "threshold_tokens": T052_P50_THRESHOLD,
        "reference": "T-052 4B Turn-2+ non-blanked p50 (repro_a=853, cs_bsp_4b=408)",
        "27b_turn2plus_nonblank_p50": p50_nb,
        "27b_turn2plus_nonblank_sd": sd_nb,
        "27b_turn2plus_nonblank_n": n_nb,
        "27b_turn2plus_all_p50": out["27b"]["turn2plus_all"].get("p50"),
        "p50_gt_threshold": bool(criterion_p50),
        "variance_small_defined_in_card": False,
        "criterion_met": bool(criterion_p50),
        "decision": (
            "no_thinking_budget_scheduling"
            if criterion_p50
            else "criterion_not_met_report_only"
        ),
    }
    return out
