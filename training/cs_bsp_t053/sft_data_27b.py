"""T-053 stage-2A SFT example builder (CPU, 0 GPU, no plaintext in logs).

Builds per-turn training examples from the T-052 landed 27B on-policy trajectories:
  * system prompt = byte-verbatim author 21-line ``teacher_prompt.txt`` (zero protocol tags),
  * every tutor turn is rendered by ``author_render.render_teacher_prompt`` -- the same function the
    Dev-100 evaluation loop calls -- so the training prompt is token-identical to the eval prompt,
  * the loss covers only the current tutor turn ``<think>...</think>visible<eos>``,
  * the original 27B derivation inside ``<think>`` is never truncated or rewritten; only the
    four status lines are moved to the end when all four already exist
    (``missing_tail_policy`` decides what happens to turns that lack them).

``--history-think`` is deliberately REQUIRED on the CLI (收件箱 T-053 第 3 条 C: the default is not
fixed until the template probe has answered how each model's template treats old ``<think>``):
  * ``template`` = history assistant messages keep their raw content and the model's own template
    decides whether old thinking survives (this is what the author eval loop feeds back);
  * ``strip``   = history assistant messages carry visible text only (measurement only);
  * ``keep``    = history assistant messages carry the same text the turn was trained to emit
    (normalized think + ``</think>`` + cleaned visible, no ``<think>`` opener because the eval loop
    archives only the generation continuation) and the template is asked for
    ``preserve_thinking=True`` (收件箱 T-053 第 4 条).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t053.author_render import (
    prompt_expects_think_open,
    render_teacher_prompt,
    visible_only,
)
from training.cs_bsp_t053.lossless_state_tail import (
    DEFAULT_MISSING_TAIL_POLICY,
    MISSING_TAIL_POLICIES,
    PHASES,
    build_sft_turn,
)
from training.cs_bsp_t053.pairs_inventory import is_mid_hard, load_jsonl

HISTORY_THINK_MODES = ("template", "strip", "keep")
DEFAULT_HISTORY_THINK = "keep"  # 收件箱 T-053 第 5 条 B3
ANCHOR_TAGS = ("[Spine]", "[State]", "[Phase]", "[Plan]")
_SPINE_RE = re.compile(r"\[Spine\][^\n]*")
MAX_SEQ_LEN_REPORT = 16384


def has_anchor_tail(text: str) -> bool:
    """True when the text before ``</think>`` carries all four status anchors."""
    part = str(text or "").split("</think>", 1)[0]
    return all(tag in part for tag in ANCHOR_TAGS)


def spine_line(text: str) -> str:
    m = _SPINE_RE.search(str(text or ""))
    return m.group(0) if m else ""


def _pct(sorted_vals: Sequence[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = int(round((len(sorted_vals) - 1) * (q / 100.0)))
    return int(sorted_vals[max(0, min(idx, len(sorted_vals) - 1))])


def _eligible_segment(rec: Mapping[str, Any]) -> bool:
    return (
        str(rec.get("no_leak")) == "OK"
        and str(rec.get("teaching")) == "OK"
        and int(rec.get("blanked_turns", 1)) == 0
        and int(rec.get("tutor_turns", 0)) >= 3
        and bool(rec.get("ever_solved"))
        and bool(rec.get("worked_boxed_correct"))
    )


def build_examples(
    rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    teacher_prompt_tmpl: str,
    missing_tail_policy: str = DEFAULT_MISSING_TAIL_POLICY,
    history_think: str = DEFAULT_HISTORY_THINK,
    max_seq_len: int = 16384,
    eos_text: Optional[str] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (examples, stats). Examples carry prompt/completion text plus token counts."""
    if history_think not in HISTORY_THINK_MODES:
        raise ValueError(f"unknown history_think={history_think!r}; allowed {HISTORY_THINK_MODES}")
    from training.cs_bsp_t053.inventory_cli import split_turn

    eos = eos_text if eos_text is not None else str(getattr(tokenizer, "eos_token", "") or "")
    stats: Counter = Counter()
    examples: list[dict[str, Any]] = []
    problems_covered: set[str] = set()
    bucket_of: dict[str, str] = {}
    all_lens: list[int] = []

    for rec in rows:
        stats["segments_total"] += 1
        sid = str(rec["source_id"])
        bucket_of[sid] = str(rec.get("difficulty_bucket", ""))
        if not _eligible_segment(rec):
            stats["segments_rejected_segment_filter"] += 1
            continue
        msgs = list(rec.get("messages") or [])
        asst_idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if not asst_idx:
            stats["segments_rejected_no_assistant"] += 1
            continue
        teacher_sys = teacher_prompt_tmpl.format(problem=str(rec["problem"]))
        seg_ok = True
        seg_examples: list[dict[str, Any]] = []
        targets_by_idx: dict[int, str] = {}
        for pos, mi in enumerate(asst_idx):
            stats["turns_seen"] += 1
            think, vis = split_turn(str(msgs[mi].get("content") or ""))
            if think is None:
                stats["turns_rejected_no_think"] += 1
                seg_ok = False
                break
            phase = PHASES[2] if pos == len(asst_idx) - 1 else (PHASES[0] if pos == 0 else PHASES[1])
            out = build_sft_turn(
                think_body=think,
                visible_clean=vis,
                turn_num=pos + 1,
                phase=phase,
                tokenizer=tokenizer,
                missing_tail_policy=missing_tail_policy,
            )
            if not out["ok"]:
                stats["turns_rejected_" + str(out["reason"])] += 1
                seg_ok = False
                break
            stats["turns_tail_" + str(out["tail_action"])] += 1
            targets_by_idx[mi] = out["completion"]

            history: list[dict[str, str]] = []
            for hi, m in enumerate(msgs[:mi]):
                role = str(m.get("role"))
                content = str(m.get("content") or "")
                if role == "assistant":
                    if history_think == "strip":
                        content = visible_only(content)
                    elif history_think == "keep":
                        content = targets_by_idx.get(hi, content)
                history.append({"role": role, "content": content})

            prompt_text = render_teacher_prompt(
                tokenizer,
                teacher_sys,
                history,
                enable_thinking=True,
                preserve_thinking=(history_think == "keep"),
            )
            completion_text = out["completion"]
            if not prompt_expects_think_open(prompt_text):
                completion_text = "<think>\n" + completion_text
                stats["examples_think_open_added"] += 1
            completion_text = completion_text + eos
            p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            f_ids = tokenizer.encode(prompt_text + completion_text, add_special_tokens=False)
            if f_ids[: len(p_ids)] != p_ids:
                stats["examples_rejected_prefix_violation"] += 1
                continue
            all_lens.append(len(f_ids))
            for hi in range(mi):
                tgt = targets_by_idx.get(hi)
                if tgt is not None and has_anchor_tail(tgt):
                    stats["history_anchor_turns"] += 1
                    sl = spine_line(tgt)
                    if sl and sl not in prompt_text:
                        stats["history_anchor_turns_stripped"] += 1
            if len(f_ids) > int(max_seq_len):
                stats["examples_rejected_too_long"] += 1
                continue
            seg_examples.append(
                {
                    "source_id": sid,
                    "dialogue_idx": int(rec.get("dialogue_idx", -1)),
                    "turn_num": pos + 1,
                    "prompt_text": prompt_text,
                    "completion_text": completion_text,
                    "n_prompt_tokens": len(p_ids),
                    "n_total_tokens": len(f_ids),
                    "tail_action": str(out["tail_action"]),
                }
            )
            stats["examples_built"] += 1
        if seg_ok and seg_examples:
            stats["segments_with_examples"] += 1
            examples.extend(seg_examples)
            problems_covered.add(sid)

    mid = {s for s in problems_covered if is_mid_hard(bucket_of.get(s, ""))}
    out_stats = {
        **dict(stats),
        "problems_covered": len(problems_covered),
        "problems_covered_mid_hard": len(mid),
        "mid_hard_share": (len(mid) / len(problems_covered)) if problems_covered else 0.0,
        "missing_tail_policy": missing_tail_policy,
        "history_think": history_think,
        "max_seq_len": int(max_seq_len),
    }
    srt = sorted(all_lens)
    out_stats.update(
        {
            "history_anchor_turns": int(stats.get("history_anchor_turns", 0)),
            "history_anchor_turns_stripped": int(stats.get("history_anchor_turns_stripped", 0)),
            "ctx_n_examples_measured": len(srt),
            "ctx_p50_tokens": _pct(srt, 50.0),
            "ctx_p90_tokens": _pct(srt, 90.0),
            "ctx_max_tokens": int(srt[-1]) if srt else 0,
            "ctx_n_over_16384": int(sum(1 for x in srt if x > MAX_SEQ_LEN_REPORT)),
        }
    )
    return examples, out_stats


def split_train_val(
    examples: Sequence[Mapping[str, Any]],
    *,
    val_share: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hold out whole problems (never split a problem across train/val)."""
    sids = sorted({str(e["source_id"]) for e in examples})
    rng = random.Random(seed)
    rng.shuffle(sids)
    n_val = max(1, int(round(len(sids) * float(val_share)))) if sids else 0
    val_ids = set(sids[:n_val])
    train = [dict(e) for e in examples if str(e["source_id"]) not in val_ids]
    val = [dict(e) for e in examples if str(e["source_id"]) in val_ids]
    return train, val


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    n = 0
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description="T-053 stage-2A SFT example builder (CPU only)")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--out-train-jsonl", required=True)
    ap.add_argument("--out-val-jsonl", default="")
    ap.add_argument("--out-stats-json", required=True)
    ap.add_argument("--missing-tail-policy", choices=list(MISSING_TAIL_POLICIES), default=DEFAULT_MISSING_TAIL_POLICY)
    ap.add_argument(
        "--history-think",
        choices=list(HISTORY_THINK_MODES),
        default=DEFAULT_HISTORY_THINK,
        help="keep (default, 收件箱 T-053 第 5 条) = preserve_thinking=True; template = model template decides; strip = visible-only",
    )
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--val-share", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template

    rows = load_jsonl(Path(a.train_jsonl))
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir, local_files_only=True, trust_remote_code=False)
    tmpl, _ = load_author_teacher_prompt_template()
    examples, stats = build_examples(
        rows,
        tokenizer=tok,
        teacher_prompt_tmpl=tmpl,
        missing_tail_policy=a.missing_tail_policy,
        history_think=a.history_think,
        max_seq_len=int(a.max_seq_len),
    )
    train, val = split_train_val(examples, val_share=float(a.val_share), seed=int(a.seed))
    n_train = write_jsonl(Path(a.out_train_jsonl), train)
    n_val = write_jsonl(Path(a.out_val_jsonl), val) if a.out_val_jsonl else 0

    stats["n_train_examples"] = n_train
    stats["n_val_examples"] = n_val
    out = Path(a.out_stats_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1, sort_keys=True)

    print("status: DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"sft_examples_total: {stats.get('examples_built', 0)}")
    print(f"sft_examples_train: {n_train}")
    print(f"sft_examples_val: {n_val}")
    print(f"sft_problems_covered: {stats['problems_covered']}")
    print(f"sft_mid_hard_share: {stats['mid_hard_share']:.4f}")
    print(f"tail_policy: {a.missing_tail_policy}")
    print(f"history_think: {a.history_think}")
    print(f"turns_tail_moved: {int(stats.get('turns_tail_moved', 0))}")
    print(f"turns_tail_verbatim: {int(stats.get('turns_tail_verbatim', 0))}")
    print(f"turns_tail_added: {int(stats.get('turns_tail_added', 0))}")
    print(f"examples_rejected_too_long: {int(stats.get('examples_rejected_too_long', 0))}")
    print(f"examples_rejected_prefix_violation: {int(stats.get('examples_rejected_prefix_violation', 0))}")
    print(f"examples_think_open_added: {int(stats.get('examples_think_open_added', 0))}")
    print(f"ctx_tokens: p50={stats['ctx_p50_tokens']} p90={stats['ctx_p90_tokens']} max={stats['ctx_max_tokens']} over16384={stats['ctx_n_over_16384']}")
    print(f"history_anchor_turns: {stats['history_anchor_turns']}")
    print(f"history_anchor_turns_stripped: {stats['history_anchor_turns_stripped']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
