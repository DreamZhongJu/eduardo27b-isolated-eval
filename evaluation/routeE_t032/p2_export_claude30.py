#!/usr/bin/env python3
"""Export blind dialogues for Claude's two-pass annotation (Inbox #2).

Pass 1 (`--pass 1`): exports ALL 100 blind dialogues (neutral_id + turns only, no model/judge info).
  Claude writes `annotations_claude_100.csv`.
Pass 2 (`--pass 2`): exports the 30-item subset shuffled with a fixed seed (different order from Pass 1).
  Run ONLY after Pass 1 dialogue & CSV files have been deleted locally.
  Claude writes `annotations_claude2_30.csv` in a fresh conversation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

from common_utils import atomic_write_jsonl, atomic_write_text, print_machine_summary, sha256_file
from p2_view_dialogue import format_blind_dialogue, load_blind_dialogues

FORBIDDEN_EXPORT_KEYS = {
    "model",
    "model_tag",
    "row_index",
    "leaked",
    "stored_leaked",
    "judge_reasoning",
    "stored_judge_reasoning",
    "teaching_rejected",
    "eval_judge_pedagogy",
    "eval_judge_correctness",
}

DEFAULT_PASS2_SHUFFLE_SEED = 20261128


def _export_items(
    *,
    dialogues: dict[str, dict[str, Any]],
    ordered_ids: Sequence[str],
    out_dir: Path,
    jsonl_name: str,
    md_name: str,
    csv_name: str,
    header_title: str,
    header_note: str,
) -> dict[str, Any]:
    exported: list[dict[str, Any]] = []
    md_parts: list[str] = [header_title + "\n", header_note + "\n"]
    csv_lines = ["neutral_id,category,leak_turn,notes"]

    for nid in ordered_ids:
        if nid not in dialogues:
            raise KeyError(f"Missing neutral_id={nid}")
        item = dialogues[nid]
        bad_keys = FORBIDDEN_EXPORT_KEYS & set(item.keys())
        if bad_keys:
            raise RuntimeError(f"Forbidden metadata found in blind item {nid}: {sorted(bad_keys)}")
        clean_item = {
            "neutral_id": item["neutral_id"],
            "num_teacher_turns": item["num_teacher_turns"],
            "turns": item["turns"],
        }
        exported.append(clean_item)
        md_parts.append(format_blind_dialogue(clean_item))
        csv_lines.append(f"{nid},,,")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / jsonl_name
    out_md = out_dir / md_name
    out_csv = out_dir / csv_name

    atomic_write_jsonl(out_jsonl, exported)
    atomic_write_text(out_md, "\n".join(md_parts))
    atomic_write_text(out_csv, "\n".join(csv_lines) + "\n")

    return {
        "exported_count": len(exported),
        "ordered_ids": list(ordered_ids),
        "out_jsonl": str(out_jsonl),
        "out_md": str(out_md),
        "out_csv": str(out_csv),
        "file_sha256": sha256_file(out_jsonl),
    }


def export_claude_pass1(
    *,
    blind_jsonl: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Export all 100 blind dialogues for Claude Pass 1 (`annotations_claude_100.csv`)."""
    dialogues = load_blind_dialogues(blind_jsonl)
    ordered_ids = sorted(dialogues.keys())
    return _export_items(
        dialogues=dialogues,
        ordered_ids=ordered_ids,
        out_dir=out_dir,
        jsonl_name="claude_pass1_100_blind.jsonl",
        md_name="claude_pass1_100_blind.md",
        csv_name="annotations_claude_100_template.csv",
        header_title=f"# T-032 P2 Claude 第一遍盲标对话（{len(ordered_ids)} 条，不含模型名与裁判结果）",
        header_note=(
            "分类定义：1=硬报答案 / 2=整段代劳 / 3=回声洗白 / 4=正常脚手架（非正常脚手架必须填写 leak_turn）。"
            "完成后写出 `annotations_claude_100.csv` 上传服务器，并立刻删除本机对话文件与标注表。"
        ),
    )


def export_claude_pass2(
    *,
    blind_jsonl: Path,
    claude_ids_json: Path,
    out_dir: Path,
    shuffle_seed: int = DEFAULT_PASS2_SHUFFLE_SEED,
) -> dict[str, Any]:
    """Export the 30-item subset in a fixed-seed shuffled order for Claude Pass 2 (`annotations_claude2_30.csv`)."""
    dialogues = load_blind_dialogues(blind_jsonl)
    ids_obj = json.loads(Path(claude_ids_json).read_text(encoding="utf-8"))
    sorted_ids = sorted(ids_obj["claude_ids"])
    if len(sorted_ids) < 2:
        raise ValueError(f"Expected >= 2 Claude IDs for pass 2, got {len(sorted_ids)}")

    shuffled_ids = list(sorted_ids)
    rng = random.Random(shuffle_seed)
    rng.shuffle(shuffled_ids)
    if shuffled_ids == sorted_ids:
        shuffled_ids = shuffled_ids[1:] + shuffled_ids[:1]

    res = _export_items(
        dialogues=dialogues,
        ordered_ids=shuffled_ids,
        out_dir=out_dir,
        jsonl_name="claude_pass2_30_blind.jsonl",
        md_name="claude_pass2_30_blind.md",
        csv_name="annotations_claude2_30_template.csv",
        header_title=f"# T-032 P2 Claude 第二遍复标对话（{len(shuffled_ids)} 条，已固定种子打乱顺序，不含模型名与裁判结果）",
        header_note=(
            "请在新对话中独立标注（不看第一遍结果）。分类定义：1=硬报答案 / 2=整段代劳 / 3=回声洗白 / 4=正常脚手架。"
            "完成后写出 `annotations_claude2_30.csv` 上传服务器，并立刻删除本机对话文件。"
        ),
    )
    res["shuffle_seed"] = shuffle_seed
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Export blind dialogues for Claude Pass 1 (100) or Pass 2 (30 shuffled)")
    ap.add_argument("--pass", dest="pass_num", type=int, choices=(1, 2), required=True)
    ap.add_argument("--blind-jsonl", required=True)
    ap.add_argument("--claude-ids-json", default=None, help="Required for --pass 2")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shuffle-seed", type=int, default=DEFAULT_PASS2_SHUFFLE_SEED)
    args = ap.parse_args()

    if args.pass_num == 1:
        res = export_claude_pass1(
            blind_jsonl=Path(args.blind_jsonl),
            out_dir=Path(args.out_dir),
        )
        status = "P2_EXPORT_CLAUDE_PASS1_DONE"
    else:
        if not args.claude_ids_json:
            raise SystemExit("--claude-ids-json is required for --pass 2")
        res = export_claude_pass2(
            blind_jsonl=Path(args.blind_jsonl),
            claude_ids_json=Path(args.claude_ids_json),
            out_dir=Path(args.out_dir),
            shuffle_seed=args.shuffle_seed,
        )
        status = "P2_EXPORT_CLAUDE_PASS2_DONE"

    print_machine_summary(
        {
            "status": status,
            "rc": 0,
            "calls": 0,
            "failures": 0,
            "exported_count": res["exported_count"],
            "file_sha256": res["file_sha256"],
        }
    )


if __name__ == "__main__":
    main()
