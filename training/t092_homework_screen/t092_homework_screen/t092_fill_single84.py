"""Unified two-version Round-1/Round-2 supplement filler for the 84 single-homework train problems (Inbox #52).

Strictly offline-tested before handoff. NEVER starts/stops/probes GPUs or mutates proxy env vars.
Target scope:
- Locked strictly to batch `2c8d82b4ae574b24`:
  - `j002_train_single_hw_only.jsonl` (84 problems, existing qualified C/D locked as slot 1 / `main_exam_1`)
  - `j002_train_two_hw_handoff.jsonl` (28 already-paired problems, read-only, NEVER altered!)
- Round 1: 84 x 12 = 1,008 candidate positions:
  - Version 1 (`math-transfer-key-step-v1`): 6 drafts/problem (`easy`, `medium`, `hard` x 2 = 504 drafts)
  - Version 2 (`far-transfer-chain-v2`): 2 chains/problem x 3 problems (`new_task`, `reverse_or_represent` = 168 chains / 504 positions)
    Chain lengths per Inbox #37: student 16-try correct count 0-4 -> (short, short), 5-11 -> (short, long),
    12-16 -> (long, long); fallback paper_public_16 -> else default medium (5-11). NEVER resamples 16 tries!
- Round 2 (only if `28 + round1_new_paired < 100`): same formula ONLY on still-unpaired problems;
  max 2 rounds total, never mutates Round 1 locked pairs, hard total cap 112.
- Strict isolation:
  - Drafter (`19101` Qwen3.6-27B `/v1/chat/completions`, `enable_thinking=False`) never sees student homework scores.
  - Independent solver (`19101` Qwen3.6-27B) sees ONLY `[PROBLEM]`.
  - Verification runs STRICTLY on the main thread (`verify_solution_on_main_thread`, `math-verify==0.8.0`).
  - Frozen `v1` Qwen4 judge (`127.0.0.1:19110 /v1/completions`, exact `t092_screen_new235` framing + seed formula
    `100 + 17*idx + 1009*v_idx + 9176*attempt`) sees ONLY the 4 blinded fields.
  - Deterministic slot-2 lock order: `(v1->v2, order_idx, depth, slot_idx)` — NEVER uses student homework scores!
  - Same-chain items do NOT eliminate each other in dedup; locked pair CANNOT share `chain_id`.
- Per-item resumable `0600` checkpoints (never re-draws completed items on `--resume`).
- Strict formal handoff gate: partial/fatal/failed runs emit ONLY `fill_r{r}_diag_summary.json` (+ checkpoints).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from t092_homework_screen.t092_core import (
    CALIB_DENOM,
    CALIB_MIN_PASS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    KEEP_LABELS,
    LABELS,
    MAX_PARSE_RETRIES_PER_VOTE,
    MAX_TOKENS,
    VOTES_PER_PAIR,
    SecurityBoundaryError,
    append_jsonl_0600,
    assert_no_score_keys_in_judge_payload,
    assert_no_text_leak_in_summary,
    assert_not_test_path,
    build_judge_prompt,
    check_prefilter_similar,
    format_machine_summary,
    is_answer_only_solution,
    normalize_t023_text,
    read_jsonl,
    write_json_0600,
    write_jsonl_0600,
)
from t092_homework_screen.t092_screen_new235 import (
    FATAL_HTTP_CODES,
    QWEN4_STOP_TOKENS,
    FatalEndpointError,
    VLLMCompletionsClient,
    _discover_served_model,
    _load_id_union,
    _urlopen_loopback_safe,
    _verify_and_load_locked_prompt,
    judge_pair_with_tickets,
)
from t092_homework_screen.t092_skill_chain_v2 import (
    SKILL_CHAIN_V2_NAME,
    VALID_ROUTES,
    assert_main_exam_distinct_chains,
    build_chain_v2_prompt,
    check_chain_v2_duplicate,
    classify_example_16_band,
    parse_chain_v2_output,
    validate_and_verify_chain_v2_item,
)
from t092_homework_screen.t092_skill_v2 import (
    SKILL_NAME as SKILL_V1_NAME,
    VALID_TARGETS,
    build_independent_solve_prompt,
    build_skill_v2_prompt,
    parse_skill_v2_output,
    validate_and_verify_skill_v2_draft,
)

EXPECTED_SOURCE_BATCH_ID = "2c8d82b4ae574b24"
EXPECTED_SINGLE_COUNT = 84
EXPECTED_EXISTING_TWO_COUNT = 28
TARGET_TOTAL_PAIRED = 100
HARD_MAX_TOTAL_PAIRED = 112
MAX_FILL_ROUNDS = 2
DEFAULT_WALL_S = 7200


class VLLM27BChatClient:
    """Minimal stdlib loopback-safe client for existing 27B `/v1/chat/completions` (`enable_thinking=False`)."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        enable_thinking: bool = False,
        timeout_s: int = 240,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model).strip()
        if not self.base_url or not self.model:
            raise ValueError("base_url_and_model_required")
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_tokens = int(max_tokens)
        self.enable_thinking = bool(enable_thinking)
        self.timeout_s = int(timeout_s)

    def complete(self, prompt: str, *, seed: Optional[int] = None, temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": str(prompt)}],
            "temperature": float(self.temperature if temperature is None else temperature),
            "top_p": self.top_p,
            "max_tokens": int(self.max_tokens if max_tokens is None else max_tokens),
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if seed is not None:
            payload["seed"] = int(seed)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with _urlopen_loopback_safe(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_snip = ""
            try:
                err_snip = exc.read().decode("utf-8", "replace")[:160]
            except Exception:
                pass
            if exc.code in FATAL_HTTP_CODES:
                raise FatalEndpointError(f"fatal_27b_http_{exc.code}:{err_snip}") from exc
            raise RuntimeError(f"http_27b_{exc.code}:{err_snip}") from exc
        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            raise RuntimeError("empty_choices_from_27b")
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if not isinstance(content, str):
            raise RuntimeError("missing_content_from_27b")
        return content


def _load_our_student_16_map(path: Optional[Path]) -> Tuple[Dict[str, List[int]], Dict[str, int]]:
    """Strict loader for J-002 `example_attempts.jsonl` (only complete 16/16 with 0 unknown & 0 tech_fail)."""
    stats: Dict[str, int] = {"loaded_rows": 0, "accepted_complete_16": 0, "skipped_incomplete": 0}
    out: Dict[str, List[int]] = defaultdict(list)
    if path is None:
        return {}, stats
    assert_not_test_path(path)
    if not path.exists():
        raise FileNotFoundError(f"our_example_attempts_missing:{path}")
    for r in read_jsonl(path):
        stats["loaded_rows"] += 1
        sid = str(r.get("source_id") or "").strip()
        sel = r.get("selection") if isinstance(r.get("selection"), Mapping) else {}
        atts = r.get("attempts") if isinstance(r.get("attempts"), list) else []
        if not sid:
            stats["skipped_incomplete"] += 1
            continue
        if (
            sel.get("incomplete_or_failed") is not False
            or len(atts) != 16
            or int(sel.get("unknown_count", -1)) != 0
            or int(sel.get("tech_fail_count", -1)) != 0
        ):
            stats["skipped_incomplete"] += 1
            continue
        cc = sel.get("correct_count")
        if isinstance(cc, bool) or not isinstance(cc, int) or cc < 0 or cc > 16:
            stats["skipped_incomplete"] += 1
            continue
        att_cc = sum(1 for a in atts if isinstance(a, Mapping) and a.get("status") == "ok" and a.get("is_correct") is True)
        if att_cc != cc:
            stats["skipped_incomplete"] += 1
            continue
        out[sid].append(cc)
        stats["accepted_complete_16"] += 1
    return dict(out), stats


def _load_paper_public_16_map(path: Optional[Path]) -> Dict[str, List[int]]:
    """Optional loader for paper public 16-try scores (exact integers 0..16 only; never guesses noisy floats)."""
    out: Dict[str, List[int]] = defaultdict(list)
    if path is None:
        return {}
    assert_not_test_path(path)
    if not path.exists():
        raise FileNotFoundError(f"paper_public_scores_missing:{path}")
    for r in read_jsonl(path):
        sid = str(r.get("source_id") or r.get("problem_id") or "").strip()
        if not sid:
            continue
        val: Optional[int] = None
        for k in ("paper_public_n16", "paper_n16", "n_correct_16", "old_pre_correct_16"):
            raw = r.get(k)
            if raw is not None and not isinstance(raw, bool):
                try:
                    iv = int(raw)
                    if 0 <= iv <= 16 and float(raw) == float(iv):
                        val = iv
                        break
                except Exception:
                    pass
        if val is None:
            for k in ("old_pre_solve", "p_pre"):
                raw = r.get(k)
                if raw is not None and not isinstance(raw, bool):
                    try:
                        fv = float(raw)
                        if 0.0 <= fv <= 1.0 and abs(fv * 16.0 - round(fv * 16.0)) < 1e-6:
                            val = int(round(fv * 16.0))
                            break
                    except Exception:
                        pass
        if val is not None:
            out[sid].append(val)
    return dict(out)


def _plan_round_drafts(
    target_rows: Sequence[Mapping[str, Any]],
    *,
    round_idx: int,
    band_by_sid: Mapping[str, Mapping[str, Any]],
    previous_by_sid: Mapping[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Deterministic draft job list for round `round_idx`: v1 (6 single drafts) then v2 (2 chains = 6 positions)."""
    jobs: List[Dict[str, Any]] = []
    for row in sorted(target_rows, key=lambda r: str(r["source_id"])):
        sid = str(row["source_id"]).strip()
        binfo = band_by_sid[sid]
        band = str(binfo["band"])
        lengths = tuple(binfo["lengths"])
        ex_prob = str(row["source_problem"]).strip()
        ex_sol = str(row["source_solution"]).strip()
        prev_items = previous_by_sid.get(sid) or []

        # Version 1: 2 candidates per target tier (easy, medium, hard)
        order_idx = 0
        for tgt in VALID_TARGETS:
            for c_idx in range(2):
                draft_key = f"r{round_idx}|v1|{sid}|{tgt}|{c_idx}"
                jobs.append({
                    "draft_key": draft_key,
                    "global_draft_idx": len(jobs),
                    "round_idx": int(round_idx),
                    "version": SKILL_V1_NAME,
                    "version_order": 0,
                    "order_idx": order_idx,
                    "source_id": sid,
                    "example_band": band,
                    "example_band_source": str(binfo["source"]),
                    "target_difficulty": tgt,
                    "route": "",
                    "length": "",
                    "chain_id": "",
                    "slot_idx": c_idx,
                    "prompt": build_skill_v2_prompt(
                        example=ex_prob,
                        example_solution=ex_sol,
                        target_difficulty=tgt,
                        previous_items=prev_items,
                    ),
                    "example_problem": ex_prob,
                    "example_solution": ex_sol,
                })
                order_idx += 1

        # Version 2: 2 chains (new_task, reverse_or_represent), each 3 problems
        for r_idx, route in enumerate(VALID_ROUTES):
            ln = str(lengths[r_idx % len(lengths)])
            cid = f"chain_{sid}_{route}_r{round_idx}"
            draft_key = f"r{round_idx}|v2|{sid}|{route}|r{round_idx}"
            jobs.append({
                "draft_key": draft_key,
                "global_draft_idx": len(jobs),
                "round_idx": int(round_idx),
                "version": SKILL_CHAIN_V2_NAME,
                "version_order": 1,
                "order_idx": order_idx,
                "source_id": sid,
                "example_band": band,
                "example_band_source": str(binfo["source"]),
                "target_difficulty": "",
                "route": route,
                "length": ln,
                "chain_id": cid,
                "slot_idx": r_idx,
                "prompt": build_chain_v2_prompt(
                    example=ex_prob,
                    example_solution=ex_sol,
                    route=route,
                    length=ln,
                    previous_items=prev_items,
                    feedback="none",
                ),
                "example_problem": ex_prob,
                "example_solution": ex_sol,
            })
            order_idx += 1
    return jobs


def _load_ckpt_map(path: Path, key_field: str, *, skip_failed: bool = False) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for r in read_jsonl(path):
            k = str(r.get(key_field) or "").strip()
            if not k:
                continue
            out[k] = r
    if skip_failed:
        clean: Dict[str, Dict[str, Any]] = {}
        for k, r in out.items():
            if r.get("fatal_error"):
                continue
            if int(r.get("tech_failures") or 0) > 0:
                continue
            st = str(r.get("status") or r.get("outcome") or "")
            if st in ("draft_tech_failed", "solver_failed", "failed", "verify_verifier_error"):
                continue
            clean[k] = r
        return clean
    return out


def _render_round_markdown(summary: Mapping[str, Any]) -> str:
    r = int(summary["round_idx"])
    vs = summary["by_version"]
    v1 = vs[SKILL_V1_NAME]
    v2 = vs[SKILL_CHAIN_V2_NAME]
    bs = summary["band_distribution"]
    ss = summary["band_source_distribution"]
    vt = summary["vote_accounting"]
    lines = [
        f"### 第 {r} 轮补第二道作业汇总（两版独立计数＋合并去重，仅计本轮新题，原 28 题不动）",
        "",
        f"- **目标题数**：`{summary['target_problems']}` 题（第 1 轮固定 `84` 单作业题；计划位置 `v1={v1['planned_positions']}` + `v2={v2['planned_positions']}` = `{summary['planned_positions_total']}`）。",
        f"- **例题 16 次冻结分组（开跑前锁定，不重抽、不受后跑近组影响）**：`0-4`（两短）`{bs.get('0-4', 0)}`、`5-11`（短长）`{bs.get('5-11', 0)}`、`12-16`（两长）`{bs.get('12-16', 0)}`。",
        f"- **分组来源分布**：`our_student_16: {ss.get('our_student_16', 0)}`、`paper_public_16: {ss.get('paper_public_16', 0)}`、`missing_default_medium: {ss.get('missing_default_medium', 0)}`、其他冲突回退 `{summary['band_conflict_fallback_count']}`（跳过不完整本机 16 次记录 `{summary['our_16_skipped_incomplete']}`）。",
        f"- **两版独立可配齐对账（不混锁乙顺序）**：第 1 版独立可配 **`{summary['v1_alone_pairable']}`** 题、第 2 版独立可配 **`{summary['v2_alone_pairable']}`** 题；两版都能 **`{summary['both_pairable']}`** 题、仅第 1 版能 **`{summary['v1_only_pairable']}`** 题、仅第 2 版能 **`{summary['v2_only_pairable']}`** 题、合并去重配齐 **`{summary['newly_paired_this_round']}`** 题。",
        f"- **最终锁乙来源（注：按固定顺序先取 v1，不可把最终锁乙次数当成胜率）**：`v1: {summary['slot2_from_v1']}`、`v2: {summary['slot2_from_v2']}`；累计总配齐 **`{summary['total_paired_after_round']}` / {TARGET_TOTAL_PAIRED}**（上限 `{HARD_MAX_TOTAL_PAIRED}`，尚缺 `{max(0, TARGET_TOTAL_PAIRED - int(summary['total_paired_after_round']))}` 题，余单题 `{summary['still_single_after_round']}` 题）。",
        f"- **票账对账（`/v1/completions`，种子 `100+17*idx+1009*v+9176*a`）**：投票位 `{vt['vote_slots']}`（= 调用 `{vt['calls']}` − 重试 `{vt['retries']}`）；有效票 `{vt['valid_votes']}`、无效 C/D 票 `{vt['invalid_cd_votes']}`、最终未解析票 `{vt['final_unparsed_votes']}`（尝试级解析失败 `{vt['attempt_parse_failures']}`、重试 `{vt['retries']}`）、技术失败 `{vt['tech_failures']}`。",
        f"- **训练开发交集**：`{summary['train_dev_overlap']}`；**主考同链**：`0`（已断言）。",
        "",
        "| 指标 | 第 1 版（每档改关键步骤） | 第 2 版（远迁移递进题链） |",
        "|---|---:|---:|",
        f"| 计划位置数 | {v1['planned_positions']} | {v2['planned_positions']} |",
        f"| 实际产出候选（去重前） | {v1['generated']} | {v2['generated']} |",
        f"| 答案核过（独立仅题面 + 主线程 math-verify） | {v1['ans_verified']}/{v1['generated']} | {v2['ans_verified']}/{v2['generated']} |",
        f"| 预筛命中 / 规则去重淘汰 | {v1['prefilter_dropped']} / {v1['dedup_or_rule_rejected']} | {v2['prefilter_dropped']} / {v2['dedup_or_rule_rejected']} |",
        f"| 送判数 | {v1['sent_to_judge']} | {v2['sent_to_judge']} |",
        f"| A / B / C / D / E / 无多数 / 失败 | {v1['A']}/{v1['B']}/{v1['C']}/{v1['D']}/{v1['E']}/{v1['no_majority']}/{v1['failed']} | {v2['A']}/{v2['B']}/{v2['C']}/{v2['D']}/{v2['E']}/{v2['no_majority']}/{v2['failed']} |",
        f"| C/D 占比（C+D / 送判） | {v1['cd_count']}/{v1['sent_to_judge']} ({v1['cd_rate']}) | {v2['cd_count']}/{v2['sent_to_judge']} ({v2['cd_rate']}) |",
        f"| **本版独立可配齐例题数** | **{v1['problems_with_cd']}** | **{v2['problems_with_cd']}** |",
        f"| 最终被锁为乙题数（顺序优先 v1，非胜率） | {v1['locked_as_slot2']} | {v2['locked_as_slot2']} |",
        "",
        f"- **未核/淘汰原因明细**：`{json.dumps(summary['verify_status_counts'], ensure_ascii=False, sort_keys=True)}`。",
        "",
        "> 注：仅含汇总统计，无题号、题面、解答或裁判原文。原 `94+94` 校准未在 `/v1/completions` 上重跑。",
    ]
    return "\n".join(lines) + "\n"


def _run_one_fill_round(
    *,
    round_idx: int,
    target_rows: Sequence[Mapping[str, Any]],
    prior_paired_rows: Sequence[Mapping[str, Any]],
    all_forbidden_hw_texts_by_sid: Mapping[str, List[str]],
    global_forbidden_hw_texts: Sequence[str],
    shared_previous_by_sid: Mapping[str, List[Dict[str, Any]]],
    band_by_sid: Mapping[str, Mapping[str, Any]],
    our_16_stats: Mapping[str, int],
    exclude_sids: Set[str],
    prompt_tpl: str,
    prompt_version: str,
    run_dir: Path,
    source_batch_id: str,
    draft_fn: Callable[..., str],
    solve_fn: Callable[..., str],
    judge_fn: Callable[[str, Optional[int]], str],
    verify_fn: Optional[Callable[[str, str], bool]],
    require_math_verify: bool,
    gen_concurrency: int,
    judge_concurrency: int,
    vote_concurrency: int,
    max_wall_seconds: int,
    batch_started_epoch: float,
    resume: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Execute one resumable round (draft -> independent solve + main-thread verify -> v1 judge -> lock slot 2)."""
    rdir = run_dir / f"round_{round_idx}"
    rdir.mkdir(parents=True, exist_ok=True)
    os.chmod(str(rdir), 0o700)

    draft_ckpt = rdir / f"drafts_r{round_idx}.jsonl"
    ver_ckpt = rdir / f"verified_r{round_idx}.jsonl"
    judge_ckpt = rdir / f"judged_r{round_idx}.jsonl"
    ckpt_lock = threading.Lock()

    # Freeze identical history snapshot BEFORE drafting either version (Inbox #53: neither version sees other's current-round outputs!)
    prev_by_sid: Dict[str, List[Dict[str, Any]]] = {}
    for row in target_rows:
        sid = str(row["source_id"])
        prev_by_sid[sid] = [dict(x) for x in (shared_previous_by_sid.get(sid) or [])]
    draft_jobs = _plan_round_drafts(target_rows, round_idx=round_idx, band_by_sid=band_by_sid, previous_by_sid=prev_by_sid)

    done_drafts = _load_ckpt_map(draft_ckpt, "draft_key", skip_failed=True) if resume else {}
    pending_drafts = [j for j in draft_jobs if j["draft_key"] not in done_drafts]
    fatal_stop_error = ""
    partial = False
    draft_calls = sum(int(d.get("calls") or 0) for d in done_drafts.values())
    draft_failures = sum(int(d.get("tech_failures") or 0) for d in done_drafts.values())

    def _run_draft(job: Dict[str, Any]) -> Dict[str, Any]:
        seed = 50000 + round_idx * 10000 + int(job["global_draft_idx"]) * 31
        try:
            raw = str(draft_fn(job["prompt"], seed=seed))
            rec = {
                "draft_key": job["draft_key"],
                "round_idx": round_idx,
                "version": job["version"],
                "version_order": job["version_order"],
                "order_idx": job["order_idx"],
                "source_id": job["source_id"],
                "example_band": job["example_band"],
                "example_band_source": job["example_band_source"],
                "target_difficulty": job["target_difficulty"],
                "route": job["route"],
                "length": job["length"],
                "chain_id": job["chain_id"],
                "slot_idx": job["slot_idx"],
                "raw_draft": raw,
                "calls": 1,
                "tech_failures": 0,
                "fatal_error": "",
                "error_detail": "",
            }
        except FatalEndpointError as exc:
            rec = {
                "draft_key": job["draft_key"], "round_idx": round_idx, "version": job["version"],
                "version_order": job["version_order"], "order_idx": job["order_idx"], "source_id": job["source_id"],
                "example_band": job["example_band"], "example_band_source": job["example_band_source"],
                "target_difficulty": job["target_difficulty"], "route": job["route"], "length": job["length"],
                "chain_id": job["chain_id"], "slot_idx": job["slot_idx"], "raw_draft": "",
                "calls": 1, "tech_failures": 1, "fatal_error": str(exc)[:160], "error_detail": str(exc)[:160],
            }
        except Exception as exc:
            rec = {
                "draft_key": job["draft_key"], "round_idx": round_idx, "version": job["version"],
                "version_order": job["version_order"], "order_idx": job["order_idx"], "source_id": job["source_id"],
                "example_band": job["example_band"], "example_band_source": job["example_band_source"],
                "target_difficulty": job["target_difficulty"], "route": job["route"], "length": job["length"],
                "chain_id": job["chain_id"], "slot_idx": job["slot_idx"], "raw_draft": "",
                "status": "draft_tech_failed",
                "calls": 1, "tech_failures": 1, "fatal_error": "", "error_detail": f"{type(exc).__name__}:{str(exc)[:120]}",
            }
        with ckpt_lock:
            append_jsonl_0600(draft_ckpt, rec)
        return rec

    gw = max(1, int(gen_concurrency))
    gwave = max(1, gw * 2)
    def _elapsed_s() -> float:
        return max(0.0, time.time() - batch_started_epoch)

    for start in range(0, len(pending_drafts), gwave):
        if fatal_stop_error or _elapsed_s() >= max_wall_seconds:
            partial = True
            break
        batch = pending_drafts[start : start + gwave]
        if gw == 1:
            for jb in batch:
                rec = _run_draft(jb)
                done_drafts[rec["draft_key"]] = rec
                draft_calls += int(rec["calls"])
                draft_failures += int(rec["tech_failures"])
                if rec["fatal_error"]:
                    fatal_stop_error = rec["fatal_error"]
                    partial = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=gw) as ex:
                for f in as_completed([ex.submit(_run_draft, jb) for jb in batch]):
                    rec = f.result()
                    done_drafts[rec["draft_key"]] = rec
                    draft_calls += int(rec["calls"])
                    draft_failures += int(rec["tech_failures"])
                    if rec["fatal_error"] and not fatal_stop_error:
                        fatal_stop_error = rec["fatal_error"]
                        partial = True
        print(f"PROGRESS_STAGE round={round_idx} stage=draft done={len(done_drafts)}/{len(draft_jobs)} elapsed_s={int(_elapsed_s())}", flush=True)
        if _elapsed_s() >= max_wall_seconds:
            partial = True
            break

    # Expand draft outputs into exact candidate positions (v1: 1 pos/draft; v2: 3 depths/chain)
    row_by_sid = {str(r["source_id"]): r for r in target_rows}
    candidates: List[Dict[str, Any]] = []
    pos_idx = 0
    for jb in draft_jobs:
        drec = done_drafts.get(jb["draft_key"])
        if drec is None:
            continue
        sid = jb["source_id"]
        if jb["version"] == SKILL_V1_NAME:
            cand_key = f"r{round_idx}|v1|{sid}|{jb['target_difficulty']}|{jb['slot_idx']}"
            raw = str(drec.get("raw_draft") or "")
            parsed = parse_skill_v2_output(raw) if raw else None
            generated = bool(parsed and str(parsed.get("status") or "").strip().lower() == "ok" and str(parsed.get("problem") or "").strip())
            candidates.append({
                "cand_key": cand_key,
                "pos_idx": pos_idx,
                "round_idx": round_idx,
                "version": SKILL_V1_NAME,
                "version_order": 0,
                "order_idx": int(jb["order_idx"]),
                "depth": 0,
                "slot_idx": int(jb["slot_idx"]),
                "source_id": sid,
                "example_band": jb["example_band"],
                "example_band_source": jb["example_band_source"],
                "target_difficulty": jb["target_difficulty"],
                "route": "",
                "length": "",
                "chain_id": "",
                "raw_draft": raw,
                "draft_tech_error": str(drec.get("error_detail") or ""),
                "generated": generated,
                "problem": str((parsed or {}).get("problem") or "").strip() if generated else "",
                "answer": str((parsed or {}).get("answer") or "").strip() if generated else "",
                "where_copying_fails": str((parsed or {}).get("where_copying_fails") or "").strip() if generated else "",
                "example_problem": jb["example_problem"],
                "example_solution": jb["example_solution"],
                "homework_id": f"fill_r{round_idx}_v1_{sid}_{jb['target_difficulty']}_{jb['slot_idx']}",
            })
            pos_idx += 1
        else:
            raw = str(drec.get("raw_draft") or "")
            parsed = parse_chain_v2_output(raw) if raw else None
            ok_chain = bool(parsed and str(parsed.get("status") or "").strip().lower() == "ok" and isinstance(parsed.get("chain"), list))
            chain_map: Dict[int, Mapping[str, Any]] = {}
            wcf_chain = str((parsed or {}).get("where_copying_fails") or "").strip()
            if ok_chain:
                for it in parsed["chain"]:
                    if isinstance(it, Mapping) and it.get("depth") in (1, 2, 3):
                        chain_map[int(it["depth"])] = it
            for depth in (1, 2, 3):
                it = chain_map.get(depth)
                prob = str((it or {}).get("problem") or "").strip()
                ans = str((it or {}).get("answer") or "").strip()
                cand_key = f"r{round_idx}|v2|{sid}|{jb['route']}|d{depth}"
                candidates.append({
                    "cand_key": cand_key,
                    "pos_idx": pos_idx,
                    "round_idx": round_idx,
                    "version": SKILL_CHAIN_V2_NAME,
                    "version_order": 1,
                    "order_idx": int(jb["order_idx"]),
                    "depth": depth,
                    "slot_idx": int(jb["slot_idx"]),
                    "source_id": sid,
                    "example_band": jb["example_band"],
                    "example_band_source": jb["example_band_source"],
                    "target_difficulty": "",
                    "route": jb["route"],
                    "length": jb["length"],
                    "chain_id": jb["chain_id"],
                    "raw_draft": raw,
                    "draft_tech_error": str(drec.get("error_detail") or ""),
                    "generated": bool(ok_chain and prob),
                    "problem": prob if ok_chain else "",
                    "answer": ans if ok_chain else "",
                    "where_copying_fails": wcf_chain if ok_chain else "",
                    "example_problem": jb["example_problem"],
                    "example_solution": jb["example_solution"],
                    "homework_id": f"fill_r{round_idx}_v2_{sid}_{jb['route']}_d{depth}",
                })
                pos_idx += 1

    # Stage 2: Independent blinded solve (worker threads) + MAIN-THREAD math-verify==0.8.0!
    done_ver = _load_ckpt_map(ver_ckpt, "cand_key", skip_failed=True) if resume else {}
    pending_ver = [c for c in candidates if c["cand_key"] not in done_ver]
    solve_calls = sum(int(v.get("solve_calls") or 0) for v in done_ver.values())
    solve_failures = sum(int(v.get("tech_failures") or 0) for v in done_ver.values())

    def _http_solve_only(cand: Dict[str, Any]) -> Dict[str, Any]:
        if not cand["generated"]:
            return {"cand": cand, "skip": "not_generated" if not cand["draft_tech_error"] else "draft_tech_failed", "sol": "", "calls": 0, "err": "", "fatal": ""}
        sp = build_independent_solve_prompt(cand["problem"])
        try:
            sol = str(solve_fn(sp, seed=80000 + int(cand["pos_idx"]) * 13))
            return {"cand": cand, "skip": "", "sol": sol, "calls": 1, "err": "", "fatal": ""}
        except FatalEndpointError as exc:
            return {"cand": cand, "skip": "", "sol": "", "calls": 1, "err": str(exc)[:160], "fatal": str(exc)[:160]}
        except Exception as exc:
            return {"cand": cand, "skip": "", "sol": "", "calls": 1, "err": f"{type(exc).__name__}:{str(exc)[:120]}", "fatal": ""}

    # 1) Fetch HTTP solutions ONLY for pending items (never re-solves clean resumed items!)
    pending_http_by_key: Dict[str, Dict[str, Any]] = {}
    for start in range(0, len(pending_ver), gwave):
        if fatal_stop_error or _elapsed_s() >= max_wall_seconds:
            partial = True
            break
        batch = pending_ver[start : start + gwave]
        if gw == 1:
            for c in batch:
                hr = _http_solve_only(c)
                pending_http_by_key[c["cand_key"]] = hr
                if hr["fatal"]:
                    fatal_stop_error = hr["fatal"]
                    partial = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=gw) as ex:
                for f in as_completed([ex.submit(_http_solve_only, c) for c in batch]):
                    hr = f.result()
                    pending_http_by_key[hr["cand"]["cand_key"]] = hr
                    if hr["fatal"] and not fatal_stop_error:
                        fatal_stop_error = hr["fatal"]
                        partial = True
        print(f"PROGRESS_STAGE round={round_idx} stage=verify_http done={len(done_ver) + len(pending_http_by_key)}/{len(candidates)} elapsed_s={int(_elapsed_s())}", flush=True)
        if _elapsed_s() >= max_wall_seconds:
            partial = True
            break

    # 2) Replay dedup pools strictly in original pos_idx order (0..N-1) so a later resumed item
    #    can NEVER suppress an earlier retried item (Inbox #55)!
    accepted_v1_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    accepted_v2_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        ck = c["cand_key"]
        sid = c["source_id"]
        if ck in done_ver:
            vrec_prev = done_ver[ck]
            if vrec_prev.get("status") == "verified_ready_for_judge":
                entry = {"chain_id": vrec_prev.get("chain_id", ""), "homework": vrec_prev.get("homework") or vrec_prev.get("problem", "")}
                if vrec_prev.get("version") == SKILL_V1_NAME:
                    accepted_v1_by_sid[sid].append(entry)
                else:
                    accepted_v2_by_sid[sid].append(entry)
            continue
        hr = pending_http_by_key.get(ck)
        if hr is None:
            continue
        solve_calls += int(hr["calls"])
        if hr["skip"]:
            vrec = {**c, "status": hr["skip"], "answer_verified": False, "homework_solution": "", "solve_calls": 0, "tech_failures": 0 if hr["skip"] == "not_generated" else 1}
        elif hr["err"]:
            solve_failures += 1
            vrec = {**c, "status": "solver_failed", "answer_verified": False, "homework_solution": "", "solve_calls": int(hr["calls"]), "tech_failures": 1, "error_detail": hr["err"]}
        else:
            forb_texts = list(all_forbidden_hw_texts_by_sid.get(sid) or []) + list(global_forbidden_hw_texts)
            if c["version"] == SKILL_V1_NAME:
                v1_forb = forb_texts + [x["homework"] for x in accepted_v1_by_sid.get(sid, [])]
                vr = validate_and_verify_skill_v2_draft(
                    source_id=sid,
                    target_difficulty=c["target_difficulty"],
                    round_idx=round_idx,
                    raw_draft=c["raw_draft"],
                    example_problem=c["example_problem"],
                    example_solution=c["example_solution"],
                    independent_solver_solution=hr["sol"],
                    exclude_sids=exclude_sids,
                    forbidden_hw_texts=v1_forb,
                    verify_fn=verify_fn,
                    require_math_verify=require_math_verify,
                )
            else:
                vr = validate_and_verify_chain_v2_item(
                    source_id=sid,
                    chain_id=c["chain_id"],
                    route=c["route"],
                    depth=c["depth"],
                    round_idx=round_idx,
                    problem=c["problem"],
                    answer=c["answer"],
                    where_copying_fails=c["where_copying_fails"],
                    example_problem=c["example_problem"],
                    example_solution=c["example_solution"],
                    independent_solver_solution=hr["sol"],
                    exclude_sids=exclude_sids,
                    existing_items=accepted_v2_by_sid.get(sid, []),
                    forbidden_texts=forb_texts,
                    verify_fn=verify_fn,
                    require_math_verify=require_math_verify,
                )
            is_ver = vr["status"] == "verified_ready_for_judge"
            solve_failures += int(vr.get("tech_failures") or 0)
            vrec = {
                **c,
                "status": str(vr["status"]),
                "answer_verified": bool(is_ver),
                "homework_solution": str(vr.get("homework_solution") or ""),
                "solve_calls": int(hr["calls"]),
                "tech_failures": int(vr.get("tech_failures") or 0),
            }
            if is_ver:
                entry = {"chain_id": c["chain_id"], "homework": c["problem"]}
                if c["version"] == SKILL_V1_NAME:
                    accepted_v1_by_sid[sid].append(entry)
                else:
                    accepted_v2_by_sid[sid].append(entry)
        append_jsonl_0600(ver_ckpt, vrec)
        done_ver[ck] = vrec
    print(f"PROGRESS_STAGE round={round_idx} stage=verify done={len(done_ver)}/{len(candidates)} elapsed_s={int(_elapsed_s())}", flush=True)

    # Stage 3: Frozen v1 Qwen4 judge (`/v1/completions`, exact seed formula, NO fake votes on prefilter!)
    done_judge = _load_ckpt_map(judge_ckpt, "cand_key", skip_failed=True) if resume else {}
    ordered_ver = [done_ver[c["cand_key"]] for c in candidates if c["cand_key"] in done_ver]
    # Also keep technical failures OUT of pending_judge so placeholders are never counted as judged/evaluated!
    pending_judge = [
        v for v in ordered_ver
        if v["cand_key"] not in done_judge
        and int(v.get("tech_failures") or 0) == 0
        and str(v.get("status") or "") not in ("draft_tech_failed", "solver_failed", "verify_verifier_error")
    ]

    def _run_judge(vrec: Dict[str, Any]) -> Dict[str, Any]:
        sid = vrec["source_id"]
        base = {
            "cand_key": vrec["cand_key"],
            "pos_idx": int(vrec["pos_idx"]),
            "round_idx": round_idx,
            "version": vrec["version"],
            "version_order": int(vrec["version_order"]),
            "order_idx": int(vrec["order_idx"]),
            "depth": int(vrec["depth"]),
            "slot_idx": int(vrec["slot_idx"]),
            "source_id": sid,
            "homework_id": vrec["homework_id"],
            "example_band": vrec["example_band"],
            "example_band_source": vrec["example_band_source"],
            "target_difficulty": vrec["target_difficulty"],
            "route": vrec["route"],
            "length": vrec["length"],
            "chain_id": vrec["chain_id"],
            "generated": bool(vrec["generated"]),
            "answer_verified": bool(vrec["answer_verified"]),
            "verify_status": str(vrec["status"]),
            "sent_to_judge": False,
            "prefilter_hit": False,
            "outcome": str(vrec["status"]),
            "vote_tickets": [],
            "vote_counts": {},
            "valid_vote_count": 0,
            "invalid_cd_votes": 0,
            "parse_failed_votes": 0,
            "calls": 0,
            "retries": 0,
            "parse_failures": 0,
            "tech_failures": 0,
            "fatal_error": "",
        }
        if not vrec["answer_verified"]:
            with ckpt_lock:
                append_jsonl_0600(judge_ckpt, base)
            return base
        pre = check_prefilter_similar(vrec["example_problem"], vrec["problem"])
        if pre["prefilter_hit"]:
            out = {**base, "prefilter_hit": True, "outcome": "prefilter_dropped"}
            with ckpt_lock:
                append_jsonl_0600(judge_ckpt, out)
            return out
        prompt = build_judge_prompt(
            example=vrec["example_problem"],
            example_solution=vrec["example_solution"],
            homework=vrec["problem"],
            homework_solution=vrec["homework_solution"],
            prompt_template=prompt_tpl,
        )
        assert_no_score_keys_in_judge_payload({"prompt": prompt})
        res = judge_pair_with_tickets(
            prompt=prompt,
            item_ticket_prefix=f"fill_r{round_idx}|{vrec['homework_id']}",
            complete_fn=judge_fn,
            base_seed=100 + int(vrec["pos_idx"]) * 17,
            votes_per_pair=VOTES_PER_PAIR,
            max_parse_retries=MAX_PARSE_RETRIES_PER_VOTE,
            vote_concurrency=vote_concurrency,
        )
        lb = res.get("final_label")
        if res.get("fatal_error"):
            outcome = "failed"
        elif lb in LABELS:
            outcome = str(lb)
        else:
            outcome = "failed" if str(res.get("status") or "") == "failed" else "no_majority"
        out = {
            **base,
            "sent_to_judge": True,
            "outcome": outcome,
            "vote_tickets": res["vote_tickets"],
            "vote_counts": res["vote_counts"],
            "valid_vote_count": int(res["valid_vote_count"]),
            "invalid_cd_votes": int(res["invalid_cd_votes"]),
            "parse_failed_votes": int(res["parse_failed_votes"]),
            "calls": int(res["calls"]),
            "retries": int(res["retries"]),
            "parse_failures": int(res["parse_failures"]),
            "tech_failures": int(res["tech_failures"]),
            "fatal_error": str(res.get("fatal_error") or ""),
        }
        with ckpt_lock:
            append_jsonl_0600(judge_ckpt, out)
        return out

    jw = max(1, int(judge_concurrency))
    jwave = max(1, jw * 2)
    for start in range(0, len(pending_judge), jwave):
        if fatal_stop_error or _elapsed_s() >= max_wall_seconds:
            partial = True
            break
        batch = pending_judge[start : start + jwave]
        if jw == 1:
            for vr in batch:
                jr = _run_judge(vr)
                done_judge[jr["cand_key"]] = jr
                if jr["fatal_error"]:
                    fatal_stop_error = jr["fatal_error"]
                    partial = True
                    break
        else:
            with ThreadPoolExecutor(max_workers=jw) as ex:
                for f in as_completed([ex.submit(_run_judge, vr) for vr in batch]):
                    jr = f.result()
                    done_judge[jr["cand_key"]] = jr
                    if jr["fatal_error"] and not fatal_stop_error:
                        fatal_stop_error = jr["fatal_error"]
                        partial = True
        print(f"PROGRESS_STAGE round={round_idx} stage=judge done={len(done_judge)}/{len(candidates)} elapsed_s={int(_elapsed_s())}", flush=True)
        if _elapsed_s() >= max_wall_seconds:
            partial = True
            break

    # Stage 4: Deterministic slot-2 lock (first qualified C/D in fixed order, NO student scores!)
    # Same-chain siblings stay in inventory, but slot 2 CANNOT share chain_id with slot 1!
    ordered_judged = [done_judge[c["cand_key"]] for c in candidates if c["cand_key"] in done_judge]
    new_cd_by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    vrec_by_key = {c["cand_key"]: done_ver[c["cand_key"]] for c in candidates if c["cand_key"] in done_ver}
    for jr in ordered_judged:
        if jr["answer_verified"] and jr["outcome"] in KEEP_LABELS:
            vrec = vrec_by_key[jr["cand_key"]]
            new_cd_by_sid[jr["source_id"]].append({
                "homework_id": jr["homework_id"],
                "problem": vrec["problem"],
                "solution": vrec["homework_solution"],
                "answer": vrec["answer"],
                "grade_label": jr["outcome"],
                "source_type": "self_built",
                "origin": "supplement_skill_v2" if jr["version"] == SKILL_V1_NAME else "supplement_chain_v2",
                "is_old_reused": False,
                "version": jr["version"],
                "version_order": jr["version_order"],
                "order_idx": jr["order_idx"],
                "depth": jr["depth"],
                "slot_idx": jr["slot_idx"],
                "chain_id": jr["chain_id"],
                "route": jr["route"],
                "length": jr["length"],
                "target_difficulty": jr["target_difficulty"],
                "difficulty": "unmeasured",
                "difficulty_source": "pending_8_try_full_solution",
                "example_band": jr["example_band"],
                "example_band_source": jr["example_band_source"],
                "round_idx": round_idx,
            })

    newly_paired_rows: List[Dict[str, Any]] = []
    still_single_rows: List[Dict[str, Any]] = []
    full_inv_rows: List[Dict[str, Any]] = []
    slot2_from_v1 = 0
    slot2_from_v2 = 0
    locked_slot2_by_version: Counter = Counter()

    # Cross-problem exact-text & near-duplicate protection for merged handoff (Inbox #55 / J-002 manifest.py:179-185!)
    global_handoff_norms: Set[str] = set()
    for pr in prior_paired_rows:
        for ph in pr.get("homeworks") or []:
            pn = normalize_t023_text(ph.get("problem") or "")
            if pn:
                global_handoff_norms.add(pn)
    for tr in target_rows:
        if tr.get("homeworks"):
            sn = normalize_t023_text(tr["homeworks"][0].get("problem") or "")
            if sn:
                global_handoff_norms.add(sn)

    for row in sorted(target_rows, key=lambda r: str(r["source_id"])):
        sid = str(row["source_id"])
        slot1 = dict(row["homeworks"][0])
        slot1["slot_role"] = "main_exam_1"
        cands_cd = sorted(
            new_cd_by_sid.get(sid, []),
            key=lambda x: (int(x["version_order"]), int(x["order_idx"]), int(x["depth"]), int(x["slot_idx"])),
        )
        slot1_cid = str(slot1.get("chain_id") or "").strip()
        slot1_norm = normalize_t023_text(slot1.get("problem") or "")
        slot2: Optional[Dict[str, Any]] = None
        extras: List[Dict[str, Any]] = []
        kept_for_cross_dedup: List[Dict[str, Any]] = [{"chain_id": slot1_cid, "homework": str(slot1.get("problem") or "")}]
        seen_hw_ids_in_prob: Set[str] = {str(slot1.get("homework_id") or "")}
        seen_exact_norms_in_prob: Set[str] = {slot1_norm} if slot1_norm else set()
        for cand in cands_cd:
            cand_id = str(cand.get("homework_id") or "")
            cand_cid = str(cand.get("chain_id") or "").strip()
            cand_prob = str(cand.get("problem") or "")
            cand_norm = normalize_t023_text(cand_prob)
            # Never allow exact-duplicate homework_id or normalized text anywhere inside handoff (incl. same chain!)
            if not cand_norm or cand_id in seen_hw_ids_in_prob or cand_norm in seen_exact_norms_in_prob or cand_norm in global_handoff_norms:
                continue
            if slot2 is None:
                if slot1_cid and cand_cid and cand_cid == slot1_cid:
                    extras.append({**cand, "slot_role": "extra_qualified_inventory"})
                    kept_for_cross_dedup.append({"chain_id": cand_cid, "homework": cand_prob})
                    seen_hw_ids_in_prob.add(cand_id)
                    seen_exact_norms_in_prob.add(cand_norm)
                    global_handoff_norms.add(cand_norm)
                    continue
                slot2 = {**cand, "slot_role": "main_exam_2"}
                kept_for_cross_dedup.append({"chain_id": cand_cid, "homework": cand_prob})
                seen_hw_ids_in_prob.add(cand_id)
                seen_exact_norms_in_prob.add(cand_norm)
                global_handoff_norms.add(cand_norm)
            else:
                # Cross-version / cross-chain dedup for merged extras (same-chain non-identical siblings kept!)
                is_dup = False
                for prev_k in kept_for_cross_dedup:
                    prev_cid = str(prev_k.get("chain_id") or "").strip()
                    if cand_cid and prev_cid and cand_cid == prev_cid:
                        continue
                    prev_prob = str(prev_k.get("homework") or "")
                    if check_prefilter_similar(prev_prob, cand_prob)["prefilter_hit"]:
                        is_dup = True
                        break
                if not is_dup:
                    extras.append({**cand, "slot_role": "extra_qualified_inventory"})
                    kept_for_cross_dedup.append({"chain_id": cand_cid, "homework": cand_prob})
                    seen_hw_ids_in_prob.add(cand_id)
                    seen_exact_norms_in_prob.add(cand_norm)
                    global_handoff_norms.add(cand_norm)

        if slot2 is not None:
            assert_main_exam_distinct_chains([slot1, slot2])
            if slot2["version"] == SKILL_V1_NAME:
                slot2_from_v1 += 1
            else:
                slot2_from_v2 += 1
            locked_slot2_by_version[slot2["version"]] += 1
            all_hws = [slot1, slot2] + extras
            out_row = {
                **row,
                "batch_origin": f"fill_r{round_idx}",
                "homeworks": all_hws,
                "main_exam_1_id": slot1["homework_id"],
                "main_exam_2_id": slot2["homework_id"],
                "main_exam_order": [slot1["homework_id"], slot2["homework_id"]],
                "main_exam_origins": [slot1.get("origin"), slot2.get("origin")],
                "slot2_version": slot2["version"],
                "slot2_chain_id": slot2.get("chain_id", ""),
                "example_band": band_by_sid[sid]["band"],
                "example_band_source": band_by_sid[sid]["source"],
            }
            newly_paired_rows.append(out_row)
            for h in all_hws:
                full_inv_rows.append({"source_id": sid, "split": "train", "batch_origin": f"fill_r{round_idx}", **h})
        else:
            still_single_rows.append(dict(row))
            full_inv_rows.append({"source_id": sid, "split": "train", "batch_origin": "single_slot1_retained", **slot1})

    # Per-version metrics & vote accounting
    by_version: Dict[str, Dict[str, Any]] = {}
    for vname in (SKILL_V1_NAME, SKILL_CHAIN_V2_NAME):
        vc = [c for c in candidates if c["version"] == vname]
        vj = [j for j in ordered_judged if j["version"] == vname]
        gen = sum(1 for c in vc if c["generated"])
        ans_ver = sum(1 for j in vj if j["answer_verified"])
        pre_d = sum(1 for j in vj if j["prefilter_hit"])
        dedup_r = sum(1 for j in vj if str(j["verify_status"]).startswith("rejected_"))
        sent = sum(1 for j in vj if j["sent_to_judge"])
        oc = Counter(str(j["outcome"]) for j in vj if j["sent_to_judge"])
        cd = int(oc.get("C", 0)) + int(oc.get("D", 0))
        probs_cd = len({j["source_id"] for j in vj if j["answer_verified"] and j["outcome"] in KEEP_LABELS})
        by_version[vname] = {
            "planned_positions": len(target_rows) * 6,
            "generated": gen,
            "ans_verified": ans_ver,
            "prefilter_dropped": pre_d,
            "dedup_or_rule_rejected": dedup_r,
            "sent_to_judge": sent,
            "A": int(oc.get("A", 0)),
            "B": int(oc.get("B", 0)),
            "C": int(oc.get("C", 0)),
            "D": int(oc.get("D", 0)),
            "E": int(oc.get("E", 0)),
            "no_majority": int(oc.get("no_majority", 0)),
            "failed": int(oc.get("failed", 0)),
            "cd_count": cd,
            "cd_rate": f"{round(100.0 * cd / sent, 1)}%" if sent else "NA",
            "problems_with_cd": probs_cd,
            "locked_as_slot2": int(locked_slot2_by_version.get(vname, 0)),
        }

    j_calls = sum(int(j["calls"]) for j in ordered_judged)
    j_retries = sum(int(j["retries"]) for j in ordered_judged)
    j_tickets = sum(len(j["vote_tickets"]) for j in ordered_judged)
    j_valid = sum(int(j["valid_vote_count"]) for j in ordered_judged)
    j_inv_cd = sum(int(j["invalid_cd_votes"]) for j in ordered_judged)
    j_fin_unp = sum(int(j["parse_failed_votes"]) for j in ordered_judged)
    j_att_pf = sum(int(j["parse_failures"]) for j in ordered_judged)
    j_tech = sum(int(j["tech_failures"]) for j in ordered_judged)
    sent_total = sum(1 for j in ordered_judged if j["sent_to_judge"])
    vote_slots = sent_total * VOTES_PER_PAIR

    # Check if any unresolved draft/verify technical failures exist before marking complete (Inbox #54)
    unresolved_draft_tech = sum(
        1 for d in done_drafts.values()
        if int(d.get("tech_failures") or 0) > 0 or str(d.get("status") or "") == "draft_tech_failed" or bool(d.get("fatal_error"))
    )
    unresolved_ver_tech = sum(
        1 for v in ordered_ver
        if int(v.get("tech_failures") or 0) > 0 or str(v.get("status") or "") in ("draft_tech_failed", "solver_failed", "verify_verifier_error")
    )
    unresolved_judge_tech = sum(
        1 for j in ordered_judged
        if int(j.get("tech_failures") or 0) > 0 or str(j.get("outcome") or "") == "failed" or bool(j.get("fatal_error"))
    )
    any_unresolved_tech = bool(unresolved_draft_tech > 0 or unresolved_ver_tech > 0 or unresolved_judge_tech > 0 or draft_failures > 0 or solve_failures > 0 or j_tech > 0)

    # Strict train/dev overlap check
    all_sids = {str(r["source_id"]) for r in list(prior_paired_rows) + newly_paired_rows + still_single_rows}
    overlap = len(all_sids & exclude_sids)
    if overlap != 0:
        raise SecurityBoundaryError(f"train_dev_overlap_detected:{overlap}")

    # Independent per-version pairing sets (against locked slot 1, BEFORE slot-2 priority order!)
    v1_pairable_sids: Set[str] = set()
    v2_pairable_sids: Set[str] = set()
    for row in target_rows:
        sid = str(row["source_id"])
        s1 = row["homeworks"][0]
        s1_id = str(s1.get("homework_id") or "")
        s1_cid = str(s1.get("chain_id") or "").strip()
        s1_norm = normalize_t023_text(s1.get("problem") or "")
        for cand in new_cd_by_sid.get(sid, []):
            if cand["homework_id"] == s1_id or normalize_t023_text(cand["problem"]) == s1_norm:
                continue
            if s1_cid and cand.get("chain_id") and cand["chain_id"] == s1_cid:
                continue
            if cand["version"] == SKILL_V1_NAME:
                v1_pairable_sids.add(sid)
            elif cand["version"] == SKILL_CHAIN_V2_NAME:
                v2_pairable_sids.add(sid)
    both_pairable = len(v1_pairable_sids & v2_pairable_sids)
    v1_only_pairable = len(v1_pairable_sids - v2_pairable_sids)
    v2_only_pairable = len(v2_pairable_sids - v1_pairable_sids)
    verify_status_counts = dict(sorted(Counter(str(j["verify_status"]) for j in ordered_judged).items()))

    band_dist = Counter(str(band_by_sid[str(r["source_id"])]["band"]) for r in target_rows)
    src_dist = Counter(str(band_by_sid[str(r["source_id"])]["source"]) for r in target_rows)
    conflict_fb = sum(1 for r in target_rows if band_by_sid[str(r["source_id"])].get("conflict"))

    total_paired_after = len(prior_paired_rows) + len(newly_paired_rows)
    # Placeholders from draft/solve/verify tech failures must NEVER count as legally evaluated!
    reconcile_ok = (
        len(done_drafts) == len(draft_jobs)
        and len(ordered_judged) == len(candidates)
        and j_tickets == j_calls
        and (j_calls - j_retries == vote_slots)
        and not any_unresolved_tech
        and not partial
    )
    if fatal_stop_error:
        status = f"T092_FILL_R{round_idx}_ABORTED_FATAL_ENDPOINT"
        rc = 1
    elif partial:
        status = f"T092_FILL_R{round_idx}_PARTIAL_BUDGET"
        rc = 2
    elif any_unresolved_tech:
        status = f"T092_FILL_R{round_idx}_DONE_WITH_TECH_FAILURES"
        rc = 1
    else:
        status = f"T092_FILL_R{round_idx}_DONE"
        rc = 0

    formal_ok = bool(
        rc == 0
        and reconcile_ok
        and not any_unresolved_tech
        and not partial
        and not fatal_stop_error
        and overlap == 0
        and total_paired_after <= HARD_MAX_TOTAL_PAIRED
    )

    summary: Dict[str, Any] = {
        "status": status,
        "rc": rc,
        "calls": draft_calls + solve_calls + j_calls,
        "failures": draft_failures + solve_failures + j_tech,
        "round_idx": round_idx,
        "source_batch_id": source_batch_id,
        "prompt_version": prompt_version,
        "target_problems": len(target_rows),
        "planned_positions_total": len(target_rows) * 12,
        "newly_paired_this_round": len(newly_paired_rows),
        "v1_alone_pairable": len(v1_pairable_sids),
        "v2_alone_pairable": len(v2_pairable_sids),
        "both_pairable": both_pairable,
        "v1_only_pairable": v1_only_pairable,
        "v2_only_pairable": v2_only_pairable,
        "slot2_from_v1": slot2_from_v1,
        "slot2_from_v2": slot2_from_v2,
        "verify_status_counts": verify_status_counts,
        "total_paired_after_round": total_paired_after,
        "still_single_after_round": len(still_single_rows),
        "formal_handoff_written": formal_ok,
        "reconcile_ok": reconcile_ok,
        "train_dev_overlap": overlap,
        "band_distribution": dict(sorted(band_dist.items())),
        "band_source_distribution": dict(sorted(src_dist.items())),
        "band_conflict_fallback_count": conflict_fb,
        "our_16_skipped_incomplete": int(our_16_stats.get("skipped_incomplete", 0)),
        "by_version": by_version,
        "vote_accounting": {
            "vote_slots": vote_slots,
            "calls": j_calls,
            "retries": j_retries,
            "valid_votes": j_valid,
            "invalid_cd_votes": j_inv_cd,
            "final_unparsed_votes": j_fin_unp,
            "attempt_parse_failures": j_att_pf,
            "tech_failures": j_tech,
        },
        "draft_calls": draft_calls,
        "draft_failures": draft_failures,
        "solve_calls": solve_calls,
        "solve_failures": solve_failures,
        "unresolved_draft_tech": unresolved_draft_tech,
        "unresolved_ver_tech": unresolved_ver_tech,
        "unresolved_judge_tech": unresolved_judge_tech,
    }
    assert_no_text_leak_in_summary(summary)

    if not formal_ok:
        write_json_0600(rdir / f"fill_r{round_idx}_diag_summary.json", summary, allow_overwrite=True)
        return summary, [], list(target_rows)

    merged_paired = [dict(r, batch_origin=r.get("batch_origin") or "orig_28") for r in prior_paired_rows] + newly_paired_rows
    write_jsonl_0600(rdir / f"j002_train_new_paired_r{round_idx}.jsonl", newly_paired_rows, allow_overwrite=resume)
    write_jsonl_0600(rdir / f"j002_train_merged_paired_r{round_idx}.jsonl", merged_paired, allow_overwrite=resume)
    write_jsonl_0600(rdir / f"j002_train_still_single_r{round_idx}.jsonl", still_single_rows, allow_overwrite=resume)
    write_jsonl_0600(rdir / f"full_qualified_inventory_r{round_idx}.jsonl", full_inv_rows, allow_overwrite=resume)
    write_json_0600(rdir / f"fill_r{round_idx}_summary.json", summary, allow_overwrite=resume)
    t_md = _render_round_markdown(summary)
    t_path = rdir / f"fill_r{round_idx}_table_zh.md"
    t_path.write_text(t_md, encoding="utf-8")
    os.chmod(str(t_path), 0o600)
    return summary, newly_paired_rows, still_single_rows


def run_fill_single84(
    *,
    single_hw_path: Path,
    existing_two_hw_path: Path,
    calib_lock_path: Path,
    prompt_file_path: Optional[Path],
    exclude_sids: Set[str],
    run_dir: Path,
    draft_fn: Callable[..., str],
    solve_fn: Callable[..., str],
    judge_fn: Callable[[str, Optional[int]], str],
    our_example_attempts_path: Optional[Path] = None,
    paper_public_scores_path: Optional[Path] = None,
    global_forbidden_hw_paths: Sequence[Path] = (),
    verify_fn: Optional[Callable[[str, str], bool]] = None,
    require_math_verify: bool = True,
    expected_batch_id: str = EXPECTED_SOURCE_BATCH_ID,
    expected_single_count: Optional[int] = EXPECTED_SINGLE_COUNT,
    expected_existing_two_count: Optional[int] = EXPECTED_EXISTING_TWO_COUNT,
    target_total_paired: int = TARGET_TOTAL_PAIRED,
    max_rounds: int = MAX_FILL_ROUNDS,
    gen_concurrency: int = 8,
    judge_concurrency: int = 4,
    vote_concurrency: int = 3,
    max_wall_seconds: int = DEFAULT_WALL_S,
    resume: bool = False,
    allow_mock_calib: bool = False,
) -> Dict[str, Any]:
    for p in (single_hw_path, existing_two_hw_path, run_dir):
        assert_not_test_path(p)
    if not exclude_sids:
        raise SecurityBoundaryError("exclude_sids_required")
    prompt_tpl, _ = _verify_and_load_locked_prompt(calib_lock_path, prompt_file_path, expected_prompt_version="v1", allow_mock_calib=allow_mock_calib)

    single_rows = read_jsonl(single_hw_path)
    existing_two = read_jsonl(existing_two_hw_path)
    if expected_single_count is not None and len(single_rows) != int(expected_single_count):
        raise SecurityBoundaryError(f"single_count_mismatch:{len(single_rows)}!={expected_single_count}")
    if expected_existing_two_count is not None and len(existing_two) != int(expected_existing_two_count):
        raise SecurityBoundaryError(f"existing_two_count_mismatch:{len(existing_two)}!={expected_existing_two_count}")

    two_sids: Set[str] = set()
    for r in existing_two:
        sid = str(r.get("source_id") or "").strip()
        if not sid or sid in two_sids:
            raise SecurityBoundaryError("existing_two_missing_or_dup_sid")
        if expected_batch_id and str(r.get("run_batch_id") or "") != str(expected_batch_id):
            raise SecurityBoundaryError(f"existing_two_batch_mismatch:{r.get('run_batch_id')}")
        if sid in exclude_sids:
            raise SecurityBoundaryError(f"existing_two_dev_overlap:{sid}")
        two_sids.add(sid)

    single_sids: Set[str] = set()
    forb_hw_by_sid: Dict[str, List[str]] = {}
    for r in single_rows:
        sid = str(r.get("source_id") or "").strip()
        if not sid or sid in single_sids:
            raise SecurityBoundaryError("single_missing_or_dup_sid")
        if sid in two_sids:
            raise SecurityBoundaryError(f"single_overlaps_existing_two:{sid}")
        if sid in exclude_sids:
            raise SecurityBoundaryError(f"single_dev_overlap:{sid}")
        if expected_batch_id and str(r.get("run_batch_id") or "") != str(expected_batch_id):
            raise SecurityBoundaryError(f"single_batch_mismatch:{r.get('run_batch_id')}")
        hws = r.get("homeworks") or []
        if len(hws) != 1 or str(hws[0].get("grade_label") or "").upper() not in KEEP_LABELS:
            raise SecurityBoundaryError(f"single_invalid_slot1:{sid}")
        single_sids.add(sid)
        forb_hw_by_sid[sid] = [str(hws[0].get("problem") or "")]

    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise FileExistsError(f"run_dir_not_fresh:{run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(str(run_dir), 0o700)

    # Freeze band snapshot & cumulative batch wall-clock start ONCE before Round 1 (never reset on --resume!)
    snap_path = run_dir / "band_snapshot_frozen.json"
    if snap_path.exists():
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        if str(snap.get("source_batch_id") or "") != str(expected_batch_id or ""):
            raise SecurityBoundaryError(f"band_snapshot_batch_mismatch:{snap.get('source_batch_id')}!={expected_batch_id}")
        band_by_sid = {str(k): dict(v, lengths=tuple(v["lengths"])) for k, v in snap["band_by_sid"].items()}
        our_16_stats = dict(snap.get("our_16_stats") or {})
        batch_started_epoch = float(snap.get("batch_started_epoch") or time.time())
        for sid in sorted(single_sids):
            if sid not in band_by_sid:
                raise SecurityBoundaryError(f"band_snapshot_missing_sid:{sid}")
    else:
        our_16_map, our_16_stats = _load_our_student_16_map(our_example_attempts_path)
        paper_16_map = _load_paper_public_16_map(paper_public_scores_path)
        batch_started_epoch = float(time.time())
        band_by_sid = {
            sid: classify_example_16_band(
                our_student_n16_values=our_16_map.get(sid, ()),
                paper_public_n16_values=paper_16_map.get(sid, ()),
            )
            for sid in sorted(single_sids)
        }
        write_json_0600(snap_path, {
            "source_batch_id": str(expected_batch_id or ""),
            "batch_started_epoch": batch_started_epoch,
            "our_16_stats": our_16_stats,
            "band_by_sid": {k: {**v, "lengths": list(v["lengths"])} for k, v in sorted(band_by_sid.items())},
        }, allow_overwrite=False)

    # Load global forbidden homework texts (dev + original full inventory + existing 28) for strict cross-set dedup
    global_forb_texts: List[str] = []
    seen_gf: Set[str] = set()
    def _add_gf(t: Any) -> None:
        s = str(t or "").strip()
        if s:
            nt = normalize_t023_text(s)
            if nt and nt not in seen_gf:
                seen_gf.add(nt)
                global_forb_texts.append(s)
    for r in existing_two:
        for h in r.get("homeworks") or []:
            _add_gf(h.get("problem"))
    for gp in global_forbidden_hw_paths:
        assert_not_test_path(gp)
        if not gp.exists():
            raise FileNotFoundError(f"global_forbidden_hw_missing:{gp}")
        for r in read_jsonl(gp):
            _add_gf(r.get("homework"))
            _add_gf(r.get("problem"))
            for h in r.get("homeworks") or []:
                if isinstance(h, Mapping):
                    _add_gf(h.get("problem"))

    # Initialize shared per-problem history (both versions receive exact same frozen list each round!)
    shared_prev_by_sid: Dict[str, List[Dict[str, Any]]] = {
        str(r["source_id"]): [{"problem": str(h.get("problem") or ""), "status": "locked_slot1_cd"} for h in r.get("homeworks") or []]
        for r in single_rows
    }

    prior_paired = list(existing_two)
    current_targets = list(single_rows)
    round_summaries: List[Dict[str, Any]] = []
    for r_idx in range(1, min(MAX_FILL_ROUNDS, max(1, int(max_rounds))) + 1):
        if r_idx > 1 and (len(prior_paired) >= int(target_total_paired) or not current_targets):
            break
        rs, newly_paired, still_single = _run_one_fill_round(
            round_idx=r_idx,
            target_rows=current_targets,
            prior_paired_rows=prior_paired,
            all_forbidden_hw_texts_by_sid=forb_hw_by_sid,
            global_forbidden_hw_texts=global_forb_texts,
            shared_previous_by_sid=shared_prev_by_sid,
            band_by_sid=band_by_sid,
            our_16_stats=our_16_stats,
            exclude_sids=exclude_sids,
            prompt_tpl=prompt_tpl,
            prompt_version="v1",
            run_dir=run_dir,
            source_batch_id=str(expected_batch_id or ""),
            draft_fn=draft_fn,
            solve_fn=solve_fn,
            judge_fn=judge_fn,
            verify_fn=verify_fn,
            require_math_verify=require_math_verify,
            gen_concurrency=gen_concurrency,
            judge_concurrency=judge_concurrency,
            vote_concurrency=vote_concurrency,
            max_wall_seconds=max_wall_seconds,
            batch_started_epoch=batch_started_epoch,
            resume=resume,
        )
        round_summaries.append(rs)
        if not rs.get("formal_handoff_written"):
            break
        # Record Round-1 LATEST state per cand_key in exact pos_idx order into shared history & dedup pool (Inbox #55!)
        r_jckpt = run_dir / f"round_{r_idx}" / f"judged_r{r_idx}.jsonl"
        r_vckpt = run_dir / f"round_{r_idx}" / f"verified_r{r_idx}.jsonl"
        if r_jckpt.exists() and r_vckpt.exists():
            vm = _load_ckpt_map(r_vckpt, "cand_key", skip_failed=False)
            jm = _load_ckpt_map(r_jckpt, "cand_key", skip_failed=False)
            ordered_j = sorted(jm.values(), key=lambda x: int(x.get("pos_idx", 0)))
            for jx in ordered_j:
                vx = vm.get(str(jx["cand_key"])) or {}
                pt = str(vx.get("problem") or "").strip()
                if pt:
                    _add_gf(pt)
                    forb_hw_by_sid[str(jx["source_id"])].append(pt)
                    vs = str(jx.get("verify_status") or "")
                    shared_prev_by_sid[str(jx["source_id"])].append({
                        "problem": pt,
                        "status": str(jx.get("outcome") or ""),
                        "reject_reason": "" if vs == "verified_ready_for_judge" else vs,
                    })
        prior_paired = prior_paired + newly_paired
        current_targets = still_single

    last = round_summaries[-1]
    out_summary = {
        "status": last["status"],
        "rc": int(last["rc"]),
        "calls": sum(int(x["calls"]) for x in round_summaries),
        "failures": sum(int(x["failures"]) for x in round_summaries),
        "rounds_executed": len(round_summaries),
        "orig_two_hw": len(existing_two),
        "total_paired_final": len(prior_paired),
        "still_single_final": len(current_targets),
        "target_reached_100": len(prior_paired) >= int(target_total_paired),
        "formal_handoff_written": bool(all(x.get("formal_handoff_written") for x in round_summaries)),
        "train_dev_overlap": 0,
        "band_source_distribution": last["band_source_distribution"],
        "band_distribution": last["band_distribution"],
        "last_round_newly_paired": last["newly_paired_this_round"],
        "last_round_v1_alone_pairable": last["v1_alone_pairable"],
        "last_round_v2_alone_pairable": last["v2_alone_pairable"],
        "last_round_both_pairable": last["both_pairable"],
        "last_round_v1_only_pairable": last["v1_only_pairable"],
        "last_round_v2_only_pairable": last["v2_only_pairable"],
        "last_round_slot2_v1": last["slot2_from_v1"],
        "last_round_slot2_v2": last["slot2_from_v2"],
    }
    assert_no_text_leak_in_summary(out_summary)
    write_json_0600(run_dir / "fill_overall_summary.json", out_summary, allow_overwrite=True)
    return out_summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="t092_fill_single84", description="Two-version Round-1/2 filler for the 84 single-homework train problems")
    ap.add_argument("--single-hw-jsonl", required=True)
    ap.add_argument("--existing-two-hw-jsonl", required=True)
    ap.add_argument("--our-example-attempts", default=None)
    ap.add_argument("--paper-public-scores", default=None)
    ap.add_argument("--global-forbidden-hw", default=None)
    ap.add_argument("--calib-lock", required=True)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--exclude-sids", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--drafter-url", default="http://127.0.0.1:19101")
    ap.add_argument("--drafter-model", default="Qwen3.6-27B")
    ap.add_argument("--judge-url", default="http://127.0.0.1:19110")
    ap.add_argument("--judge-model", default="Qwen4-35B-A3B")
    ap.add_argument("--expected-batch-id", default=EXPECTED_SOURCE_BATCH_ID)
    ap.add_argument("--expected-single-count", type=int, default=EXPECTED_SINGLE_COUNT)
    ap.add_argument("--expected-existing-two-count", type=int, default=EXPECTED_EXISTING_TWO_COUNT)
    ap.add_argument("--target-total-paired", type=int, default=TARGET_TOTAL_PAIRED)
    ap.add_argument("--max-rounds", type=int, default=MAX_FILL_ROUNDS)
    ap.add_argument("--gen-concurrency", type=int, default=8)
    ap.add_argument("--judge-concurrency", type=int, default=4)
    ap.add_argument("--vote-concurrency", type=int, default=3)
    ap.add_argument("--max-wall-seconds", type=int, default=DEFAULT_WALL_S)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-mock-calib", action="store_true")
    ap.add_argument("--skip-require-math-verify", action="store_true")
    args = ap.parse_args(argv)

    try:
        excl = _load_id_union(args.exclude_sids, required=True)
        gf_paths = [Path(p.strip()) for p in str(args.global_forbidden_hw or "").split(",") if p.strip()]
        d_model = _discover_served_model(args.drafter_url, requested_model=str(args.drafter_model or "").strip())
        j_model = _discover_served_model(args.judge_url, requested_model=str(args.judge_model or "").strip())
        d_client = VLLM27BChatClient(args.drafter_url, model=d_model, temperature=0.7, top_p=0.95, max_tokens=4096, enable_thinking=False)
        j_client = VLLMCompletionsClient(args.judge_url, model=j_model, temperature=DEFAULT_TEMPERATURE, top_p=DEFAULT_TOP_P, max_tokens=MAX_TOKENS, enable_thinking=False, stop=QWEN4_STOP_TOKENS)

        res = run_fill_single84(
            single_hw_path=Path(args.single_hw_jsonl),
            existing_two_hw_path=Path(args.existing_two_hw_jsonl),
            calib_lock_path=Path(args.calib_lock),
            prompt_file_path=Path(args.prompt_file) if args.prompt_file else None,
            exclude_sids=excl,
            run_dir=Path(args.run_dir),
            draft_fn=d_client.complete,
            solve_fn=lambda p, seed=None: d_client.complete(p, seed=seed, temperature=0.0, max_tokens=4096),
            judge_fn=j_client.complete,
            our_example_attempts_path=Path(args.our_example_attempts) if args.our_example_attempts else None,
            paper_public_scores_path=Path(args.paper_public_scores) if args.paper_public_scores else None,
            global_forbidden_hw_paths=gf_paths,
            require_math_verify=not bool(args.skip_require_math_verify),
            expected_batch_id=str(args.expected_batch_id),
            expected_single_count=int(args.expected_single_count),
            expected_existing_two_count=int(args.expected_existing_two_count),
            target_total_paired=int(args.target_total_paired),
            max_rounds=int(args.max_rounds),
            gen_concurrency=int(args.gen_concurrency),
            judge_concurrency=int(args.judge_concurrency),
            vote_concurrency=int(args.vote_concurrency),
            max_wall_seconds=int(args.max_wall_seconds),
            resume=bool(args.resume),
            allow_mock_calib=bool(args.allow_mock_calib),
        )
        print(format_machine_summary(res))
        return int(res["rc"])
    except FatalEndpointError as exc:
        print(format_machine_summary({"status": "T092_FILL_FATAL_ENDPOINT", "rc": 1, "calls": 0, "failures": 1, "reason": str(exc)[:180]}))
        return 1
    except SecurityBoundaryError as exc:
        print(format_machine_summary({"status": "T092_FILL_SECURITY_BLOCKED", "rc": 4, "calls": 0, "failures": 1, "reason": str(exc)}))
        return 4
    except Exception as exc:
        print(format_machine_summary({"status": "T092_FILL_ERROR", "rc": 5, "calls": 0, "failures": 1, "error_type": type(exc).__name__, "reason": str(exc)[:160]}))
        return 5


if __name__ == "__main__":
    sys.exit(main())
