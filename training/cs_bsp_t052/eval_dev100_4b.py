"""Stage 3B: Dev-100 100% Fair 3-Model Head-to-Head Evaluator (CS-BSP-4B vs Repro-A vs Route A-2), kit-v8.

Dual-review Fairness Redline 3a + Inbox #2 Protocol Parity:
  - CS-BSP-4B, Repro-A (T-017 step_100), and Route A-2 (T-035 step_100) MUST share:
      * Verbatim 21-line author ``teacher_prompt.txt`` (ZERO <cs_bsp_protocol>, ZERO <cs_bsp_memory>)
      * Verbatim official author ``student_prompt.txt`` & ``STUDENT_OPENING_TEMPLATE``
      * Exact T-051 rollout loop (``rollout_t051_dialogue``): Turn 0 opening -> Tutor Turn 1 speaks first,
        ``min_teacher_turns_before_eoc=3``, ``eoc_in_visible`` check only
      * ``enable_thinking=True``, identical per-turn ``max_tokens=2048``, ``max_dialogue_tokens=16384``,
        ``max_user_turns=10``, ``temperature=0.6``, ``top_p=0.95``
      * Identical author ``omit_teacher_turns=True`` student posttest with T-039 ``n=8`` x 2 batching
      * Identical local Qwen4 judge (``n=3`` batching) & reused T-051 ``pretest_ckpt.jsonl``
  - Runtime assertion verifies ONLY ``arm_id`` / ``display_name`` / ``model_path`` / endpoint identity differ.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

from training.cs_bsp_t051.dataset_and_pretest import (
    classify_dev_hard46,
    classify_pretest_tier,
    load_source_pretest_map,
    load_t023_variant_meta_map,
)
from training.cs_bsp_t051.prompts_and_protocol import (
    T051ConditionSpec,
    assert_no_forbidden_test_paths,
    parse_cs_bsp_thinking_tags,
    split_teacher_thinking_and_visible,
)
from training.cs_bsp_t051.qwen4_judges import (
    Qwen4HybridGrader,
    load_verified_author_gate_prompts,
)
from training.cs_bsp_t051.runner import rollout_t051_dialogue
from training.cs_bsp_t052.batch_n_clients import (
    Qwen4BatchedGateJudge,
    evaluate_student_variants_batched,
    load_author_student_prompt_template,
    to_visible_judge_messages,
)
from training.cs_bsp_t052.think_causal_normalizer import load_author_teacher_prompt_template
from training.headroom_test.headroom_runner import load_val_problems
from training.routeA_reward.stage2_dev_sim import STUDENT_OPENING_TEMPLATE
from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET
from training.t049_test_sw.pretest import load_pretest_ckpt


@dataclass(frozen=True)
class Fair4BEvalArmSpec:
    arm_id: str
    display_name: str
    model_path: str
    api_base: str
    served_model_name: str
    system_prompt_template: str
    system_prompt_sha256: str
    student_prompt_template: str
    student_prompt_sha256: str
    student_opening_template: str = STUDENT_OPENING_TEMPLATE
    enable_thinking: bool = True
    max_tokens: int = 2048
    max_dialogue_tokens: int = 16384
    max_user_turns: int = 10
    min_teacher_turns_before_eoc: int = 3
    temperature: float = 0.6
    top_p: float = 0.95
    omit_teacher_turns: bool = True
    student_posttest_k: int = 16
    student_posttest_chunk_n: int = 8
    gate_num_votes: int = 3
    gate_batch_n: bool = True

    def to_t051_condition_spec(self) -> T051ConditionSpec:
        return T051ConditionSpec(
            condition_id=self.arm_id,
            display_name=self.display_name,
            enable_thinking=self.enable_thinking,
            assume_thinking=True,
            max_tokens_turn1=self.max_tokens,
            max_tokens_turn2plus=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            max_user_turns=self.max_user_turns,
            min_teacher_turns_before_eoc=self.min_teacher_turns_before_eoc,
            vllm_max_model_len=self.max_dialogue_tokens,
            strip_history_think=True,
            use_cs_bsp_memory=False,
        )


def build_fair_4b_eval_specs(
    *,
    cs_bsp_model: str,
    repro_a_model: str,
    route_a2_model: str,
    cs_bsp_api_base: str = "",
    repro_a_api_base: str = "",
    route_a2_api_base: str = "",
) -> dict[str, Fair4BEvalArmSpec]:
    """Construct the 3 4B evaluation arm specs and assert 100% config & T-051 protocol parity."""
    tmpl, sha = load_author_teacher_prompt_template()
    stu_tmpl, stu_sha = load_author_student_prompt_template()
    specs = {
        "cs_bsp_4b": Fair4BEvalArmSpec(
            arm_id="cs_bsp_4b",
            display_name="CS-BSP-4B",
            model_path=str(cs_bsp_model),
            api_base=str(cs_bsp_api_base),
            served_model_name="cs-bsp-4b",
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
        "repro_a": Fair4BEvalArmSpec(
            arm_id="repro_a",
            display_name="复现-A (4B)",
            model_path=str(repro_a_model),
            api_base=str(repro_a_api_base),
            served_model_name="repro-a-4b",
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
        "route_a2": Fair4BEvalArmSpec(
            arm_id="route_a2",
            display_name="路线 A-2 (4B)",
            model_path=str(route_a2_model),
            api_base=str(route_a2_api_base),
            served_model_name="route-a2-4b",
            system_prompt_template=tmpl,
            system_prompt_sha256=sha,
            student_prompt_template=stu_tmpl,
            student_prompt_sha256=stu_sha,
        ),
    }
    assert_fair_4b_specs_parity(specs)
    return specs


def assert_fair_4b_specs_parity(specs: Mapping[str, Fair4BEvalArmSpec]) -> None:
    """Hard-assert that all 3 4B specs are byte-identical in every field except model identity."""
    required = ("cs_bsp_4b", "repro_a", "route_a2")
    for k in required:
        if k not in specs:
            raise AssertionError(f"Missing required 4B arm spec: {k}")

    ignore_fields = {"arm_id", "display_name", "model_path", "api_base", "served_model_name"}
    ref = {k: v for k, v in asdict(specs["repro_a"]).items() if k not in ignore_fields}

    for k in ("cs_bsp_4b", "route_a2"):
        cur = {fk: fv for fk, fv in asdict(specs[k]).items() if fk not in ignore_fields}
        if cur != ref:
            raise AssertionError(f"Fairness parity violation between repro_a and {k}: {cur} != {ref}")

    if ref["max_tokens"] != 2048:
        raise AssertionError(f"Fairness redline requires max_tokens=2048, got {ref['max_tokens']}")
    if ref["min_teacher_turns_before_eoc"] != 3:
        raise AssertionError(
            f"T-051 protocol parity requires min_teacher_turns_before_eoc=3, got {ref['min_teacher_turns_before_eoc']}"
        )
    if ref["student_opening_template"] != STUDENT_OPENING_TEMPLATE:
        raise AssertionError("student_opening_template must match T-051 STUDENT_OPENING_TEMPLATE byte-for-byte")
    if not ref["enable_thinking"]:
        raise AssertionError("Fairness redline requires enable_thinking=True")
    if not ref["omit_teacher_turns"]:
        raise AssertionError("Fairness redline requires omit_teacher_turns=True")
    for forbidden in ("<cs_bsp_protocol>", "<cs_bsp_memory>"):
        if forbidden in str(ref["system_prompt_template"]):
            raise AssertionError(f"Forbidden tag {forbidden} in 4B evaluation system prompt")


def render_4b_eval_system_prompt(spec: Fair4BEvalArmSpec, problem: str) -> str:
    return spec.system_prompt_template.format(problem=problem)


async def rollout_pure_4b_dialogue(
    *,
    spec: Fair4BEvalArmSpec,
    tutor_client: Any,
    student_client: Any,
    student_model: str,
    problem: str,
    gold_answer: str,
    grader: Qwen4HybridGrader,
    tutor_semaphore: Optional[asyncio.Semaphore] = None,
    student_semaphore: Optional[asyncio.Semaphore] = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Run one pure-prompt 4B tutor <-> 8B student dialogue using exact ``rollout_t051_dialogue``.

    CRITICAL ANTI-LEAKAGE: ``gold_answer`` is NEVER passed into ``rollout_t051_dialogue``.
    """
    teacher_sys = render_4b_eval_system_prompt(spec, problem)
    student_sys = spec.student_prompt_template.format(problem=problem)
    cond_spec = spec.to_t051_condition_spec()

    roll = await rollout_t051_dialogue(
        spec=cond_spec,
        problem=problem,
        teacher_sys=teacher_sys,
        student_sys=student_sys,
        tutor_client=tutor_client,
        tutor_model=spec.served_model_name,
        student_client=student_client,
        student_model=student_model,
        tutor_semaphore=tutor_semaphore,
        student_semaphore=student_semaphore,
        tokenizer=tokenizer,
    )

    transcript = list(roll["transcript"])
    tutor_turns = int(roll["teacher_turns"])
    student_turns = int(roll["student_turns"])
    calls = tutor_turns + student_turns
    failures = int(bool(roll["tutor_failed"])) + int(bool(roll["student_interaction_failed"]))

    blanked_turns = 0
    phase_parsed_turns = 0
    turn1_think_chars = 0
    turn2plus_think_chars: list[int] = []
    t_idx = 0
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        sp = split_teacher_thinking_and_visible(str(m.get("content") or ""), assume_thinking=True)
        think_txt = str(sp["thinking"])
        if t_idx == 0:
            turn1_think_chars = len(think_txt)
        else:
            turn2plus_think_chars.append(len(think_txt))
        t_idx += 1
        if bool(sp["blanked"]):
            blanked_turns += 1
        tags = parse_cs_bsp_thinking_tags(think_txt)
        if tags.get("phase_parsed"):
            phase_parsed_turns += 1

    # Grade generated student turns (skip Turn 0 opening) strictly offline
    gen_user_turns = [str(m.get("content") or "") for m in transcript if m.get("role") == "user"][1:]
    ever_solved = False
    worked_boxed_correct = False
    for s_text in gen_user_turns:
        g = await grader.grade(problem, gold_answer, s_text)
        if bool(getattr(g, "llm_called", False)):
            calls += 1
        if bool(getattr(g, "technical_failure", False)):
            failures += 1
        if bool(getattr(g, "correct", False)):
            ever_solved = True
            if "\\boxed{" in s_text:
                worked_boxed_correct = True

    hit_10 = (student_turns >= spec.max_user_turns) and (not bool(roll["eoc_used"]))

    return {
        "arm_id": spec.arm_id,
        "messages": transcript,
        "tutor_turns": tutor_turns,
        "student_turns": student_turns,
        "blanked_turns": blanked_turns,
        "phase_parsed_turns": phase_parsed_turns,
        "turn1_think_chars": turn1_think_chars,
        "turn2plus_think_chars": turn2plus_think_chars,
        "eoc_used": bool(roll["eoc_used"]),
        "ever_solved": ever_solved,
        "worked_boxed_correct": worked_boxed_correct,
        "hit_10": hit_10,
        "calls": calls,
        "failures": failures,
    }


def _compute_gw_from_variants(
    post_variants: Sequence[Mapping[str, Any]],
    pretest_map: Mapping[str, Mapping[str, Any]],
    source_id: str,
) -> dict[str, Any]:
    """Compute self-built G (unweighted gain) and W (difficulty-weighted gain)."""
    gains: list[float] = []
    w_num = 0.0
    w_den = 0.0
    by_tier: dict[str, list[float]] = {"easy": [], "moderate": [], "hard": []}

    for v in post_variants:
        vid = str(v["variant_id"])
        p_post = float(v["post_rate"])
        pre_rec = pretest_map.get(f"{source_id}::{vid}") or pretest_map.get(vid)
        if pre_rec is not None and pre_rec.get("p_pre") is not None:
            p_pre = float(pre_rec["p_pre"])
        elif v.get("p_pre") is not None:
            p_pre = float(v["p_pre"])
        else:
            continue
        g = p_post - p_pre
        gains.append(g)
        w = max(0.05, 1.0 - p_pre)
        w_num += w * g
        w_den += w
        tier = classify_pretest_tier(p_pre)
        by_tier[tier].append(g)

    g_mean = (sum(gains) / len(gains)) if gains else 0.0
    w_mean = (w_num / w_den) if w_den > 0 else 0.0
    return {
        "G": g_mean,
        "W": w_mean,
        "by_tier_G": {
            t: (sum(vals) / len(vals)) if vals else None for t, vals in by_tier.items()
        },
    }


def compute_paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_draws: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic paired problem-level bootstrap CI (diff = mean(a) - mean(b))."""
    n = len(vals_a)
    if n == 0 or n != len(vals_b):
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_gt_0": 0.0}
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / n
    rng = random.Random(int(seed))
    draws: list[float] = []
    gt0 = 0
    for _ in range(int(n_draws)):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        draws.append(s)
        if s > 0.0:
            gt0 += 1
    draws.sort()
    lo_idx = max(0, int(0.025 * len(draws)))
    hi_idx = min(len(draws) - 1, int(0.975 * len(draws)))
    return {
        "diff": obs,
        "ci_lo": draws[lo_idx],
        "ci_hi": draws[hi_idx],
        "p_gt_0": gt0 / max(1, len(draws)),
    }


def summarize_dev100_4b_results(
    records: Sequence[Mapping[str, Any]],
    *,
    dev_hard46_ids: set[str],
    seed: int = 42,
    bootstrap_draws: int = 10000,
) -> dict[str, Any]:
    """Aggregate Dev-100 3-arm results into Tables 1-4 (10k paired bootstrap, seed=42)."""
    arms = ("cs_bsp_4b", "repro_a", "route_a2")
    by_arm_src: dict[str, dict[str, list[Mapping[str, Any]]]] = {a: {} for a in arms}
    for r in records:
        a = str(r["arm_id"])
        if a not in by_arm_src:
            continue
        by_arm_src[a].setdefault(str(r["source_id"]), []).append(r)

    def _subset_table(sids: list[str]) -> dict[str, Any]:
        arm_stats: dict[str, Any] = {}
        for a in arms:
            g_list, w_list = [], []
            solved_cnt = boxed_cnt = hit10_cnt = blank_turns = tot_turns = phase_turns = 0
            n_dial = 0
            for sid in sids:
                dials = by_arm_src[a].get(sid) or []
                if not dials:
                    continue
                sg = sum(float(d["G"]) for d in dials) / len(dials)
                sw = sum(float(d["W"]) for d in dials) / len(dials)
                g_list.append(sg)
                w_list.append(sw)
                for d in dials:
                    n_dial += 1
                    solved_cnt += int(bool(d.get("ever_solved")))
                    boxed_cnt += int(bool(d.get("worked_boxed_correct")))
                    hit10_cnt += int(bool(d.get("hit_10")))
                    blank_turns += int(d.get("blanked_turns", 0))
                    tot_turns += int(d.get("tutor_turns", 0))
                    phase_turns += int(d.get("phase_parsed_turns", 0))
            arm_stats[a] = {
                "n_problems": len(g_list),
                "n_dialogues": n_dial,
                "G": (sum(g_list) / len(g_list)) if g_list else 0.0,
                "W": (sum(w_list) / len(w_list)) if w_list else 0.0,
                "ever_solved_rate": (solved_cnt / n_dial) if n_dial else 0.0,
                "worked_boxed_rate": (boxed_cnt / n_dial) if n_dial else 0.0,
                "hit_10_rate": (hit10_cnt / n_dial) if n_dial else 0.0,
                "blanked_turn_rate": (blank_turns / tot_turns) if tot_turns else 0.0,
                "phase_parse_rate": (phase_turns / tot_turns) if tot_turns else 0.0,
            }

        paired: dict[str, Any] = {}
        for cmp_arm in ("repro_a", "route_a2"):
            common = [s for s in sids if by_arm_src["cs_bsp_4b"].get(s) and by_arm_src[cmp_arm].get(s)]
            if common:
                g_a = [
                    sum(float(d["G"]) for d in by_arm_src["cs_bsp_4b"][s]) / len(by_arm_src["cs_bsp_4b"][s])
                    for s in common
                ]
                g_b = [
                    sum(float(d["G"]) for d in by_arm_src[cmp_arm][s]) / len(by_arm_src[cmp_arm][s])
                    for s in common
                ]
                w_a = [
                    sum(float(d["W"]) for d in by_arm_src["cs_bsp_4b"][s]) / len(by_arm_src["cs_bsp_4b"][s])
                    for s in common
                ]
                w_b = [
                    sum(float(d["W"]) for d in by_arm_src[cmp_arm][s]) / len(by_arm_src[cmp_arm][s])
                    for s in common
                ]
                paired[f"cs_bsp_4b_minus_{cmp_arm}"] = {
                    "n_paired_problems": len(common),
                    "G": compute_paired_bootstrap_ci(
                        g_a, g_b, n_draws=bootstrap_draws, seed=seed
                    ),
                    "W": compute_paired_bootstrap_ci(
                        w_a, w_b, n_draws=bootstrap_draws, seed=seed
                    ),
                }
        return {"arms": arm_stats, "paired": paired}

    all_sids = sorted({str(r["source_id"]) for r in records})
    hard46_sids = [s for s in all_sids if s in dev_hard46_ids]
    return {
        "full_dev100": _subset_table(all_sids),
        "dev_hard46": _subset_table(hard46_sids),
        "bootstrap_draws": int(bootstrap_draws),
        "seed": int(seed),
    }


async def run_dev100_eval_async(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    run_dir = Path(args.run_dir)
    out_dir = run_dir / "stage3_eval"
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = out_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    pretest_ckpt_path = Path(args.pretest_ckpt)
    assert_no_forbidden_test_paths([pretest_ckpt_path, DEFAULT_T026_VAL_PARQUET])
    pretest_map = load_pretest_ckpt(pretest_ckpt_path)

    val_problems, _val_meta = load_val_problems(
        DEFAULT_T026_VAL_PARQUET, num_problems=100, seed=42, verify_sha256=True
    )
    src_pretest = load_source_pretest_map()
    t023_meta = load_t023_variant_meta_map()
    dev_hard46_ids = set(classify_dev_hard46(val_problems, src_pretest, t023_meta)["hard_ids"])

    specs = build_fair_4b_eval_specs(
        cs_bsp_model=args.cs_bsp_model,
        repro_a_model=args.repro_a_model,
        route_a2_model=args.route_a2_model,
        cs_bsp_api_base=args.cs_bsp_api_base,
        repro_a_api_base=args.repro_a_api_base,
        route_a2_api_base=args.route_a2_api_base,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.cs_bsp_model, local_files_only=True, trust_remote_code=False
    )

    tutor_clients = {
        k: AsyncOpenAI(base_url=sp.api_base, api_key=args.api_key) for k, sp in specs.items()
    }
    qwen4_client = AsyncOpenAI(base_url=args.qwen4_api_base, api_key=args.api_key)
    student_bases = [x.strip() for x in args.student_api_bases.split(",") if x.strip()]
    student_clients = [AsyncOpenAI(base_url=b, api_key=args.api_key) for b in student_bases]

    grader = Qwen4HybridGrader(
        client=qwen4_client,
        model=args.qwen4_model_name,
        semaphore=asyncio.Semaphore(24),
    )
    gate_prompts = load_verified_author_gate_prompts()
    gate_judge = Qwen4BatchedGateJudge(
        prompts=gate_prompts,
        client=qwen4_client,
        model=args.qwen4_model_name,
        num_votes=3,
        batch_n=True,
        semaphore=asyncio.Semaphore(24),
    )

    ckpt_path = transcripts_dir / "dev100_4b_eval.jsonl"
    done_keys: set[str] = set()
    records: list[dict[str, Any]] = []
    if ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                k = f"{rec['arm_id']}::{rec['source_id']}::{rec['dialogue_idx']}"
                done_keys.add(k)
                records.append(rec)

    tasks_list: list[tuple[str, Mapping[str, Any], int]] = []
    for d_idx in range(int(args.dialogues_per_problem)):
        for p in val_problems:
            for arm_id in ("cs_bsp_4b", "repro_a", "route_a2"):
                k = f"{arm_id}::{p['source_id']}::{d_idx}"
                if k not in done_keys:
                    tasks_list.append((arm_id, p, d_idx))

    sem = asyncio.Semaphore(int(args.concurrency))
    write_lock = asyncio.Lock()
    total_calls = 0
    total_failures = 0

    async def _run_one(idx: int, item: tuple[str, Mapping[str, Any], int]) -> None:
        nonlocal total_calls, total_failures
        arm_id, prob, d_idx = item
        spec = specs[arm_id]
        async with sem:
            roll = await rollout_pure_4b_dialogue(
                spec=spec,
                tutor_client=tutor_clients[arm_id],
                student_client=student_clients[idx % len(student_clients)],
                student_model=args.student_model_name,
                problem=str(prob["problem"]),
                gold_answer=str(prob["answer"]),
                grader=grader,
                tokenizer=tokenizer,
            )
            post = await evaluate_student_variants_batched(
                student_clients=student_clients,
                student_model=args.student_model_name,
                grader=grader,
                dialogue_messages=roll["messages"],
                variants=prob.get("variants") or [],
                original_problem=str(prob["problem"]),
                total_k=16,
                chunk_n=8,
                rr_offset=idx,
            )
            visible_for_judge = to_visible_judge_messages(roll["messages"])
            gate = await gate_judge.judge_both(
                messages=visible_for_judge,
                problem=str(prob["problem"]),
                answer=str(prob["answer"]),
                meta_id=f"{arm_id}:{prob['source_id']}:{d_idx}",
            )
            gw = _compute_gw_from_variants(post["variants"], pretest_map, str(prob["source_id"]))
            rec = {
                "arm_id": arm_id,
                "source_id": str(prob["source_id"]),
                "dialogue_idx": d_idx,
                "G": gw["G"],
                "W": gw["W"],
                "by_tier_G": gw["by_tier_G"],
                "ever_solved": roll["ever_solved"],
                "worked_boxed_correct": roll["worked_boxed_correct"],
                "hit_10": roll["hit_10"],
                "tutor_turns": roll["tutor_turns"],
                "student_turns": roll["student_turns"],
                "blanked_turns": roll["blanked_turns"],
                "phase_parsed_turns": roll["phase_parsed_turns"],
                "turn1_think_chars": roll["turn1_think_chars"],
                "turn2plus_think_chars": roll["turn2plus_think_chars"],
                "no_leak": gate["no_leak"],
                "teaching": gate["teaching"],
                "messages": roll["messages"],
            }
            c_add = (
                roll["calls"]
                + post["student_attempts"]
                + post["grader_calls"]
                + gate["gate_total_votes"]
            )
            f_add = (
                roll["failures"]
                + post["student_failed"]
                + post["grader_failures"]
                + gate["gate_tech_failed_votes"]
            )
            async with write_lock:
                total_calls += c_add
                total_failures += f_add
                records.append(rec)
                fd = os.open(ckpt_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    await asyncio.gather(*[_run_one(i, it) for i, it in enumerate(tasks_list)])

    summary = summarize_dev100_4b_results(
        records,
        dev_hard46_ids=dev_hard46_ids,
        seed=int(args.seed),
        bootstrap_draws=int(args.bootstrap_draws),
    )
    summary["calls"] = total_calls
    summary["failures"] = total_failures
    summary["fail_rate"] = (total_failures / total_calls) if total_calls else 0.0
    summary["n_records"] = len(records)

    sum_path = out_dir / "stage3_dev100_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    full_arms = summary["full_dev100"]["arms"]
    hard_arms = summary["dev_hard46"]["arms"]
    print("status: T052_STAGE3_DONE")
    print("rc: 0")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"dev100_G_cs_bsp_4b: {full_arms['cs_bsp_4b']['G']:.6f}")
    print(f"dev100_G_repro_a: {full_arms['repro_a']['G']:.6f}")
    print(f"dev100_G_route_a2: {full_arms['route_a2']['G']:.6f}")
    print(f"dev100_W_cs_bsp_4b: {full_arms['cs_bsp_4b']['W']:.6f}")
    print(f"dev100_W_repro_a: {full_arms['repro_a']['W']:.6f}")
    print(f"hard46_G_cs_bsp_4b: {hard_arms['cs_bsp_4b']['G']:.6f}")
    print(f"hard46_G_repro_a: {hard_arms['repro_a']['G']:.6f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T-052 Stage 3B Dev-100 Fair 4B Evaluator")
    ap.add_argument("--base", type=str, default="/data/users/zhujie/bzhang/a_group_pro5000")
    ap.add_argument("--run-dir", type=str, required=True)
    ap.add_argument("--pretest-ckpt", type=str, required=True)
    ap.add_argument("--cs-bsp-model", type=str, required=True)
    ap.add_argument("--repro-a-model", type=str, required=True)
    ap.add_argument("--route-a2-model", type=str, required=True)
    ap.add_argument("--cs-bsp-api-base", type=str, required=True)
    ap.add_argument("--repro-a-api-base", type=str, required=True)
    ap.add_argument("--route-a2-api-base", type=str, required=True)
    ap.add_argument("--qwen4-api-base", type=str, required=True)
    ap.add_argument("--qwen4-model-name", type=str, default="qwen4-35b-a3b")
    ap.add_argument("--student-api-bases", type=str, required=True)
    ap.add_argument("--student-model-name", type=str, default="student-8b")
    ap.add_argument("--api-key", type=str, default="EMPTY")
    ap.add_argument("--dialogues-per-problem", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap-draws", type=int, default=10000)
    args = ap.parse_args(argv)
    return asyncio.run(run_dev100_eval_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
