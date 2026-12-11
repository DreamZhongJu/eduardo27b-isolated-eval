"""T-062 Stage 1 (Pro 5000, CPU only): preflight -> task 1 -> task 2 -> task 3.

Emits only ids-free aggregates: counts, shares, means, variances, correlations.
No problem text, answer or dialogue content is ever printed or written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:  # package execution: python -m training.t062_dev_power.stage1
    from . import dev_power as dp
except ImportError:  # pragma: no cover - direct execution fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dev_power as dp  # type: ignore


# Published summary numbers copied from 组织/结果/T-056_阶段2.md (table 1 and the
# Dev-100 comparison table). No test-set file is ever opened.
PUBLISHED_TEST = {
    "self": {"n": 499, "k": 4, "point_pp": 2.72, "lo_pp": 1.73, "hi_pp": 3.73, "halfwidth_pp": 1.00},
    "author": {"n": 493, "k": 4, "point_pp": 8.47, "lo_pp": 6.71, "hi_pp": 10.18, "halfwidth_pp": 1.74},
}
PUBLISHED_DEV100 = {
    "self": {"point_pp": 3.61, "lo_pp": 0.14, "hi_pp": 7.09},
    "author": {"point_pp": 8.30, "lo_pp": 4.83, "hi_pp": 11.70},
}
# 笔记/SFT提升归因_20261210.md section 4 (within-problem correlations, no control).
PUBLISHED_NOTE_CORR = {
    ("CS-BSP-27B-SFT", "self"): -0.19,
    ("CS-BSP-27B-SFT", "author"): -0.22,
    ("C7_edu27b", "self"): -0.09,
    ("C7_edu27b", "author"): -0.19,
}

NK_GRID = ((100, 1), (100, 2), (100, 4), (300, 1), (300, 2), (300, 4), (500, 1), (500, 2), (500, 4))
REQUIRED_N_GRID = tuple(range(50, 2001, 50))
REQUIRED_K_GRID = (1, 2, 4, 8)
TARGET_EFFECTS = (0.02, 0.03)
POWER80_FACTOR = 0.7  # half-width needed for ~80% power at the target effect
PRED_N = 499  # card: compare the n=499, k=4 prediction with the published intervals

ARM_SFT = "CS-BSP-27B-SFT"
ARM_C7 = "C7_edu27b"


def _restate_line() -> str:
    extra = os.environ.get("T062_RESTATE", "").strip()
    base = (
        "按 T-062 卡第 1 版、收件箱读到第 1 条：0 卡（CUDA_VISIBLE_DEVICES=\"\"、nice -n 19、"
        "最多 4 进程）、Agnes 0 路、本卡无推理（bf16 不适用）、区间统一按题 bootstrap "
        f"{dp.DRAWS} 次、seed={dp.SEED}"
    )
    return f"{base}；{extra}" if extra else base


def run(input_path: Path, outdir: Path, draws: int, seed: int) -> tuple[list[str], dict[str, Any], int]:
    out: list[str] = []
    summary: dict[str, Any] = {"status": "T062_STAGE1_ABORTED", "rc": 1, "calls": 0, "failures": 0}
    out.append(_restate_line())
    out.append("")

    dp.assert_not_test_path(input_path)
    records = dp.read_jsonl(input_path)
    tokens = dp.forbidden_tokens(records)
    pre = dp.preflight(records)
    fmap = pre.field_map

    # ---------------------------------------------------------------- inventory
    out.append("## 输入清点")
    inv_rows = [
        ["行数", pre.rows, f"期望 {dp.EXPECTED_ROWS}"],
        ["臂", ", ".join(f"{a}={c}" for a, c in sorted(pre.arms.items())), "期望各 400"],
        ["题数", pre.n_problems, f"期望 {dp.EXPECTED_PROBLEMS}"],
        [
            "每题段数",
            ", ".join(
                f"{a}:{sorted(set(c.values()))}" for a, c in sorted(pre.segments_per_arm.items())
            ),
            f"期望 {dp.EXPECTED_SEGMENTS}",
        ],
        ["主指标字段", fmap.metric_self, "必需"],
        ["副指标字段", fmap.metric_author, "必需"],
        ["臂字段", fmap.arm, "必需"],
        ["题号字段", fmap.problem, "必需"],
        ["段号字段", fmap.segment or "(无，按行序)", "可选"],
        ["有效标志", f"{fmap.valid_self or '(无)'} / {fmap.valid_author or '(无)'}", "可选"],
        ["ever_solved", fmap.ever_solved or "(缺)", "任务 2"],
        ["worked_boxed_correct", fmap.boxed or "(缺)", "任务 2"],
        [
            "双门禁",
            f"{fmap.teach or '(缺)'} + {fmap.leak or '(缺)'} [{fmap.gate_convention or '未识别'}]",
            "任务 2",
        ],
        [
            "token 预算截停",
            f"{fmap.budget_flag or fmap.end_reason or '(缺)'}",
            "任务 2",
        ],
        ["解出前学生 token", fmap.presolve_tokens or "(缺)", "任务 3"],
        ["记录字段数", len(pre.keys), "仅计数"],
    ]
    out.extend(dp.fmt_table(["项", "实测", "说明"], inv_rows))
    out.append("")
    summary["preflight"] = pre.as_dict()
    summary["preflight"]["keys"] = pre.keys

    problem_ids = sorted({rec.get(fmap.problem) for rec in records}, key=lambda v: str(v))
    problem_index = {pid: i for i, pid in enumerate(problem_ids)}
    arms = dp.build_arm_data(records, fmap, problem_index)
    n_problems = pre.n_problems
    sft, c7 = arms[ARM_SFT], arms[ARM_C7]

    # ------------------------------------------------------------------ task 1
    out.append("## 任务 1：方差分量与半宽预测")
    vc_rows: list[list[Any]] = []
    vc: dict[str, dict[str, dict[str, float]]] = {}
    for arm_name, arm in ((ARM_SFT, sft), (ARM_C7, c7)):
        vc[arm_name] = {}
        for mkey in dp.METRIC_KEYS:
            comp = dp.variance_components(arm.metric[mkey], arm.problem_codes)
            vc[arm_name][mkey] = comp
            vc_rows.append(
                [
                    arm_name,
                    dp.METRIC_LABEL[mkey],
                    comp["n_problems"],
                    comp["n_obs"],
                    dp.num(comp["sigma2_b"], 6),
                    dp.num(comp["sigma2_w"], 6),
                    dp.num(comp["icc"], 4),
                ]
            )
    out.append("### 表 1a：方差分量（单因素随机效应，题间 / 题内）")
    out.extend(
        dp.fmt_table(
            ["臂", "指标", "题数", "段数", "σ²_b", "σ²_w", "ICC"], vc_rows
        )
    )
    out.append("")

    paired: dict[str, dict[str, Any]] = {}
    t1_rows: list[list[Any]] = []
    ext_rows: list[list[Any]] = []
    ext_notes: list[str] = []
    calib: dict[str, float] = {}
    for mkey in dp.METRIC_KEYS:
        vals_a, codes_a = sft.metric[mkey], sft.problem_codes
        vals_b, codes_b = c7.metric[mkey], c7.problem_codes
        common, mean_a, mean_b = dp.paired_problem_means(vals_a, codes_a, vals_b, codes_b)
        diffs = mean_a - mean_b
        k_obs = dp.EXPECTED_SEGMENTS
        decomp = dp.paired_variance_decomposition(
            diffs, vc[ARM_SFT][mkey]["sigma2_w"], vc[ARM_C7][mkey]["sigma2_w"], k_obs
        )
        point = float(np.mean(diffs))

        one_stage = dp.bootstrap_paired_delta(
            mean_a, mean_b, len(common), draws=draws, seed=seed
        )
        sb_pool = 0.5 * (vc[ARM_SFT][mkey]["sigma2_b"] + vc[ARM_C7][mkey]["sigma2_b"])
        sw_pool = 0.5 * (vc[ARM_SFT][mkey]["sigma2_w"] + vc[ARM_C7][mkey]["sigma2_w"])
        sb_pair = max(0.0, decomp["sigma2_b_pair"])

        paired[mkey] = {
            "point": point,
            "n_paired_problems": int(len(common)),
            "var_d": decomp["var_d"],
            "sigma2_b_pair": decomp["sigma2_b_pair"],
            "one_stage": one_stage,
            "sb_pool": sb_pool,
            "sw_pool": sw_pool,
            "problem_means": (mean_a, mean_b),
        }

        pub_dev = PUBLISHED_DEV100[mkey]
        hw_pub_dev = (pub_dev["hi_pp"] - pub_dev["lo_pp"]) / 2.0 / 100.0
        t1_rows.append(
            [
                dp.METRIC_LABEL[mkey],
                int(len(common)),
                dp.pp(point),
                dp.num(decomp["var_d"], 6),
                dp.num(decomp["sigma2_b_pair"], 6),
                f"{dp.pp(one_stage['lo'])} ~ {dp.pp(one_stage['hi'])}",
                dp.pp(one_stage["halfwidth"]),
                f"{dp.pp(hw_pub_dev)} (T-056 Dev-100)",
            ]
        )

        # external check at n=499, k=4 (primary: by-problem bootstrap, same convention as T-056)
        pred_boot = dp.bootstrap_paired_delta(
            mean_a, mean_b, PRED_N, draws=draws, seed=seed
        )
        pred_card = dp.halfwidth_card(sb_pool, sw_pool, PRED_N, 4)
        pred_pair = dp.halfwidth_paired(
            sb_pair,
            vc[ARM_SFT][mkey]["sigma2_w"],
            vc[ARM_C7][mkey]["sigma2_w"],
            PRED_N,
            4,
        )
        published = PUBLISHED_TEST[mkey]["halfwidth_pp"] / 100.0
        rel_boot = abs(pred_boot["halfwidth"] - published) / published
        rel_card = abs(pred_card - published) / published
        rel_pair = abs(pred_pair - published) / published
        verdict = "可外推" if rel_boot <= 0.5 else "题池间方差不可外推，Dev-500 必须实测"
        paired[mkey]["external"] = {
            "pred_boot": pred_boot["halfwidth"],
            "pred_card": pred_card,
            "pred_pair": pred_pair,
            "published": published,
            "rel_boot": rel_boot,
            "rel_card": rel_card,
            "rel_pair": rel_pair,
            "verdict": verdict,
        }
        ext_rows.append(
            [
                dp.METRIC_LABEL[mkey],
                f"{PRED_N} x 4",
                dp.pp(pred_boot["halfwidth"]),
                dp.pp(pred_pair),
                dp.pp(pred_card),
                f"±{PUBLISHED_TEST[mkey]['halfwidth_pp']:.2f}",
                f"{rel_boot * 100:.1f}%",
                verdict,
            ]
        )
        if PUBLISHED_TEST[mkey]["n"] != PRED_N:
            note_boot = dp.bootstrap_paired_delta(
                mean_a,
                mean_b,
                PUBLISHED_TEST[mkey]["n"],
                draws=draws,
                seed=seed,
            )
            ext_notes.append(
                f"备注：{dp.METRIC_LABEL[mkey]} 已公布区间实际是 {PUBLISHED_TEST[mkey]['n']} 题配对；"
                f"按 n={PUBLISHED_TEST[mkey]['n']} 重算的 bootstrap 预测半宽是 "
                f"{dp.pp(note_boot['halfwidth'])} pp（相对差 "
                f"{abs(note_boot['halfwidth'] - published) / published * 100:.1f}%）。"
            )
        # calibration factor: bootstrap level vs paired-analytic level at (n=100, k=4)
        hw_pair_ref = dp.halfwidth_paired(
            max(0.0, decomp["sigma2_b_pair"]),
            vc[ARM_SFT][mkey]["sigma2_w"],
            vc[ARM_C7][mkey]["sigma2_w"],
            len(common),
            k_obs,
        )
        calib[mkey] = one_stage["halfwidth"] / hw_pair_ref if hw_pair_ref > 0 else float("nan")

    out.append("### 表 1b：按题配对差（SFT − C7，Dev-100 实测）")
    out.extend(
        dp.fmt_table(
            ["指标", "配对题数", "点估(pp)", "Var(d)", "σ²_b,pair", "按题 bootstrap 95% CI(pp)", "半宽(pp)", "对照"],
            t1_rows,
        )
    )
    out.append("")

    nk_rows: list[list[Any]] = []
    nk_notes: list[str] = []
    for mkey in dp.METRIC_KEYS:
        info = paired[mkey]
        mean_a, mean_b = info["problem_means"]
        sb_pair = max(0.0, info["sigma2_b_pair"])
        sw_a = vc[ARM_SFT][mkey]["sigma2_w"]
        sw_b = vc[ARM_C7][mkey]["sigma2_w"]
        boot_by_n: dict[int, dict[str, float]] = {}
        for n, k in NK_GRID:
            if n not in boot_by_n:
                boot_by_n[n] = dp.bootstrap_paired_delta(
                    mean_a, mean_b, n, draws=draws, seed=seed
                )
            ref = boot_by_n[n]
            hw_card = dp.halfwidth_card(info["sb_pool"], info["sw_pool"], n, k)
            hw_pair = dp.halfwidth_paired(sb_pair, sw_a, sw_b, n, k)
            if k == 4:
                hw_boot = ref["halfwidth"]
                ci_cell = f"{dp.pp(ref['lo'])} ~ {dp.pp(ref['hi'])}"
            else:
                hw_boot = dp.rescale_halfwidth(ref["halfwidth"], sb_pair, sw_a, sw_b, 4, k)
                ci_cell = "—（由 k=4 缩放）"
            nk_rows.append(
                [
                    dp.METRIC_LABEL[mkey],
                    n,
                    k,
                    dp.pp(hw_card),
                    dp.pp(hw_pair),
                    dp.pp(hw_boot),
                    ci_cell,
                ]
            )
        nk_notes.append(
            f"{dp.METRIC_LABEL[mkey]}：bootstrap 一阶段按 n 抽题、每题保留全部 {dp.EXPECTED_SEGMENTS} 段，"
            f"所以直接量到的是 k={dp.EXPECTED_SEGMENTS} 的半宽；k<{dp.EXPECTED_SEGMENTS} 用 "
            f"σ²_b,pair / (σ²_w,A+σ²_w,B) 分量比缩放，不另做两阶段重抽（两阶段会把题内噪声算两次）。"
        )
    out.append("### 表 1c：(n, k) 配对 Δ 半宽表（单位 pp）")
    out.extend(
        dp.fmt_table(
            ["指标", "n", "k", "解析-卡面公式", "解析-配对", "bootstrap 一阶段", "bootstrap 95% CI"],
            nk_rows,
        )
    )
    out.extend(nk_notes)
    out.append("")

    out.append("### 表 1d：外部校验（n=499, k=4，对 T-056 已公布区间）")
    out.extend(
        dp.fmt_table(
            ["指标", "n x k", "预测半宽 bootstrap(pp)", "预测半宽 解析-配对(pp)", "预测半宽 解析-卡面(pp)", "已公布(pp)", "相对差(主判)", "判定"],
            ext_rows,
        )
    )
    out.append(
        "主判口径（事先写死）：按题 bootstrap 一阶段（与 T-056 同口径），n=499、k=4；"
        "解析两列并列，结论不一致时在汇报里写明。"
    )
    out.extend(ext_notes)
    out.append("")

    for mkey in dp.METRIC_KEYS:
        info = paired[mkey]
        if info["external"]["verdict"] != "可外推":
            out.append(
                f"检出 +0.02 / +0.03 所需 (n, k)：指标 {dp.METRIC_LABEL[mkey]} 判为不可外推，"
                "按卡面只给 Dev-100 内部的 (n, k) 表，不给外推的最少 (n, k)。"
            )
            continue
        rows_req: list[list[Any]] = []
        for k in REQUIRED_K_GRID:
            best = {t: None for t in TARGET_EFFECTS}
            best80 = None
            for n in REQUIRED_N_GRID:
                hw = calib[mkey] * dp.halfwidth_paired(
                    max(0.0, info["sigma2_b_pair"]),
                    vc[ARM_SFT][mkey]["sigma2_w"],
                    vc[ARM_C7][mkey]["sigma2_w"],
                    n,
                    k,
                )
                for t in TARGET_EFFECTS:
                    if best[t] is None and hw <= t:
                        best[t] = n
                if best80 is None and hw <= POWER80_FACTOR * TARGET_EFFECTS[0]:
                    best80 = n
            rows_req.append(
                [
                    dp.METRIC_LABEL[mkey],
                    k,
                    best[0.02] if best[0.02] is not None else f">{REQUIRED_N_GRID[-1]}",
                    best[0.02] * k if best[0.02] is not None else "NA",
                    best[0.03] if best[0.03] is not None else f">{REQUIRED_N_GRID[-1]}",
                    best[0.03] * k if best[0.03] is not None else "NA",
                    best80 if best80 is not None else f">{REQUIRED_N_GRID[-1]}",
                ]
            )
        out.append(
            f"### 表 1e：检出 +0.02 / +0.03 所需最少 (n, k)（指标 {dp.METRIC_LABEL[mkey]}，判为可外推）"
        )
        out.append(
            f"口径（事先写死）：预测半宽 ≤ 目标效应量；bootstrap 标定系数 "
            f"{dp.num(calib[mkey], 3)}（按题 bootstrap(100,4) / 解析-配对(100,4)）；"
            f"80% 功效参考列按半宽 ≤ {POWER80_FACTOR} x +0.02。"
        )
        out.extend(
            dp.fmt_table(
                [
                    "指标",
                    "k",
                    "最少 n（+0.02）",
                    "总段数 n x k（+0.02）",
                    "最少 n（+0.03）",
                    "总段数 n x k（+0.03）",
                    "最少 n（+0.02，80% 功效）",
                ],
                rows_req,
            )
        )
        out.append("")

    summary["task1"] = {
        "variance_components": vc,
        "paired": {
            mkey: {k: v for k, v in info.items() if k != "problem_means"}
            for mkey, info in paired.items()
        },
        "calibration": calib,
    }

    # ------------------------------------------------------------------ task 2
    out.append("## 任务 2：被丢掉的对话拆解")
    if pre.missing_task2:
        out.append("TASK2_STOPPED: 缺字段，按卡面停机线只停任务 2（任务 1、3 照做）。")
        for item in pre.missing_task2:
            out.append(f"missing_field: {item}")
        summary["task2"] = {"status": "STOPPED_MISSING_FIELDS", "missing": pre.missing_task2}
        out.append("")
    else:
        dims = {
            "ever_solved": (sft.ever_solved, c7.ever_solved, "学生是否解出原题"),
            "worked_boxed_correct": (sft.boxed, c7.boxed, "学生是否写出带框正确解"),
            "gate_ok": (sft.gate_ok, c7.gate_ok, "双门禁是否 OK"),
            "budget_stop": (sft.budget_stop, c7.budget_stop, "是否被 token 预算截停"),
        }
        dropped_class = {
            "ever_solved": False,
            "worked_boxed_correct": False,
            "gate_ok": False,
            "budget_stop": True,
        }
        grp_rows: list[list[Any]] = []
        ub_rows: list[list[Any]] = []
        task2_summary: dict[str, Any] = {}

        def _group_row(arm_name: str, label: str, value_text: str, stats: dict[str, dict[str, float]]) -> list[Any]:
            row: list[Any] = [arm_name, label, value_text]
            for mkey in dp.METRIC_KEYS:
                st = stats[mkey]
                row.extend(
                    [
                        st["count"],
                        f"{st['share'] * 100:.2f}%",
                        dp.pp(st["mean"]),
                        f"{dp.pp(st['lo'])} ~ {dp.pp(st['hi'])}",
                    ]
                )
            return row

        def _group_stats(arm: dp.ArmData, sel: np.ndarray) -> dict[str, dict[str, float]]:
            return {
                mkey: dp.group_bootstrap(
                    arm.metric[mkey], sel, arm.problem_codes, n_problems, draws=draws, seed=seed
                )
                for mkey in dp.METRIC_KEYS
            }

        for arm_name, arm in ((ARM_SFT, sft), (ARM_C7, c7)):
            task2_summary[arm_name] = {}
            for dim, (m_sft, m_c7, label) in dims.items():
                mask = m_sft if arm_name == ARM_SFT else m_c7
                if mask is None:
                    continue
                task2_summary[arm_name][dim] = {}
                for value in (True, False):
                    sel = mask == value
                    stats = _group_stats(arm, sel)
                    grp_rows.append(
                        _group_row(arm_name, label, "是" if value else "否", stats)
                    )
                    for mkey in dp.METRIC_KEYS:
                        task2_summary[arm_name][dim][f"{mkey}_{value}"] = stats[mkey]
                    if value == dropped_class[dim]:
                        for mkey in dp.METRIC_KEYS:
                            ub = dp.upper_bound_bootstrap(
                                arm.metric[mkey], sel, arm.problem_codes, n_problems, draws=draws, seed=seed
                            )
                            ub_rows.append(
                                [
                                    arm_name,
                                    label,
                                    dp.METRIC_LABEL[mkey],
                                    "否" if dim != "budget_stop" else "是",
                                    ub["n_class"],
                                    f"{ub['share_class'] * 100:.2f}%",
                                    dp.pp(ub["mean_class"]),
                                    dp.pp(ub["mean_rest"]),
                                    dp.pp(ub["delta_upper_bound"]),
                                    f"{dp.pp(ub['lo'])} ~ {dp.pp(ub['hi'])}",
                                ]
                            )
                            task2_summary[arm_name][dim][f"upper_bound_{mkey}"] = ub
            # derived row: the three dropped classes the card names
            union = (~arm.ever_solved) | (~arm.gate_ok) | arm.budget_stop
            stats = _group_stats(arm, union)
            grp_rows.append(_group_row(arm_name, "三类并集（派生行）", "是", stats))
            for mkey in dp.METRIC_KEYS:
                ub = dp.upper_bound_bootstrap(
                    arm.metric[mkey], union, arm.problem_codes, n_problems, draws=draws, seed=seed
                )
                ub_rows.append(
                    [
                        arm_name,
                        "三类并集（派生行）",
                        dp.METRIC_LABEL[mkey],
                        "是",
                        ub["n_class"],
                        f"{ub['share_class'] * 100:.2f}%",
                        dp.pp(ub["mean_class"]),
                        dp.pp(ub["mean_rest"]),
                        dp.pp(ub["delta_upper_bound"]),
                        f"{dp.pp(ub['lo'])} ~ {dp.pp(ub['hi'])}",
                    ]
                )
                task2_summary[arm_name][f"union_{mkey}"] = {
                    "group": stats[mkey],
                    "upper_bound": ub,
                }

        out.append("### 表 2a：四维分组（段数 / 占比 / 均值与按题 bootstrap 95% CI，单位 pp）")
        out.extend(
            dp.fmt_table(
                [
                    "臂",
                    "维度",
                    "取值",
                    "自建段数",
                    "自建占比",
                    "自建均值",
                    "自建 95% CI",
                    "作者段数",
                    "作者占比",
                    "作者均值",
                    "作者 95% CI",
                ],
                grp_rows,
            )
        )
        out.append("")
        out.append("### 表 2b：纯算术上界（把该类整体替换成其余对话的均值后，整体 G/W 的变化）")
        out.append("这一列是**上界**，不是预测。")
        out.extend(
            dp.fmt_table(
                [
                    "臂",
                    "维度",
                    "指标",
                    "被替换的类",
                    "段数",
                    "占比",
                    "该类均值",
                    "其余均值",
                    "整体变化(上界)",
                    "95% CI",
                ],
                ub_rows,
            )
        )
        out.append("")
        out.append("### 表 2c：被丢类与其余类的区间是否重叠（按题 bootstrap 95% CI）")
        ov_rows: list[list[Any]] = []
        ov_notes: list[str] = []
        overlap_summary: dict[str, Any] = {}
        for arm_name in (ARM_SFT, ARM_C7):
            overlap_summary[arm_name] = {}
            for mkey in dp.METRIC_KEYS:
                separated: list[str] = []
                for dim, (_m_sft, _m_c7, label) in dims.items():
                    entry = task2_summary[arm_name].get(dim)
                    if not entry:
                        continue
                    drop = entry[f"{mkey}_{dropped_class[dim]}"]
                    rest = entry[f"{mkey}_{not dropped_class[dim]}"]
                    overlap = dp.intervals_overlap(drop, rest)
                    ov_rows.append(
                        [
                            arm_name,
                            dp.METRIC_LABEL[mkey],
                            label,
                            f"{dp.pp(drop['lo'])} ~ {dp.pp(drop['hi'])}",
                            f"{dp.pp(rest['lo'])} ~ {dp.pp(rest['hi'])}",
                            "重叠" if overlap else "不重叠",
                        ]
                    )
                    if not overlap:
                        separated.append(label)
                overlap_summary[arm_name][mkey] = separated
                if separated:
                    ov_notes.append(
                        f"{arm_name} / {dp.METRIC_LABEL[mkey]}：区间不重叠的维度有 "
                        f"{'、'.join(separated)}；按卡面只报纯算术上界，不把它读成可归因的损失。"
                    )
                else:
                    ov_notes.append(
                        f"{arm_name} / {dp.METRIC_LABEL[mkey]}：四个维度的被丢类与其余类区间全部重叠，"
                        "按现有字段拆不出可归因的损失。"
                    )
        out.extend(
            dp.fmt_table(
                ["臂", "指标", "维度", "被丢类 95% CI", "其余类 95% CI", "是否重叠"], ov_rows
            )
        )
        out.append("")
        out.extend(ov_notes)
        out.append("")
        out.append("维度事先写死为四个；臂只是分层，不新增维度；并集行由同一批字段派生。")
        out.append("")
        summary["task2"] = {
            "status": "DONE",
            "by_arm": task2_summary,
            "separated_dimensions": overlap_summary,
        }

    # ------------------------------------------------------------------ task 3
    out.append("## 任务 3：解出前 token 的题内偏相关（控制 ever_solved）")
    if pre.missing_task3:
        out.append("TASK3_SKIPPED: 缺字段，按卡面跳过任务 3。")
        for item in pre.missing_task3:
            out.append(f"missing_field: {item}")
        summary["task3"] = {"status": "SKIPPED_MISSING_FIELDS", "missing": pre.missing_task3}
        out.append("")
    else:
        t3_rows: list[list[Any]] = []
        task3_summary: dict[str, Any] = {}
        for arm_name, arm in ((ARM_SFT, sft), (ARM_C7, c7)):
            task3_summary[arm_name] = {}
            x = arm.presolve_tokens
            z = arm.ever_solved.astype(np.float64)
            for mkey in dp.METRIC_KEYS:
                y = arm.metric[mkey]
                plain = dp.within_problem_corr(
                    x, y, arm.problem_codes, n_problems, draws=draws, seed=seed
                )
                part = dp.within_problem_partial_corr(
                    x, y, z, arm.problem_codes, n_problems, draws=draws, seed=seed
                )
                crosses = (
                    math.isfinite(part["lo"])
                    and math.isfinite(part["hi"])
                    and part["lo"] <= 0 <= part["hi"]
                )
                verdict = (
                    "偏相关区间跨 0：解出前 token 不是独立杠杆，不进奖励"
                    if crosses
                    else "偏相关区间不跨 0：可作候选奖励项"
                )
                if not (math.isfinite(part["lo"]) and math.isfinite(part["hi"])):
                    verdict = "偏相关无法估计（有效段不足）：不作为结论"
                note = PUBLISHED_NOTE_CORR.get((arm_name, mkey))
                t3_rows.append(
                    [
                        arm_name,
                        dp.METRIC_LABEL[mkey],
                        part["n_rows"],
                        part["n_problems_used"],
                        dp.num(plain["r"], 3),
                        f"[{dp.num(plain['lo'], 3)}, {dp.num(plain['hi'], 3)}]",
                        dp.num(part["r"], 3),
                        f"[{dp.num(part['lo'], 3)}, {dp.num(part['hi'], 3)}]",
                        "是" if part["control_degenerate"] else "否",
                        dp.num(note, 2) if note is not None else "NA",
                        verdict,
                    ]
                )
                task3_summary[arm_name][mkey] = {"plain": plain, "partial": part, "verdict": verdict}
        out.append("### 表 3：题内偏相关（按题去均值，控制 ever_solved）")
        out.extend(
            dp.fmt_table(
                [
                    "臂",
                    "指标",
                    "有效段数",
                    "有题内差异的题数",
                    "题内相关(不控制)",
                    "95% CI",
                    "偏相关(控制 ever_solved)",
                    "95% CI",
                    "控制变量退化",
                    "笔记已报",
                    "读法",
                ],
                t3_rows,
            )
        )
        out.append("")
        summary["task3"] = {"status": "DONE", "by_arm": task3_summary}

    # ------------------------------------------------------------------ receipt
    summary["status"] = "T062_STAGE1_DONE"
    summary["rc"] = 0
    summary["failures"] = 0
    summary["calls"] = 0
    summary["draws"] = draws
    summary["seed"] = seed
    summary["task1_self_hw_100_4_pp"] = paired["self"]["one_stage"]["halfwidth"] * 100
    summary["task1_author_hw_100_4_pp"] = paired["author"]["one_stage"]["halfwidth"] * 100
    summary["task1_self_point_pp"] = paired["self"]["point"] * 100
    summary["task1_author_point_pp"] = paired["author"]["point"] * 100
    summary["task1_self_external_verdict"] = paired["self"]["external"]["verdict"]
    summary["task1_author_external_verdict"] = paired["author"]["external"]["verdict"]
    summary["task2_status"] = summary.get("task2", {}).get("status", "NA")
    summary["task3_status"] = summary.get("task3", {}).get("status", "NA")

    body = "\n".join(out)
    summary_text = json.dumps(dp.jsonable(summary), ensure_ascii=False, indent=2, sort_keys=True)
    dp.assert_no_leak(body, tokens)
    dp.assert_no_leak(summary_text, tokens)

    dp.make_private_dir(outdir)
    dp.write_private_json(outdir / "t062_stage1_summary.json", summary)

    out.append("")
    out.append("status: T062_STAGE1_DONE")
    out.append("rc: 0")
    out.append("calls: 0")
    out.append("failures: 0")
    out.append(f"t062_rows: {pre.rows}")
    out.append(f"t062_problems: {pre.n_problems}")
    out.append(f"t062_draws: {draws}")
    out.append(f"t062_seed: {seed}")
    out.append(f"t062_task1_self_point_pp: {paired['self']['point'] * 100:.4f}")
    out.append(f"t062_task1_self_hw_100_4_pp: {paired['self']['one_stage']['halfwidth'] * 100:.4f}")
    out.append(f"t062_task1_author_point_pp: {paired['author']['point'] * 100:.4f}")
    out.append(f"t062_task1_author_hw_100_4_pp: {paired['author']['one_stage']['halfwidth'] * 100:.4f}")
    out.append(f"t062_task1_self_external: {paired['self']['external']['verdict']}")
    out.append(f"t062_task1_author_external: {paired['author']['external']['verdict']}")
    out.append(f"t062_task2: {summary['task2_status']}")
    out.append(f"t062_task3: {summary['task3_status']}")
    out.append("t062_stage1_stop: Stage 1 complete, 0 GPUs used, STOP for review")
    return out, summary, 0


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="T-062 stage 1 (CPU only)")
    ap.add_argument(
        "--input",
        default="/data/users/zhujie/bzhang/a_group_pro5000/runs/t053_cs_bsp_27b_v1/stage3_eval/transcripts/dev100_27b_eval.jsonl",
    )
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--draws", type=int, default=dp.DRAWS)
    ap.add_argument("--seed", type=int, default=dp.SEED)
    args = ap.parse_args(argv)

    try:
        lines, _summary, rc = run(Path(args.input), Path(args.outdir), args.draws, args.seed)
    except dp.PreflightStop as exc:
        print(f"PREFLIGHT_STOP: {exc.reason}")
        for name in exc.missing:
            print(f"missing_field: {name}")
        print("status: T062_STAGE1_STOPPED")
        print("rc: 2")
        print("calls: 0")
        print("failures: 0")
        return 2
    print("\n".join(lines))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
