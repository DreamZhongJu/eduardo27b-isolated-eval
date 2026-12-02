"""T-035 Stage 4: formal 100-step Route A-2 run (reward.mode=weighted_norm, inbox #9/#10) with resume and Step-100 HF export.

Copied from T-026 ``training/routeA_train/stage3_routea_formal.py`` (left untouched). Differences:
  - reward.mode = weighted_norm (default; --reward-mode simple kept), lambda_leak = 0.05, lambda_len = 0.3,
    16 attempts, whole reward divided by the fixed W-bar = 4.192 (checked against train.parquet at preflight);
  - data = $BASE/data/routeA2_t035 (sha256 pinned, same rows/order as T-026);
  - checkpoints under /dev/shm/zhujie_a_group/t035_ckpt/<run> (user 11-30); /data keeps logs + export;
  - stop rules (trainer, PRO5000_ROUTEA_ENFORCE_GATES=1, simple mode): teaching-gate ma5 rebound > 0.15
    from step 10 / > 0.35 from step 25; leak-gate ma5 > 0.5; hybrid tech fail > 1%; post-test student
    failures > 1%; step-2 old_log_prob / update_actor ms per token > 1.3x step 1;
  - per-checkpoint line, validation and four-quarter summaries with Route A-2 metrics, including
    visible tokens per teacher turn and teacher turns per dialogue (inbox #6; turns ma5 < 5 is
    flagged, not a stop), and G for teaching-gate-passing dialogues and for all dialogues;
  - inbox #8: after step 30 is logged and its checkpoint verified, stop if mean G (teaching-gate
    passing) over steps 26-30 is not >= 0.03 above steps 1-5 (monitor only, reward untouched).
Numbers only: no problem text, answers, dialogues or student responses are printed or written.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent.parent
PRO5000_DIR = CODE_ROOT / "training" / "a_group_pro5000"
for p in (CODE_ROOT, PRO5000_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from training.routeA2_train.stage3_routea2_pilot import (  # noqa: E402
    SHM_GROUP_DIR,
    SIMPLE_ATTEMPTS,
    _mem_available_gb,
)

DEFAULT_LAMBDA_LEAK = 0.15
DEFAULT_LAMBDA_LEN = 0.15
DEFAULT_NORM_ADV_BY_STD = True
DEFAULT_ROUTEA_GATED_REBOUND_MAX = 0.25
DEFAULT_SPEEDUP = "off"
STEP60_MONITOR_STEP = 60
STEP60_MONITOR_FILE = "step60_monitor.json"
DEFAULT_CKPT_ROOT = SHM_GROUP_DIR / "t035_ckpt"
DEFAULT_DATA_FLOOR_GB = 20  # inbox #7: checkpoints live in shm; /data holds export + logs only
# inbox #8: at step 30, mean G of teaching-gate-passing dialogues over steps 26-30 must exceed
# steps 1-5 by >= 0.03, else stop (the step-30 checkpoint is already saved).
G_GAIN_CHECK_STEP = 30
G_GAIN_EARLY = (1, 5)
G_GAIN_LATE = (26, 30)
# inbox #10: the step-30 rule looks at G/W of teaching-gate-passing dialogues, threshold 0.05
G_GAIN_KEY = "wnorm_g_over_w"
G_GAIN_MIN_DELTA = 0.05
DEFAULT_REWARD_MODE = "weighted_norm"
DEFAULT_W_BAR = 4.192  # mean W over train.parquet (inbox #10), fixed before training
W_BAR_TOL = 5e-4
G_GAIN_FILE = "g_gain_check_30.json"
TURNS_MA5_FLAG = 5.0
MONITOR_POLL_S = 30.0
CKPT_FS_FLOOR_BYTES = 70 * 10**9  # one kept ckpt (~21 GB) + one being written + trainer's 20 GB margin
DEFAULT_TOTAL_STEPS = 100
DEFAULT_SAVE_FREQ = 5
DEFAULT_TEST_FREQ = 25
DEFAULT_KEEP_CKPTS = 1
DEFAULT_STUDENT_CONCURRENCY = 16
DEFAULT_STUDENT_CONCURRENCY_UNBATCHED = 32
DEFAULT_JUDGE_CONCURRENCY = 24
DEFAULT_JUDGE_CONCURRENCY_OFF = 16
DEFAULT_GRADER_CONCURRENCY = 32
DEFAULT_TUTOR_ROLLOUT_GPU_MEM_UTIL = 0.35
DEFAULT_TUTOR_ROLLOUT_GPU_MEM_UTIL_OFF = 0.58
DEFAULT_STUDENT_GPU_MEM_UTIL = 0.40
DEFAULT_STUDENT_GPU_MEM_UTIL_OFF = 0.90
DEFAULT_JUDGE_GPU_MEM_UTIL = 0.90
DEFAULT_STUDENT_MAX_NUM_SEQS = 256
DEFAULT_JUDGE_MAX_NUM_SEQS = 256
PILOT_STEP1_REF = {
    "teaching_any_rate": 0.867,
    "u_mean": 0.908,
    "posttest_student_failed": 0,
}
PILOT_STEP_SECONDS_REF = {2: 1249.7, 3: 1140.0}
T026_FORMAL_RUN = "t026_stage3_formal_20261126_140508"
RUN_PREFIX = "t035_stage4_formal_"
_RA2 = "eduardo/routeA2_"


def _load_numbered_json_dir(directory: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not directory.is_dir():
        return rows
    numbered: list[tuple[int, Path]] = []
    for p in directory.glob("*.json"):
        if p.stem.isascii() and p.stem.isdigit():
            numbered.append((int(p.stem), p))
    for _, p in sorted(numbered):
        try:
            rows.append(json.loads(p.read_text(encoding="utf-8")))
        except ValueError:
            pass
    return rows


def fresh_run_dir_ok(work: Path) -> bool:
    """A fresh run dir may only hold what run_stage4_formal.sh writes before Python starts."""
    if not work.exists():
        return True
    for p in work.iterdir():
        if p.name == "stage4.pid" or (p.name.startswith("stage4_") and p.name.endswith(".log")):
            continue
        return False
    return True


def find_latest_stage4_run(runs_dir: Path) -> Path:
    candidates = sorted(
        (p for p in runs_dir.glob(f"{RUN_PREFIX}*") if p.is_dir() and not p.is_symlink() and (p / "run_meta.json").is_file()),
        key=lambda p: p.name,
    )
    if not candidates:
        raise RuntimeError(f"找不到路线 A-2 阶段 4 运行目录 ({RUN_PREFIX}*): {runs_dir}")
    return candidates[-1]


def ckpt_dir_for(work: Path) -> Path:
    loc = work / "checkpoints_location.txt"
    if not loc.is_file():
        raise RuntimeError(f"缺少 checkpoints_location.txt: {work}")
    return Path(loc.read_text(encoding="utf-8").strip())


def load_t026_reference(base: Path) -> Dict[str, Dict[int, float]]:
    """T-026 formal per-step seconds and validation gated rate (reference only)."""
    run = base / "runs" / T026_FORMAL_RUN
    step_s: Dict[int, float] = {}
    for r in _load_numbered_json_dir(run / "step-statistics"):
        sec = r.get("metrics", {}).get("timing_s/step")
        if isinstance(r.get("step"), int) and isinstance(sec, (int, float)):
            step_s[int(r["step"])] = float(sec)
    val_gated: Dict[int, float] = {}
    for vr in _load_numbered_json_dir(run / "val-statistics"):
        g = vr.get("metrics", {}).get("eduardo/routeA_gated_rate")
        if isinstance(vr.get("step"), int) and isinstance(g, (int, float)):
            val_gated[int(vr["step"])] = float(g)
    return {"step_seconds": step_s, "val_gated": val_gated}


def a2_brief(metrics: Dict[str, Any]) -> Dict[str, float]:
    def f(k: str) -> float:
        v = metrics.get(_RA2 + k, 0.0)
        return float(v) if isinstance(v, (int, float)) else 0.0

    return {
        "reward_mean": f("reward_mean"),
        "g_mean": f("g_mean"),
        "g_std": f("g_std"),
        "g_median": f("g_median"),
        "leak_any_rate": f("gate_leak_any_rate"),
        "teaching_any_rate": f("gate_teaching_any_rate"),
        "both_rate": f("gate_both_rate"),
        "u_mean": f("u_mean"),
        "unterminated_think_turn_rate": f("unterminated_think_turn_rate"),
        "empty_visible_turn_rate": f("empty_visible_turn_rate"),
        "has_close_think_turn_rate": f("has_close_think_turn_rate"),
        "thinking_tokens_per_turn": f("thinking_tokens_per_turn"),
        "visible_tokens_per_turn": f("visible_tokens_per_turn"),
        "turns_per_dialogue": f("turns_per_dialogue"),
        "within_group_rg_r2": f("within_group_rg_r2"),
        "all_failed_simple_dialogues": f("simple_all_failed_dialogues"),
        # G over all dialogues: teaching-gate rejects get no post-test, counted as G = 0
        "g_all_mean": f("g_mean") * f("g_valid_rate"),
        "teaching_pass_rate": 1.0 - f("gate_teaching_any_rate"),
        "any_gate_pass_rate": 1.0 - f("gate_any_fail_rate"),
        # weighted_norm (inbox #10)
        "wnorm_g_mean": f("wnorm_g_mean"),
        "wnorm_g_over_w": f("wnorm_g_over_w_mean"),
        "wnorm_g_over_w_all": f("wnorm_g_over_w_mean") * f("wnorm_valid_rate"),
        "wnorm_w_mean": f("wnorm_w_mean"),
        "wnorm_raw_score_mean": f("wnorm_raw_score_mean"),
        "wnorm_score_over_wbar_mean": f("wnorm_score_over_wbar_mean"),
        "wnorm_w_bar": f("wnorm_w_bar"),
    }


def train_w_stats(train_parquet: Path) -> Dict[str, Any]:
    """Variant counts and mean W over train.parquet (CPU; numbers only)."""
    import pandas as pd

    from training.routeA_reward.simple_reward import wnorm_weight

    df = pd.read_parquet(train_parquet)
    counts: Dict[int, int] = {}
    w_tot = []
    for i in range(len(df)):
        ei = df.iloc[i]["extra_info"]
        ei = dict(ei) if isinstance(ei, dict) else json.loads(str(ei))
        raw = ei.get("variants")
        vs = json.loads(raw) if isinstance(raw, str) else list(raw)
        counts[len(vs)] = counts.get(len(vs), 0) + 1
        w_tot.append(sum(wnorm_weight(int(v["n_correct_hybrid"])) for v in vs))
    return {"problems": len(df), "variant_counts": dict(sorted(counts.items())), "w_mean": sum(w_tot) / len(w_tot)}


def _window_mean(table: List[Dict[str, Any]], lo: int, hi: int, key: str) -> Optional[float]:
    vals = [float(r[key]) for r in table if isinstance(r.get("step"), int) and lo <= r["step"] <= hi]
    return (sum(vals) / len(vals)) if len(vals) == hi - lo + 1 else None


def g_gain_check(table: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Inbox #8/#10 rule on steps 1-5 vs 26-30 (G/W, teaching-gate passing); None until all ten steps are logged."""
    keys = (G_GAIN_KEY, "wnorm_g_over_w_all", "g_mean", "g_all_mean", "teaching_pass_rate", "any_gate_pass_rate",
            "u_mean", "thinking_tokens_per_turn")
    early = {k: _window_mean(table, *G_GAIN_EARLY, k) for k in keys}
    late = {k: _window_mean(table, *G_GAIN_LATE, k) for k in keys}
    if early[G_GAIN_KEY] is None or late[G_GAIN_KEY] is None:
        return None
    delta = late[G_GAIN_KEY] - early[G_GAIN_KEY]
    return {
        "step": G_GAIN_CHECK_STEP,
        "key": G_GAIN_KEY,
        "g_teaching_ok_early_1_5": round(early[G_GAIN_KEY], 6),
        "g_teaching_ok_late_26_30": round(late[G_GAIN_KEY], 6),
        "delta": round(delta, 6),
        "min_delta": G_GAIN_MIN_DELTA,
        "passed": delta >= G_GAIN_MIN_DELTA - 1e-12,
        "early_1_5": {k: round(v, 6) for k, v in early.items()},
        "late_26_30": {k: round(v, 6) for k, v in late.items()},
    }


def evaluate_g_gain_if_due(work: Path, t026_step_s: Dict[int, float]) -> Optional[Dict[str, Any]]:
    """Run the step-30 G check once, after step 30 is logged AND its checkpoint is verified."""
    out = work / G_GAIN_FILE
    if out.is_file():
        return json.loads(out.read_text(encoding="utf-8"))
    if not (work / f"ckpt-verified-{G_GAIN_CHECK_STEP}.json").is_file():
        return None
    res = g_gain_check(build_step_table(work, t026_step_s))
    if res is None:
        return None
    res["checked_at"] = time.time()
    res["ckpt_verified_step30"] = True
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    return res


def format_g_gain(res: Dict[str, Any]) -> List[str]:
    e, l = res["early_1_5"], res["late_26_30"]
    lines = [
        f"g_gain_check_step30: passed={res['passed']} {res.get('key', 'g_mean')}(teaching_ok) 1-5={res['g_teaching_ok_early_1_5']:.4f} "
        f"26-30={res['g_teaching_ok_late_26_30']:.4f} delta={res['delta']:+.4f} (min {res['min_delta']})"
    ]
    for tag, w in (("1-5", e), ("26-30", l)):
        lines.append(
            f"g_gain_window_{tag}: teaching_pass={w['teaching_pass_rate']:.4f} any_gate_pass={w['any_gate_pass_rate']:.4f} "
            f"G/W_all={w.get('wnorm_g_over_w_all', 0.0):.4f} G_simple_all={w['g_all_mean']:.4f} "
            f"u={w['u_mean']:.4f} think_tok_turn={w['thinking_tokens_per_turn']:.1f}"
        )
    return lines


def evaluate_step60_monitor_if_due(work: Path, t026_step_s: Dict[int, float]) -> Optional[Dict[str, Any]]:
    """Log a one-time monitoring summary at step 60 (never stops training)."""
    out = work / STEP60_MONITOR_FILE
    if out.is_file():
        return json.loads(out.read_text(encoding="utf-8"))
    if not (work / "step-statistics" / f"{STEP60_MONITOR_STEP}.json").is_file():
        return None
    table = build_step_table(work, t026_step_s)
    keys = (G_GAIN_KEY, "wnorm_g_over_w_all", "teaching_pass_rate", "leak_any_rate",
            "u_mean", "thinking_tokens_per_turn", "visible_tokens_per_turn", "turns_per_dialogue")
    w_post = {k: _window_mean(table, 31, 35, k) for k in keys}
    w_60 = {k: _window_mean(table, 56, 60, k) for k in keys}
    if w_60[G_GAIN_KEY] is None:
        return None
    res = {
        "step": STEP60_MONITOR_STEP,
        "window_31_35": {k: round(v, 6) for k, v in w_post.items() if v is not None},
        "window_56_60": {k: round(v, 6) for k, v in w_60.items() if v is not None},
        "checked_at": time.time(),
    }
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    return res


def wait_trainer_with_g_check(
    proc: Any,
    work: Path,
    t026_step_s: Dict[int, float],
    stop_fn: Any,
    poll_s: float = MONITOR_POLL_S,
    sleep_fn: Any = time.sleep,
    skip_g_gain_stop: bool = False,
) -> tuple[int, Optional[Dict[str, Any]]]:
    """Wait for the trainer; stop it (via stop_fn) right after a failed step-30 G check unless skipped."""
    checked: Optional[Dict[str, Any]] = None
    step60_logged = (work / STEP60_MONITOR_FILE).is_file()
    while True:
        rc = proc.poll()
        if checked is None:
            checked = evaluate_g_gain_if_due(work, t026_step_s)
            if checked is not None:
                for ln in format_g_gain(checked):
                    print(f"[monitor] {ln}", flush=True)
                if (
                    not skip_g_gain_stop
                    and not checked["passed"]
                    and rc is None
                    and not (work / "g_gain_stop_done.json").is_file()
                ):
                    print(f"[monitor] 第 30 步 {G_GAIN_KEY} 没涨够 {G_GAIN_MIN_DELTA}，检查点已存好，停训练（收件箱第 8、10 条）", flush=True)
                    stop_fn(proc)
                    (work / "g_gain_stop_done.json").write_text(json.dumps({"stopped_at": time.time()}), encoding="utf-8")
                    return -1, checked
        if not step60_logged:
            m60 = evaluate_step60_monitor_if_due(work, t026_step_s)
            if m60 is not None:
                step60_logged = True
                w60 = m60["window_56_60"]
                print(
                    f"[monitor] step60_window_56_60: G/W_teach_ok={w60.get(G_GAIN_KEY, 0.0):.4f} "
                    f"G/W_all={w60.get('wnorm_g_over_w_all', 0.0):.4f} "
                    f"teach_pass={w60.get('teaching_pass_rate', 0.0):.4f} "
                    f"leak={w60.get('leak_any_rate', 0.0):.4f} "
                    f"u={w60.get('u_mean', 0.0):.4f} "
                    f"think_tok_turn={w60.get('thinking_tokens_per_turn', 0.0):.1f}",
                    flush=True,
                )
        if rc is not None:
            return int(rc), checked
        sleep_fn(poll_s)


def build_student_cmd(
    py_exe: Path,
    *,
    student_model: Path,
    student_name: str,
    port: int,
    access_cfg: Path,
    gpu_mem_util: float = DEFAULT_STUDENT_GPU_MEM_UTIL,
    max_num_seqs: int = DEFAULT_STUDENT_MAX_NUM_SEQS,
    use_numactl: bool = True,
    enable_sleep_mode: bool = True,
) -> list[str]:
    """Build vLLM launch command for Student TP=1 replica (optionally with sleep mode)."""
    cmd: list[str] = []
    if use_numactl:
        cmd.extend(["numactl", "--cpunodebind=0", "--membind=0"])
    cmd.extend([
        str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(student_model), "--served-model-name", student_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--gpu-memory-utilization", f"{float(gpu_mem_util):.2f}",
        "--max-model-len", "32768", "--max-num-seqs", str(int(max_num_seqs)),
        "--tensor-parallel-size", "1", "--data-parallel-size", "1",
    ])
    if enable_sleep_mode:
        cmd.append("--enable-sleep-mode")
    cmd.extend([
        "--enable-chunked-prefill", "--enable-prefix-caching",
        "--log-config-file", str(access_cfg),
    ])
    return cmd


def resolve_speedup_plan(
    *,
    speedup: str = DEFAULT_SPEEDUP,
    tutor_rollout_gpu_mem_util: Optional[float] = None,
    student_gpu_mem_util: Optional[float] = None,
    student_concurrency: Optional[int] = None,
    judge_concurrency: Optional[int] = None,
    grader_concurrency: Optional[int] = None,
    judge_batch_n: Optional[bool] = None,
    student_batch_n: Optional[bool] = None,
    no_batch_n: bool = False,
) -> Dict[str, Any]:
    """Resolve topology, GPU memory fractions, sleep mode, and batch-n under ``--speedup off|v2``."""
    if speedup not in ("off", "v2"):
        raise ValueError(f"unsupported speedup={speedup!r}")
    is_v2 = speedup == "v2"
    jb_default = True if is_v2 else False
    sb_default = True if is_v2 else False
    jb = (jb_default if judge_batch_n is None else bool(judge_batch_n)) and (not no_batch_n)
    sb = (sb_default if student_batch_n is None else bool(student_batch_n)) and (not no_batch_n)
    tutor_mem = float(
        tutor_rollout_gpu_mem_util
        if tutor_rollout_gpu_mem_util is not None
        else (DEFAULT_TUTOR_ROLLOUT_GPU_MEM_UTIL if is_v2 else DEFAULT_TUTOR_ROLLOUT_GPU_MEM_UTIL_OFF)
    )
    stu_mem = float(
        student_gpu_mem_util
        if student_gpu_mem_util is not None
        else (DEFAULT_STUDENT_GPU_MEM_UTIL if is_v2 else DEFAULT_STUDENT_GPU_MEM_UTIL_OFF)
    )
    stu_conc = int(
        student_concurrency
        if student_concurrency is not None
        else (DEFAULT_STUDENT_CONCURRENCY if (is_v2 and sb) else DEFAULT_STUDENT_CONCURRENCY_UNBATCHED)
    )
    jud_conc = int(
        judge_concurrency
        if judge_concurrency is not None
        else (DEFAULT_JUDGE_CONCURRENCY if is_v2 else DEFAULT_JUDGE_CONCURRENCY_OFF)
    )
    grd_conc = int(grader_concurrency if grader_concurrency is not None else DEFAULT_GRADER_CONCURRENCY)
    if is_v2:
        tutor_gpus = [0, 1, 2, 3]
        student_gpus = [0, 1]
        judge_gpus: Any = [[4, 5], [6, 7]]
        judge_replicas = 2
        mode = "8gpu_colocated_dual_judge_v2"
    else:
        tutor_gpus = [0, 1, 2, 3]
        student_gpus = [4, 6]
        judge_gpus = [5, 7]
        judge_replicas = 1
        mode = "8gpu"
    return {
        "speedup": speedup,
        "is_v2": is_v2,
        "layout_mode": mode,
        "tutor_gpus": tutor_gpus,
        "student_gpus": student_gpus,
        "judge_gpus": judge_gpus,
        "judge_replicas": judge_replicas,
        "all_gpus": [0, 1, 2, 3, 4, 5, 6, 7],
        "tutor_rollout_gpu_mem_util": tutor_mem,
        "student_gpu_mem_util": stu_mem,
        "judge_gpu_mem_util": DEFAULT_JUDGE_GPU_MEM_UTIL,
        "student_sleep_mode": is_v2,
        "judge_batch_n": jb,
        "student_batch_n": sb,
        "judge_n": 3 if jb else 1,
        "student_posttest_n_single": 8 if sb else 1,
        "student_concurrency": stu_conc,
        "judge_concurrency": jud_conc,
        "grader_max_concurrency": grd_conc,
    }


def build_trainer_launch_config(
    *,
    pcfg_mod: Any,
    build_trainer_env_fn: Any,
    base: Path,
    work: Path,
    ckpt_dir: Path,
    raytmp: Path,
    repo: Path,
    tutor_model: Path,
    student_name: str,
    interaction: Path,
    student_api_base: str,
    judge_api_base: str,
    student_ctrl_urls: list[str],
    plan: Dict[str, Any],
    layout: Dict[str, Any],
    data_dir: Path,
    total_steps: int,
    save_freq: int,
    test_freq: int,
    resume_step: Optional[int],
    reward_mode: str,
    lambda_leak: float,
    lambda_len: float,
    w_bar: float,
    norm_adv_by_std: bool,
    gated_rebound_max: float = DEFAULT_ROUTEA_GATED_REBOUND_MAX,
    check_step1_judge: bool = False,
    ckpt_hint: int = 20_000_000_000,
    code_root: Path = CODE_ROOT,
) -> tuple[list[str], dict[str, str], Path]:
    """Build ``(overrides, trainer_env, conv_dir)`` for Stage 4 under ``speedup=off|v2``."""
    conv_dir = work / "eduardo_conversations"
    need_step2_gate = resume_step is None or resume_step < 2
    tutor_gpus = plan["tutor_gpus"]
    student_gpus = plan["student_gpus"]
    all_gpus = plan["all_gpus"]
    overrides = pcfg_mod.build_overrides(
        base=base,
        work=work,
        ckpt_dir=ckpt_dir,
        raytmp=raytmp,
        student_name=student_name,
        interaction=interaction,
        total_steps=total_steps,
        save_freq=save_freq,
        test_freq=test_freq,
        tutor_gpus=len(tutor_gpus),
        optimizer_offload=True,
        student_concurrency=plan["student_concurrency"],
        judge_concurrency=plan["judge_concurrency"],
        max_actor_ckpt_to_keep=DEFAULT_KEEP_CKPTS,
        resume_step=resume_step,
        reward_mode=reward_mode,
        data_dir=data_dir,
        theta_scale=0.25,
        ladder_num_climbs=8,
        grader_max_concurrency=plan["grader_max_concurrency"],
        lambda_leak=lambda_leak,
        lambda_len=lambda_len,
        simple_total_attempts=SIMPLE_ATTEMPTS,
        wnorm_w_bar=w_bar,
        norm_adv_by_std_in_grpo=norm_adv_by_std,
        tutor_rollout_gpu_mem_util=plan["tutor_rollout_gpu_mem_util"],
        num_judge_replicas=plan["judge_replicas"],
        num_student_replicas=len(student_gpus),
        judge_batch_n=plan["judge_batch_n"],
        student_batch_n=plan["student_batch_n"],
        eduardo_conv_dir=str(conv_dir),
        code_root=code_root,
    )
    trainer_env = build_trainer_env_fn(
        base=base,
        work=work,
        ckpt_dir=ckpt_dir,
        raytmp=raytmp,
        tutor_gpus=tutor_gpus,
        all_gpus=all_gpus,
        student_gpus=student_gpus,
        layout=layout,
        repo=repo,
        tutor_model=tutor_model,
        student_api_base=student_api_base,
        judge_api_base=judge_api_base,
        start_step=resume_step or 0,
        total_steps=total_steps,
        save_freq=save_freq,
        test_freq=test_freq,
        max_ckpt_keep=DEFAULT_KEEP_CKPTS,
        check_step1_judge=bool(check_step1_judge),
        check_step2_ratio=need_step2_gate,
        experiment="routeA2-t035-stage4",
        ckpt_hint=ckpt_hint,
    )
    trainer_env.update(
        {
            "PYTHONPATH": f"{code_root}:{code_root / 'training' / 'a_group_pro5000'}:{repo}",
            "PRO5000_REWARD_MODE": reward_mode,
            "PRO5000_WNORM_W_BAR": str(w_bar),
            "PRO5000_DATA_DIR": str(data_dir),
            "PRO5000_THETA_SCALE": "0.25",
            "PRO5000_LADDER_CLIMBS": "8",
            "PRO5000_GRADER_CONC": str(plan["grader_max_concurrency"]),
            "PRO5000_LAMBDA_LEAK": str(lambda_leak),
            "PRO5000_NORM_ADV_BY_STD": "1" if norm_adv_by_std else "0",
            "PRO5000_LAMBDA_LEN": str(lambda_len),
            "PRO5000_SIMPLE_ATTEMPTS": str(SIMPLE_ATTEMPTS),
            "ROUTEA_STEP_METRICS_DIR": str(work / "routeA-metrics"),
            "PRO5000_ROUTEA_ENFORCE_GATES": "1",
            "PRO5000_ROUTEA_GATED_REBOUND_MAX": str(gated_rebound_max),
        }
    )
    if plan["is_v2"]:
        trainer_env.update(
            {
                "PRO5000_TUTOR_ROLLOUT_GPU_MEM_UTIL": str(plan["tutor_rollout_gpu_mem_util"]),
                "PRO5000_JUDGE_REPLICAS": str(plan["judge_replicas"]),
                "PRO5000_JUDGE_BATCH_N": "1" if plan["judge_batch_n"] else "0",
                "PRO5000_STUDENT_BATCH_N": "1" if plan["student_batch_n"] else "0",
                "PRO5000_STUDENT_CTRL_URLS": ",".join(student_ctrl_urls),
                "PRO5000_STUDENT_GPUS": ",".join(map(str, student_gpus)),
            }
        )
    return overrides, trainer_env, conv_dir


def build_judge_cmd(
    py_exe: Path,
    *,
    judge_model: Path,
    port: int,
    access_cfg: Path,
    gpu_mem_util: float = DEFAULT_JUDGE_GPU_MEM_UTIL,
    max_num_seqs: int = DEFAULT_JUDGE_MAX_NUM_SEQS,
) -> list[str]:
    """Build vLLM launch command for Judge TP=2 replica."""
    return [
        str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(judge_model), "--served-model-name", "judge-local",
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--gpu-memory-utilization", f"{float(gpu_mem_util):.2f}",
        "--max-model-len", "32768", "--max-num-seqs", str(int(max_num_seqs)),
        "--tensor-parallel-size", "2", "--data-parallel-size", "1",
        "--enable-chunked-prefill", "--enable-prefix-caching",
        "--log-config-file", str(access_cfg),
    ]


def step_brief(row: Dict[str, Any], t026_step_s: Dict[int, float], recent_secs: List[float], recent_t026: List[float]) -> Dict[str, Any]:
    ram = row.get("routeA_metrics", {}).get("metrics", {})
    rg = row.get("routeA_gates", {})
    gb = row.get("gen_breakdown") or {}
    sec = row.get("metrics", {}).get("timing_s/step")
    gen_sec = gb.get("gen_total_s")
    if gen_sec is None:
        gen_sec = row.get("metrics", {}).get("timing_s/gen")
    avg5 = (sum(recent_secs) / len(recent_secs)) if recent_secs else None
    avg5_t026 = (sum(recent_t026) / len(recent_t026)) if recent_t026 and len(recent_t026) == len(recent_secs) else None
    return {
        "step": row.get("step"),
        "step_seconds": sec,
        "gen_seconds": gen_sec,
        "tutor_gen_wall_s": gb.get("tutor_gen_wall_s"),
        "tutor_gen_ratio_of_gen": gb.get("tutor_gen_ratio_of_gen"),
        "tutor_gen_calls": gb.get("tutor_gen_calls"),
        "student_interaction_wall_s": gb.get("student_interaction_wall_s"),
        "avg5_s": round(avg5, 1) if avg5 is not None else None,
        "avg5_ratio_t026": round(avg5 / avg5_t026, 4) if (avg5 and avg5_t026) else None,
        "hybrid_llm_calls": int(round(ram.get("eduardo/routeA_grader_llm_calls_total", 0.0))),
        "hybrid_tech_failed": int(round(ram.get("eduardo/routeA_grader_tech_failed_total", 0.0))),
        "posttest_student_failed": int(round(ram.get("eduardo/routeA_student_failed_total", 0.0))),
        "teaching_ma5": rg.get("gated_ma5"),
        "leak_ma5": rg.get("leak_ma5"),
        "gates_passed": rg.get("passed"),
        "disk_free_gb": row.get("disk_free_gb"),
        "student_sleep_wake_s": (row.get("student_sleep_wake") or {}).get("total_s"),
        "student_sleep_wake_ratio": (row.get("student_sleep_wake") or {}).get("ratio_of_step"),
        **a2_brief(ram),
    }


def build_step1_pilot_comparison(table: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Compare Step 1 (from base) side-by-side against T-035 Stage 3 pilot Step 1."""
    s1 = next((r for r in table if r.get("step") == 1), None)
    if s1 is None:
        return None
    teach_rej = float(s1.get("teaching_any_rate", 0.0))
    u_val = float(s1.get("u_mean", 0.0))
    stu_fail = int(s1.get("posttest_student_failed", 0))
    diff_pp = round((teach_rej - PILOT_STEP1_REF["teaching_any_rate"]) * 100.0, 2)
    return {
        "teaching_any_rate": teach_rej,
        "pilot_ref_teaching_any_rate": PILOT_STEP1_REF["teaching_any_rate"],
        "teaching_diff_pp": diff_pp,
        "within_10pp": abs(diff_pp) <= 10.0,
        "u_mean": u_val,
        "pilot_ref_u_mean": PILOT_STEP1_REF["u_mean"],
        "posttest_student_failed": stu_fail,
        "pilot_ref_posttest_student_failed": PILOT_STEP1_REF["posttest_student_failed"],
        "gen_seconds": s1.get("gen_seconds"),
        "tutor_gen_wall_s": s1.get("tutor_gen_wall_s"),
        "tutor_gen_ratio_of_gen": s1.get("tutor_gen_ratio_of_gen"),
    }


def build_speed_comparison(table: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Compare steps 2-3 step seconds against T-035 Stage 3 pilot (1249.7s, 1140.0s)."""
    by_step = {
        int(r["step"]): float(r["step_seconds"])
        for r in table
        if isinstance(r.get("step"), int) and isinstance(r.get("step_seconds"), (int, float))
    }
    matched = [s for s in sorted(PILOT_STEP_SECONDS_REF) if s in by_step]
    if not matched:
        return None
    cur_avg = sum(by_step[s] for s in matched) / len(matched)
    ref_avg = sum(PILOT_STEP_SECONDS_REF[s] for s in matched) / len(matched)
    speedup_pct = ((ref_avg - cur_avg) / ref_avg) * 100.0 if ref_avg > 0 else 0.0
    return {
        "steps_compared": matched,
        "per_step": {
            str(s): {
                "current_s": round(by_step[s], 2),
                "pilot_ref_s": PILOT_STEP_SECONDS_REF[s],
                "speedup_pct": round(((PILOT_STEP_SECONDS_REF[s] - by_step[s]) / PILOT_STEP_SECONDS_REF[s]) * 100.0, 2),
            }
            for s in matched
        },
        "current_avg_s": round(cur_avg, 2),
        "pilot_ref_avg_s": round(ref_avg, 2),
        "speedup_pct": round(speedup_pct, 2),
        "meets_20pct": speedup_pct >= 20.0,
        "slower_than_pilot": cur_avg > ref_avg,
    }


def summarize_conv_disk(conv_dir: Path) -> Dict[str, Any]:
    if not conv_dir.is_dir():
        return {"files": 0, "lines": 0, "bytes": 0}
    files = [p for p in sorted(conv_dir.glob("*.jsonl")) if not p.is_symlink() and p.is_file()]
    lines = 0
    total_bytes = 0
    for p in files:
        total_bytes += p.stat().st_size
        try:
            with p.open("r", encoding="utf-8") as f:
                lines += sum(1 for _ in f)
        except OSError:
            pass
    return {"files": len(files), "lines": lines, "bytes": total_bytes}


def build_step_table(work: Path, t026_step_s: Dict[int, float]) -> List[Dict[str, Any]]:
    rows = _load_numbered_json_dir(work / "step-statistics")
    secs: Dict[int, float] = {}
    out: List[Dict[str, Any]] = []
    for r in rows:
        st = r.get("step")
        if not isinstance(st, int):
            continue
        sec = r.get("metrics", {}).get("timing_s/step")
        if isinstance(sec, (int, float)):
            secs[st] = float(sec)
        window = [s for s in range(max(1, st - 4), st + 1) if s in secs]
        out.append(
            step_brief(
                r,
                t026_step_s,
                [secs[s] for s in window],
                [t026_step_s[s] for s in window if s in t026_step_s],
            )
        )
    for i, row in enumerate(out):
        recent = [float(x["turns_per_dialogue"]) for x in out[max(0, i - 4): i + 1]]
        row["turns_ma5"] = round(sum(recent) / len(recent), 4)
        row["turns_ma5_lt5"] = row["turns_ma5"] < TURNS_MA5_FLAG
    return out


def quarter_averages(table: List[Dict[str, Any]], total_steps: int) -> Dict[str, Dict[str, float]]:
    keys = (
        "teaching_any_rate", "leak_any_rate", "both_rate", "g_mean", "g_std", "g_median", "u_mean",
        "unterminated_think_turn_rate", "empty_visible_turn_rate", "thinking_tokens_per_turn",
        "visible_tokens_per_turn", "turns_per_dialogue", "reward_mean", "within_group_rg_r2",
        "wnorm_g_over_w", "wnorm_g_over_w_all", "wnorm_w_mean", "wnorm_raw_score_mean",
    )
    q = max(1, total_steps // 4)
    out: Dict[str, Dict[str, float]] = {}
    for i in range(4):
        lo, hi = i * q + 1, (i + 1) * q if i < 3 else total_steps
        seg = [r for r in table if isinstance(r.get("step"), int) and lo <= r["step"] <= hi]
        if seg:
            out[f"{lo}-{hi}"] = {k: round(sum(float(r[k]) for r in seg) / len(seg), 4) for k in keys}
    return out


def summarize_stage4(work: Path, base: Path, layout: Dict[str, Any], total_steps: int, extra: Dict[str, Any]) -> Dict[str, Any]:
    ref = load_t026_reference(base)
    table = build_step_table(work, ref["step_seconds"])
    vals = []
    for vr in _load_numbered_json_dir(work / "val-statistics"):
        st = vr.get("step")
        vals.append(
            {
                "step": st,
                "n_rollouts": vr.get("n_rollouts", 0),
                **a2_brief(vr.get("metrics", {})),
                "any_fail_rate": float(vr.get("metrics", {}).get(_RA2 + "gate_any_fail_rate", 0.0) or 0.0),
                "t026_val_gated": ref["val_gated"].get(st) if isinstance(st, int) else None,
            }
        )
    secs = [float(r["step_seconds"]) for r in table if isinstance(r.get("step_seconds"), (int, float))]
    return {
        "status": "STAGE4_FORMAL_DONE",
        "rc": 0,
        "work_dir": str(work),
        "layout": layout,
        "total_steps": total_steps,
        "steps_completed": table[-1]["step"] if table else 0,
        "total_training_hours": round(sum(secs) / 3600.0, 2) if secs else 0.0,
        "avg_step_s": round(sum(secs) / len(secs), 2) if secs else 0.0,
        "steps": table,
        "checkpoint_lines": [r for r in table if isinstance(r.get("step"), int) and r["step"] % DEFAULT_SAVE_FREQ == 0],
        "val": vals,
        "quarters": quarter_averages(table, total_steps),
        "step1_pilot_comparison": build_step1_pilot_comparison(table),
        "speed_comparison": build_speed_comparison(table),
        "conversation_disk": summarize_conv_disk(work / "eduardo_conversations"),
        "post_run_disk_free_gb": round(shutil.disk_usage("/data" if Path("/data").exists() else work).free / 1e9, 2),
        **extra,
    }


def format_reward_cols(r: Dict[str, Any]) -> str:
    """R is already divided by W-bar in weighted_norm mode; raw R = R * W-bar."""
    return (
        f"R/Wbar={r['reward_mean']:.4f} R_raw={r.get('wnorm_raw_score_mean', 0.0):.4f} "
        f"G/W_teach_ok={r.get('wnorm_g_over_w', 0.0):.4f} G/W_all={r.get('wnorm_g_over_w_all', 0.0):.4f} "
        f"G_w_teach_ok={r.get('wnorm_g_mean', 0.0):.4f} W={r.get('wnorm_w_mean', 0.0):.3f} Wbar={r.get('wnorm_w_bar', 0.0):.3f} "
        f"G_simple_teach_ok={r['g_mean']:.4f} G_simple_all={r['g_all_mean']:.4f}"
    )


def format_step_line(r: Dict[str, Any]) -> str:
    """One line per training step (inbox #9 item 4: paste step 1 for review)."""
    gen_part = ""
    if r.get("gen_seconds") is not None or r.get("tutor_gen_wall_s") is not None:
        gen_part = (
            f" gen_s={r.get('gen_seconds')} tutor_gen_s={r.get('tutor_gen_wall_s')}"
            f" stu_inter_s={r.get('student_interaction_wall_s')} sw_s={r.get('student_sleep_wake_s')}"
        )
    return (
        f"step{r['step']}: {r['step_seconds']}s{gen_part} {format_reward_cols(r)} teach_rej={r['teaching_any_rate']:.4f} "
        f"leak={r['leak_any_rate']:.4f} both={r['both_rate']:.4f} u={r['u_mean']:.4f} "
        f"unterm={r['unterminated_think_turn_rate']:.4f} close_think={r['has_close_think_turn_rate']:.4f} "
        f"think_tok_turn={r['thinking_tokens_per_turn']:.1f} vis_tok_turn={r['visible_tokens_per_turn']:.1f} "
        f"turns_dlg={r['turns_per_dialogue']:.2f} rg_r2={r['within_group_rg_r2']:.4f} "
        f"all_failed_dlgs={int(r['all_failed_simple_dialogues'])} hybrid_llm={r['hybrid_llm_calls']} "
        f"hybrid_fail={r['hybrid_tech_failed']} post_stu_fail={r['posttest_student_failed']} gates={r['gates_passed']}"
    )


def format_ckpt_line(r: Dict[str, Any]) -> str:
    return (
        f"ckpt_step{r['step']}: avg5_s={r['avg5_s']} ratio_t026={r['avg5_ratio_t026']} {format_reward_cols(r)} "
        f"leak={r['leak_any_rate']:.4f} teach_rej={r['teaching_any_rate']:.4f} "
        f"u={r['u_mean']:.4f} unterm={r['unterminated_think_turn_rate']:.4f} think_tok_turn={r['thinking_tokens_per_turn']:.1f} "
        f"vis_tok_turn={r['visible_tokens_per_turn']:.1f} turns_dlg={r['turns_per_dialogue']:.2f} turns_ma5={r.get('turns_ma5')}"
        f"{' FLAG_TURNS_MA5_LT5' if r.get('turns_ma5_lt5') else ''} "
        f"rg_r2={r['within_group_rg_r2']:.4f} hybrid_llm={r['hybrid_llm_calls']} disk_gb={r['disk_free_gb']}"
    )


def print_fixed_summary(summary: Dict[str, Any]) -> None:
    table = summary.get("steps", [])
    print(f"status: {summary['status']}")
    print(f"rc: {summary['rc']}")
    print(f"calls: {sum(int(r.get('hybrid_llm_calls', 0)) for r in table)}")
    print(f"failures: {sum(int(r.get('hybrid_tech_failed', 0)) + int(r.get('posttest_student_failed', 0)) for r in table)}")
    print(f"steps_completed: {summary.get('steps_completed')}")
    print(f"total_training_hours: {summary.get('total_training_hours')}")
    print(f"avg_step_s: {summary.get('avg_step_s')}")
    print(f"export_sha256_file: {summary.get('export_step100_sha256_file')}")
    print(f"export_file_count: {summary.get('export_file_count')}")
    print(f"post_run_disk_free_gb: {summary.get('post_run_disk_free_gb')}")
    for r in summary.get("checkpoint_lines", []):
        print(format_ckpt_line(r))
    for v in summary.get("val", []):
        print(
            f"val_step{v['step']}: n={v['n_rollouts']} G={v['g_mean']:.4f} teach_rej={v['teaching_any_rate']:.4f} "
            f"leak={v['leak_any_rate']:.4f} any_fail={v['any_fail_rate']:.4f} u={v['u_mean']:.4f} "
            f"think_tok_turn={v['thinking_tokens_per_turn']:.1f} vis_tok_turn={v['visible_tokens_per_turn']:.1f} "
            f"turns_dlg={v['turns_per_dialogue']:.2f} t026_val_gated={v['t026_val_gated']}"
        )
    for seg, vals in summary.get("quarters", {}).items():
        print(f"quarter_{seg}: {json.dumps(vals, separators=(',', ':'))}")
    if summary.get("g_gain_check"):
        for ln in format_g_gain(summary["g_gain_check"]):
            print(ln)
    print(f"checkpoints_kept: {summary.get('checkpoints_kept')}")
    if summary.get("step1_pilot_comparison"):
        print(f"step1_pilot_comparison: {json.dumps(summary['step1_pilot_comparison'], separators=(',', ':'))}")
    if summary.get("speed_comparison"):
        print(f"speed_comparison: {json.dumps(summary['speed_comparison'], separators=(',', ':'))}")
    if summary.get("conversation_disk"):
        print(f"conversation_disk: {json.dumps(summary['conversation_disk'], separators=(',', ':'))}")
    for r in table:
        print(format_step_line(r))


def format_status(base: Path, run_dir: Optional[Path]) -> str:
    work = run_dir.resolve() if run_dir is not None else find_latest_stage4_run(base / "runs")
    meta = json.loads((work / "run_meta.json").read_text(encoding="utf-8")) if (work / "run_meta.json").is_file() else {}
    total = int(meta.get("total_steps", DEFAULT_TOTAL_STEPS))
    ref = load_t026_reference(base)
    table = build_step_table(work, ref["step_seconds"])
    latest = table[-1]["step"] if table else 0
    steady = [float(r["step_seconds"]) for r in table[1:] if isinstance(r.get("step_seconds"), (int, float))]
    eta = f"{max(0, total - latest) * (sum(steady) / len(steady)) / 3600.0:.2f}h" if steady else "N/A"
    ckpts = sorted(int(p.stem.split("-")[-1]) for p in work.glob("ckpt-verified-*.json") if p.stem.split("-")[-1].isdigit())
    du = shutil.disk_usage("/data" if Path("/data").exists() else base)
    lines = [
        f"=== T-035 阶段 4 进度 ({work.name}) λ_len={meta.get('layout', {}).get('lambda_len')} ===",
        f"最新步号: {latest} / {total} | 最近存盘: {('global_step_' + str(ckpts[-1])) if ckpts else '无'} | 预计剩余: {eta}",
        f"/data 剩余: {du.free / 1e9:.2f} GB",
    ]
    try:
        cdir = ckpt_dir_for(work)
        lines.append(f"检查点目录: {cdir} | 所在盘剩余 {shutil.disk_usage(cdir.parent).free / 1e9:.2f} GB | {_mem_available_gb()}")
    except (RuntimeError, OSError):
        pass
    shown = table[:1] + [r for r in table[-5:] if r["step"] != 1] if table else []
    for r in shown:
        lines.append(f"  {format_step_line(r)} teach_ma5={r['teaching_ma5']} leak_ma5={r['leak_ma5']}")
    for r in table:
        if r["step"] % DEFAULT_SAVE_FREQ == 0:
            lines.append("  " + format_ckpt_line(r))
    gfile = work / G_GAIN_FILE
    if gfile.is_file():
        lines.extend("  " + ln for ln in format_g_gain(json.loads(gfile.read_text(encoding="utf-8"))))
    else:
        lines.append(f"  g_gain_check_step30: 未到（第 {G_GAIN_CHECK_STEP} 步检查点核验后自动判）")
    try:
        gpu_csv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"], text=True, timeout=5
        )
        lines.append("GPU: " + " | ".join(ln.strip() for ln in gpu_csv.splitlines() if ln.strip()))
    except (OSError, subprocess.CalledProcessError):
        pass
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--tutor-model", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--total-steps", type=int, default=DEFAULT_TOTAL_STEPS)
    parser.add_argument("--save-freq", type=int, default=DEFAULT_SAVE_FREQ)
    parser.add_argument("--test-freq", type=int, default=DEFAULT_TEST_FREQ)
    parser.add_argument("--speedup", choices=("off", "v2"), default=DEFAULT_SPEEDUP)
    parser.add_argument("--tutor-rollout-gpu-mem-util", type=float, default=None)
    parser.add_argument("--student-gpu-mem-util", type=float, default=None)
    parser.add_argument("--student-concurrency", type=int, default=None)
    parser.add_argument("--judge-concurrency", type=int, default=None)
    parser.add_argument("--grader-concurrency", type=int, default=None)
    parser.add_argument("--judge-batch-n", dest="judge_batch_n", action="store_true", default=None)
    parser.add_argument("--no-judge-batch-n", dest="judge_batch_n", action="store_false")
    parser.add_argument("--student-batch-n", dest="student_batch_n", action="store_true", default=None)
    parser.add_argument("--no-student-batch-n", dest="student_batch_n", action="store_false")
    parser.add_argument("--no-batch-n", action="store_true")
    parser.add_argument("--gated-rebound-max", type=float, default=DEFAULT_ROUTEA_GATED_REBOUND_MAX)
    parser.add_argument("--check-step1-judge", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--lambda-leak", type=float, default=DEFAULT_LAMBDA_LEAK)
    parser.add_argument("--lambda-len", type=float, default=DEFAULT_LAMBDA_LEN)
    parser.add_argument("--norm-adv-by-std", dest="norm_adv_by_std_in_grpo", action="store_true", default=DEFAULT_NORM_ADV_BY_STD)
    parser.add_argument("--no-norm-adv-by-std", dest="norm_adv_by_std_in_grpo", action="store_false")
    parser.add_argument("--reward-mode", choices=("weighted_norm", "simple"), default=DEFAULT_REWARD_MODE)
    parser.add_argument("--w-bar", type=float, default=DEFAULT_W_BAR)
    parser.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--data-floor-gb", type=float, default=DEFAULT_DATA_FLOOR_GB)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)

    import pro5000_config as pcfg
    from stage2_pilot import default_base

    base = (args.base or default_base()).resolve()
    if args.status:
        print(format_status(base, args.run_dir))
        return 0

    from pro5000_trainer_entry import sleep_student_endpoints, verify_model_extra_checkpoint, write_json
    from stage1_collect import find_local_model
    from stage2_pilot import (
        base_subprocess_env,
        build_trainer_env,
        ensure_eduardo_repo,
        make_ray_tmp,
        pick_free_ports,
        terminate_pg,
        terminate_procs,
        verify_model_dir,
        wait_for_http_health,
        write_access_log_config,
        write_interaction_yaml,
    )
    from stage2_precheck import snapshot_gpus
    from stage3_formal import (
        STAGE3_CKPT_HINT_BYTES,
        export_hf_step,
        list_verified_checkpoints,
        prepare_resume_checkpoint,
        verify_stage3_gpus_clean,
    )
    from telemetry import Sampler
    from training.routeA_train.stage3_routea_formal import write_export_sha256_manifest
    from training.routeA2_train.stage3_routea2_pilot import verify_routea2_prereqs

    tutor_model = args.tutor_model or pcfg.TEACHER_MODEL_DEFAULT
    lambda_leak = float(args.lambda_leak)
    lambda_len = float(args.lambda_len)
    norm_adv_by_std = bool(args.norm_adv_by_std_in_grpo)
    reward_mode = str(args.reward_mode)
    w_bar = float(args.w_bar)
    py_exe = Path(sys.executable).resolve()
    data_dir = base / "data" / "routeA2_t035"
    prereq_info = verify_routea2_prereqs(base, tutor_model, data_dir)
    print(
        f"[preflight] math-verify={prereq_info['math-verify']} latex2sympy2-extended={prereq_info['latex2sympy2-extended']} "
        f"hg={prereq_info['hybrid_grader_sha256'][:8]} train={prereq_info['parquet_sha256']['train.parquet'][:8]} "
        f"reward={reward_mode} lambda_leak={lambda_leak} lambda_len={lambda_len} attempts={SIMPLE_ATTEMPTS} "
        f"w_bar={w_bar} norm_adv_by_std={norm_adv_by_std} dtype=bfloat16",
        flush=True,
    )
    if reward_mode == "weighted_norm":
        tw = train_w_stats(data_dir / "train.parquet")
        print(
            f"[preflight] train.parquet: problems={tw['problems']} variant_counts={tw['variant_counts']} "
            f"W_mean={tw['w_mean']:.6f} (fixed w_bar={w_bar})",
            flush=True,
        )
        if abs(tw["w_mean"] - w_bar) > W_BAR_TOL:
            print(f"STOP: 训练集 W 均值 {tw['w_mean']:.6f} 和固定的 w_bar={w_bar} 不符")
            return 3
        prereq_info["train_w_stats"] = tw

    free_bytes = shutil.disk_usage("/data").free
    print(f"[preflight] /data free = {free_bytes / 1e9:.2f} GB [floor={args.data_floor_gb} GB]", flush=True)
    if free_bytes < args.data_floor_gb * 1e9:
        print(f"STOP: /data 剩余低于 {args.data_floor_gb}G")
        return 3
    ckpt_root = args.ckpt_root.resolve()
    if not ckpt_root.parent.is_dir():
        print(f"STOP: 检查点上级目录不存在（不新建）: {ckpt_root.parent}")
        return 3
    ckpt_root.mkdir(mode=0o700, exist_ok=True)

    models_root = base / "models"
    if models_root.is_dir():
        for entry in sorted(models_root.iterdir()):
            if entry.is_symlink() and not entry.exists():
                raise RuntimeError(f"models 目录下存在失效软链接（节点若重启过请先恢复 /dev/shm）: {entry}")
    student_model = verify_model_dir(
        "Student",
        find_local_model(models_root, models_root / "Meta-Llama-3.1-8B-Instruct", ("llama-3.1-8b", "8b-instruct")),
    )
    judge_model = verify_model_dir(
        "Judge",
        find_local_model(models_root, models_root / "Qwen3.6-27B", ("qwen3.6-27b", "27b")),
    )
    repo = ensure_eduardo_repo(base)

    is_resume = bool(args.resume)
    if is_resume:
        work = args.run_dir.resolve() if args.run_dir else find_latest_stage4_run(base / "runs")
        ckpt_dir = ckpt_dir_for(work)
        resume_step = prepare_resume_checkpoint(work, ckpt_dir, world_size=4)
        prior = json.loads((work / "run_meta.json").read_text(encoding="utf-8"))
        for key, cur in (("reward_mode", reward_mode), ("w_bar", w_bar)):
            old = prior.get("layout", {}).get(key)
            if old is not None and old != cur:
                raise RuntimeError(f"续训的 {key}={cur} 和原运行 {old} 不一致")
        prior_lam = prior.get("layout", {}).get("lambda_len")
        if prior_lam is not None and float(prior_lam) != lambda_len:
            print(f"[resume] lambda_len 调整: {prior_lam} -> {lambda_len}", flush=True)
        print(f"[resume] 从 {ckpt_dir} 的 global_step_{resume_step} 续训", flush=True)
    else:
        if args.check_only and not args.run_dir:
            work = Path(tempfile.mkdtemp(dir=base / "tmp", prefix=".t035_s4_pf_"))
        else:
            work = args.run_dir.resolve() if args.run_dir else (base / "runs" / f"{RUN_PREFIX}{time.strftime('%Y%m%d_%H%M%S')}")
        if not fresh_run_dir_ok(work):
            raise RuntimeError(f"全新阶段 4 目录已存在非空文件: {work}（如要续训请加 --resume）")
        work.mkdir(mode=0o700, parents=True, exist_ok=True)
        ckpt_dir = ckpt_root / work.name
        ckpt_dir.mkdir(mode=0o700, exist_ok=True)
        (work / "checkpoints_location.txt").write_text(f"{ckpt_dir}\n", encoding="utf-8")
        resume_step = None

    ckpt_fs_free = shutil.disk_usage(ckpt_dir).free
    print(f"[preflight] ckpt_dir={ckpt_dir} free = {ckpt_fs_free / 1e9:.2f} GB; {_mem_available_gb()}", flush=True)
    if ckpt_fs_free < CKPT_FS_FLOOR_BYTES:
        print(f"STOP: {ckpt_dir} 所在盘剩余低于 70G")
        return 3

    plan = resolve_speedup_plan(
        speedup=str(args.speedup),
        tutor_rollout_gpu_mem_util=args.tutor_rollout_gpu_mem_util,
        student_gpu_mem_util=args.student_gpu_mem_util,
        student_concurrency=args.student_concurrency,
        judge_concurrency=args.judge_concurrency,
        grader_concurrency=args.grader_concurrency,
        judge_batch_n=args.judge_batch_n,
        student_batch_n=args.student_batch_n,
        no_batch_n=bool(args.no_batch_n),
    )
    tutor_gpus = plan["tutor_gpus"]
    student_gpus = plan["student_gpus"]
    judge_gpus = plan["judge_gpus"]
    all_gpus = plan["all_gpus"]
    layout = {
        "mode": plan["layout_mode"],
        "speedup": plan["speedup"],
        "tutor_gpus": tutor_gpus,
        "student_gpus": student_gpus,
        "judge_gpus": judge_gpus,
        "judge_tp": 2,
        "optimizer_offload": True,
        "student_concurrency": plan["student_concurrency"],
        "judge_concurrency": plan["judge_concurrency"],
        "grader_max_concurrency": plan["grader_max_concurrency"],
        "reward_mode": reward_mode,
        "w_bar": w_bar,
        "lambda_leak": lambda_leak,
        "lambda_len": lambda_len,
        "simple_total_attempts": SIMPLE_ATTEMPTS,
        "norm_adv_by_std_in_grpo": norm_adv_by_std,
        "gated_rebound_max": float(args.gated_rebound_max),
    }
    if plan["is_v2"]:
        layout.update(
            {
                "judge_replicas": plan["judge_replicas"],
                "tutor_rollout_gpu_mem_util": plan["tutor_rollout_gpu_mem_util"],
                "student_gpu_mem_util": plan["student_gpu_mem_util"],
                "student_sleep_mode": True,
                "judge_batch_n": plan["judge_batch_n"],
                "student_batch_n": plan["student_batch_n"],
            }
        )
    print(f"[preflight] 固定 8 卡布局 (speedup={plan['speedup']}): {layout}", flush=True)
    for sub in ("queue-metrics", "routeA-metrics", "val-statistics", "eduardo_conversations"):
        (work / sub).mkdir(mode=0o700, exist_ok=True)

    if plan["judge_replicas"] == 2:
        ports = pick_free_ports([18961, 18962, 18971, 18972, 18973, 18974])
        s_lb_port, j_proxy_port, s0_port, s1_port, j0_port, j1_port = ports
        judge_ports: tuple[int, ...] = (j0_port, j1_port)
    else:
        ports = pick_free_ports([18961, 18962, 18971, 18972, 18973])
        s_lb_port, j_proxy_port, s0_port, s1_port, j0_port = ports
        judge_ports = (j0_port,)
    student_api_base = f"http://127.0.0.1:{s_lb_port}/v1"
    judge_api_base = f"http://127.0.0.1:{j_proxy_port}/v1"

    token = os.environ.get("SERVING_API_KEY") or secrets.token_urlsafe(32)
    student_name = f"Llama-3.1-8B-Instruct-{os.environ.get('USER') or 'root'}"
    interaction = write_interaction_yaml(repo, work, student_name, student_api_base, layout["student_concurrency"])
    access_cfg = write_access_log_config(work)
    env_base = base_subprocess_env(base)
    env_base["VLLM_API_KEY"] = token
    env_base["SERVING_API_KEY"] = token
    trainer_entry = PRO5000_DIR / "pro5000_trainer_entry.py"

    raytmp = make_ray_tmp(base)
    try:
        student_ctrl_urls = [f"http://127.0.0.1:{s0_port}", f"http://127.0.0.1:{s1_port}"]
        overrides, trainer_env, conv_dir = build_trainer_launch_config(
            pcfg_mod=pcfg,
            build_trainer_env_fn=build_trainer_env,
            base=base,
            work=work,
            ckpt_dir=ckpt_dir,
            raytmp=raytmp,
            repo=repo,
            tutor_model=tutor_model,
            student_name=student_name,
            interaction=interaction,
            student_api_base=student_api_base,
            judge_api_base=judge_api_base,
            student_ctrl_urls=student_ctrl_urls,
            plan=plan,
            layout=layout,
            data_dir=data_dir,
            total_steps=args.total_steps,
            save_freq=args.save_freq,
            test_freq=args.test_freq,
            resume_step=resume_step,
            reward_mode=reward_mode,
            lambda_leak=lambda_leak,
            lambda_len=lambda_len,
            w_bar=w_bar,
            norm_adv_by_std=norm_adv_by_std,
            gated_rebound_max=float(args.gated_rebound_max),
            check_step1_judge=bool(args.check_step1_judge),
            ckpt_hint=STAGE3_CKPT_HINT_BYTES,
            code_root=CODE_ROOT,
        )
        env_base["EDUARDO_CONV_DIR"] = str(conv_dir)
        pcfg.run_preflight(
            python_exe=py_exe, trainer_entry=trainer_entry, repo=repo, work=work, tutor_model=tutor_model,
            student_api_base=student_api_base, judge_api_base=judge_api_base, overrides=overrides,
            check_env=dict(env_base, **trainer_env), code_root=CODE_ROOT,
        )
        print("[preflight] Hydra Route A-2 阶段 4 预检通过", flush=True)
    except Exception:
        shutil.rmtree(raytmp, ignore_errors=True)
        if args.check_only and not is_resume and not args.run_dir:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        raise

    if args.check_only:
        shutil.rmtree(raytmp, ignore_errors=True)
        if not is_resume and not args.run_dir:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        print("status: STAGE4_PREFLIGHT_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        return 0

    write_json(
        work / "run_meta.json",
        {
            "task": "T-035",
            "stage": "stage4_formal",
            "prereqs": prereq_info,
            "layout": layout,
            "total_steps": args.total_steps,
            "save_freq": args.save_freq,
            "test_freq": args.test_freq,
            "keep_ckpts": DEFAULT_KEEP_CKPTS,
            "ckpt_dir": str(ckpt_dir),
            "started_at": time.time(),
            "resume_step": resume_step,
        },
    )

    managed_procs: list[tuple[str, subprocess.Popen]] = []
    sampler = None
    try:
        if resume_step is None or resume_step < args.total_steps:
            first = snapshot_gpus()
            time.sleep(2)
            second = snapshot_gpus()
            verify_stage3_gpus_clean(first, second)

            def spawn(name: str, cmd: list[str], extra_env: dict[str, str], log_name: str) -> subprocess.Popen:
                log = (work / log_name).open("ab")
                try:
                    proc = subprocess.Popen(
                        cmd, env=dict(env_base, **extra_env), cwd=work, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                finally:
                    log.close()
                managed_procs.append((name, proc))
                return proc

            has_numactl = shutil.which("numactl") is not None
            if plan["is_v2"] and not has_numactl:
                print("[serving] WARNING: numactl not found; launching Student without --cpunodebind=0 --membind=0", flush=True)
            judge_pairs = judge_gpus if plan["judge_replicas"] > 1 else [judge_gpus]
            judge_backends: list[str] = []
            for j_idx, (j_pair, j_port) in enumerate(zip(judge_pairs, judge_ports)):
                judge_cmd = build_judge_cmd(
                    py_exe, judge_model=judge_model, port=j_port, access_cfg=access_cfg,
                    gpu_mem_util=plan["judge_gpu_mem_util"], max_num_seqs=DEFAULT_JUDGE_MAX_NUM_SEQS,
                )
                j_name = f"judge_{j_idx}" if plan["judge_replicas"] > 1 else "judge"
                j_log = f"judge_{j_idx}.log" if plan["judge_replicas"] > 1 else "judge.log"
                spawn(j_name, judge_cmd, {"CUDA_VISIBLE_DEVICES": ",".join(map(str, j_pair))}, j_log)
                judge_backends.append(f"http://127.0.0.1:{j_port}")

            student_backends: list[str] = []
            for idx, (gpu_id, port) in enumerate(zip(student_gpus, (s0_port, s1_port))):
                cmd = build_student_cmd(
                    py_exe, student_model=student_model, student_name=student_name,
                    port=port, access_cfg=access_cfg, gpu_mem_util=plan["student_gpu_mem_util"],
                    max_num_seqs=DEFAULT_STUDENT_MAX_NUM_SEQS,
                    use_numactl=(has_numactl and plan["is_v2"]),
                    enable_sleep_mode=plan["student_sleep_mode"],
                )
                extra_stu_env = {"CUDA_VISIBLE_DEVICES": str(gpu_id)}
                if plan["is_v2"]:
                    extra_stu_env["VLLM_SERVER_DEV_MODE"] = "1"
                spawn(f"student_{idx}", cmd, extra_stu_env, f"student_{idx}.log")
                student_backends.append(f"http://127.0.0.1:{port}")

            proxy_cmd = [
                str(py_exe), "-B", str(PRO5000_DIR / "serving_proxy.py"), "--work", str(work),
                "--student-port", str(s_lb_port), "--student-backends", *student_backends,
                "--judge-port", str(j_proxy_port), "--judge-backends", *judge_backends,
            ]
            spawn("proxy", proxy_cmd, {"CUDA_VISIBLE_DEVICES": ""}, "proxy.log")
            for name, proc in managed_procs:
                if name.startswith("student_"):
                    port = s0_port if name == "student_0" else s1_port
                    wait_for_http_health(f"http://127.0.0.1:{port}/health", proc, name, timeout_s=420)
                elif name == "judge":
                    wait_for_http_health(f"http://127.0.0.1:{judge_ports[0]}/health", proc, name, timeout_s=600)
                elif name.startswith("judge_"):
                    j_idx = int(name.split("_")[1])
                    wait_for_http_health(f"http://127.0.0.1:{judge_ports[j_idx]}/health", proc, name, timeout_s=600)
                elif name == "proxy":
                    wait_for_http_health(f"http://127.0.0.1:{s_lb_port}/health", proc, "proxy-student", timeout_s=30)
                    wait_for_http_health(f"http://127.0.0.1:{j_proxy_port}/health", proc, "proxy-judge", timeout_s=30)
            if plan["student_sleep_mode"]:
                sleep_dt = sleep_student_endpoints(student_backends, api_key=token)
                print(f"[serving] all serving backends & proxies healthy! student_0/1 slept (level=1) in {sleep_dt:.2f}s", flush=True)
            else:
                print("[serving] all serving backends & proxies healthy!", flush=True)

            sampler = Sampler(work / "tutor-telemetry.jsonl", tuple(all_gpus), lambda: (), interval=10, append=is_resume)
            sampler.start()
            cmd_train = [
                str(py_exe), "-B", str(trainer_entry),
                "--config-path", str(repo / "eduardo" / "configs"), "--config-name", "eduardo_base",
                *overrides,
            ]
            log_t = (work / "trainer.log").open("ab")
            proc_t = None
            try:
                proc_t = subprocess.Popen(
                    cmd_train, env=dict(env_base, **trainer_env), cwd=work, stdin=subprocess.DEVNULL,
                    stdout=log_t, stderr=subprocess.STDOUT, start_new_session=True,
                )
            finally:
                log_t.close()
            t026_ref = load_t026_reference(base)["step_seconds"]
            try:
                rc, g_check = wait_trainer_with_g_check(
                    proc_t, work, t026_ref, stop_fn=lambda p: terminate_pg(p.pid),
                    skip_g_gain_stop=bool(is_resume and resume_step is not None and resume_step >= G_GAIN_CHECK_STEP),
                )
            finally:
                terminate_pg(proc_t.pid)
            if sampler is not None:
                sampler.stop()
                sampler = None
            terminate_procs(managed_procs)
            managed_procs.clear()
            if g_check is not None and not g_check["passed"] and rc == -1:
                summary = summarize_stage4(
                    work, base, layout, args.total_steps,
                    {
                        "g_gain_check": g_check,
                        "checkpoints_kept": list_verified_checkpoints(work, ckpt_dir, world_size=len(tutor_gpus)),
                        "ckpt_dir": str(ckpt_dir),
                        "shm_models_preserved": True,
                    },
                )
                summary["status"] = "STAGE4_G_GAIN_STOP"
                summary["rc"] = 5
                write_json(work / "stage4_summary.json", summary)
                print("=== STAGE 4 SUMMARY (stopped at step 30, inbox #8) ===")
                print_fixed_summary(summary)
                return 5
            if rc != 0:
                raise RuntimeError(f"阶段 4 路线 A-2 训练退出异常 rc={rc}（停机规则见 step-statistics 最后一步的 routeA_gates）")

        final_ckpt = ckpt_dir / f"global_step_{args.total_steps}"
        final_info = verify_model_extra_checkpoint(final_ckpt, world_size=len(tutor_gpus)) if (not args.skip_export or final_ckpt.is_dir()) else None
        if args.skip_export:
            export_info = {"skipped": True}
            manifest = {}
        else:
            export_dir = work / "exports" / f"step_{args.total_steps}"
            export_info = export_hf_step(py_exe, work, final_ckpt, export_dir, env_base)
            manifest = write_export_sha256_manifest(export_dir, work / "export_step100_sha256.txt")
        ckpt_kept = list_verified_checkpoints(work, ckpt_dir, world_size=len(tutor_gpus))
        summary = summarize_stage4(
            work, base, layout, args.total_steps,
            {
                "final_checkpoint": final_info,
                "hf_export": export_info,
                "export_step100_sha256_file": manifest.get("manifest_path"),
                "export_file_count": manifest.get("file_count"),
                "checkpoints_kept": ckpt_kept,
                "ckpt_dir": str(ckpt_dir),
                "shm_models_preserved": True,
                "g_gain_check": (
                    json.loads((work / G_GAIN_FILE).read_text(encoding="utf-8")) if (work / G_GAIN_FILE).is_file() else None
                ),
            },
        )
        write_json(work / "stage4_summary.json", summary)
        print("=== STAGE 4 SUMMARY ===")
        print_fixed_summary(summary)
        return 0
    finally:
        shutil.rmtree(raytmp, ignore_errors=True)
        if sampler is not None:
            sampler.stop()
        terminate_procs(managed_procs)


if __name__ == "__main__":
    sys.exit(main())
