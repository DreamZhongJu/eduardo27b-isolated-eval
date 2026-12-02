"""T-035 Stage 3: 8-GPU 3-step Route A-2 pilot (reward.mode=simple) with step-2 checkpoint resume.

Copied from T-026 ``training/routeA_train/stage2_routea_pilot.py`` (left untouched); only the
reward mode, data, reference step times and the A-2 reporting/stop checks differ:
  - reward.mode = simple, lambda_leak = 0.05, lambda_len = --lambda-len (default 0.1), 16 attempts;
  - data = $BASE/data/routeA2_t035/{train,val}.parquet (Stage 1 output, sha256 pinned);
  - step time gate vs T-026 Stage 2 steps 1-3 (1190.9 / 1243.3 / 1167.7 s) x 1.6;
  - inbox #3: gate parse failure = author default-REJECT only (regex recoveries reported apart);
    per-step teacher-turn stats vs Stage 2 base; stop if unterminated thinking >= 95% or no
    ``</think>`` at all; all-variants-ungradable dialogues per step; post-test student
    failures > 1% stop;
  - per-step 16 source ids compared with the Stage 1 sampler dry run.
Numbers only: no problem text, answers, dialogues or student responses are printed or written.
"""
from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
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

EXPECTED_HYBRID_GRADER_SHA256 = (
    "7d2a5f46619218e92ed11efc4e7e07f190027ac0f1cca9336905c090ff62709a"
)
EXPECTED_PARQUET_SHA256 = {
    "train.parquet": "8d201dbccbb9af356e4a4cd0c5ea220ca4a70051c87eec44288444a112c18ebd",
    "val.parquet": "5be59e11ea3fbf38d09c7e7c62412e0ba09ee8fd2c2e7ff2235adaa76ade7a0f",
}
T026_PILOT_STEP_SECONDS = {1: 1190.9, 2: 1243.3, 3: 1167.7}
MAX_STEP_RATIO_VS_T026 = 1.6
MAX_SERVICE_P95_MS = 300_000.0
MAX_VRAM_FRAC = 0.95
GPU_TOTAL_MIB_DEFAULT = 73415.0
# kit v2 (user 11-30): checkpoints go to /dev/shm; /data only holds logs and metrics.
# The trainer's save guard needs ckpt hint (20 GB) + 20 GB free on the checkpoint filesystem.
PILOT_DATA_FLOOR_BYTES = 5 * 10**9
PILOT_CKPT_FS_FLOOR_BYTES = 40 * 10**9
SHM_GROUP_DIR = Path("/dev/shm/zhujie_a_group")  # existing shared-memory dir (models live here)
DEFAULT_CKPT_ROOT = SHM_GROUP_DIR / "t035_ckpt"
LAMBDA_LEAK = 0.05
SIMPLE_ATTEMPTS = 16
MAX_FAIL_FRAC = 0.01
UNTERM_STOP_FRAC = 0.95
FLAG_DIFF_ABS = 0.15
# Stage 2 dev-set simulation, base model (T-035_阶段2.md)
STAGE2_BASE_REF = {
    "has_close_think_turn_rate": 0.1174,
    "unterminated_think_turn_rate": 0.8829,
    "empty_visible_turn_rate": 0.8826,
    "u_mean": 0.8754,
    "teaching_any_rate": 0.8719,
}
_RA2 = "eduardo/routeA2_"


def verify_routea2_prereqs(base: Path, tutor_model: Path, data_dir: Path) -> Dict[str, Any]:
    from stage2_pilot import verify_model_dir
    from training.routeA_reward.hybrid_grader import verify_hybrid_grader_sha256
    from training.routeA_train.prepare_parquet import sha256_file

    mv_ver = importlib_metadata.version("math-verify")
    l2s_ver = importlib_metadata.version("latex2sympy2-extended")
    if mv_ver != "0.8.0":
        raise RuntimeError(f"math-verify 版本不符: {mv_ver} != 0.8.0")
    if l2s_ver != "1.10.2":
        raise RuntimeError(f"latex2sympy2-extended 版本不符: {l2s_ver} != 1.10.2")

    hg_sha = verify_hybrid_grader_sha256(
        CODE_ROOT / "training" / "routeA_reward" / "hybrid_grader.py",
        EXPECTED_HYBRID_GRADER_SHA256,
    )
    receipt = base / "envs" / "pro5000-fast" / "kernel_equivalence.json"
    if not receipt.is_file():
        raise RuntimeError("缺少阶段 1 快内核等价回执 kernel_equivalence.json")
    rec_data = json.loads(receipt.read_text(encoding="utf-8"))
    if not rec_data.get("accepted") or rec_data.get("fast_kernel_verified") is not True:
        raise RuntimeError("阶段 1 等价回执未通过")

    verify_model_dir("Tutor", tutor_model)
    parquet_hashes: Dict[str, str] = {}
    for fname, exp_sha in EXPECTED_PARQUET_SHA256.items():
        fpath = data_dir / fname
        if not fpath.is_file():
            raise RuntimeError(f"缺少路线 A-2 数据文件: {fpath}")
        actual = sha256_file(fpath)
        if actual != exp_sha:
            raise RuntimeError(f"路线 A-2 数据文件 sha256 不一致 ({fname}): {actual} != {exp_sha}")
        parquet_hashes[fname] = actual
    return {
        "math-verify": mv_ver,
        "latex2sympy2-extended": l2s_ver,
        "hybrid_grader_sha256": hg_sha,
        "parquet_sha256": parquet_hashes,
    }


_DRYRUN_SNIPPET = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "from training.routeA2_train.preflight_stage1 import verify_sampler_order_parity\n"
    "base, repo, tm, dd, out = map(Path, sys.argv[1:6])\n"
    "res = verify_sampler_order_parity(base=base, repo=repo, tutor_model=tm,\n"
    "    t026_data_dir=base / 'data' / 'routeA_t026', routea2_data_dir=dd, num_steps=3)\n"
    "out.write_text(json.dumps(res), encoding='utf-8')\n"
)


def run_sampler_dryrun_cpu(
    py_exe: Path, base: Path, repo: Path, tutor_model: Path, data_dir: Path, out_path: Path
) -> Dict[str, Any]:
    """Re-run the Stage 1 veRL sampler dry run in a CPU-only subprocess (raises on T-026 mismatch)."""
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=f"{CODE_ROOT}:{PRO5000_DIR}:{repo}",
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(
        [str(py_exe), "-B", "-c", _DRYRUN_SNIPPET, str(base), str(repo), str(tutor_model), str(data_dir), str(out_path)],
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        timeout=1800,
    )
    res = json.loads(out_path.read_text(encoding="utf-8"))
    out_path.unlink()
    return res


def _find_latest_pilot_run(runs_dir: Path) -> Optional[Path]:
    if not runs_dir.is_dir():
        return None
    candidates = sorted(
        (p for p in runs_dir.glob("t035_stage3_pilot_*") if p.is_dir() and not p.is_symlink()),
        key=lambda p: p.name,
    )
    return candidates[-1] if candidates else None


def format_stage3_status(base: Path, run_dir: Path | None = None) -> str:
    work = run_dir or _find_latest_pilot_run(base / "runs")
    if work is None or not work.is_dir():
        return "暂无 t035_stage3_pilot 运行目录"

    proc_lines: List[str] = []
    if (work / "stage3.pid").is_file():
        pid_txt = (work / "stage3.pid").read_text(encoding="utf-8").strip()
        if pid_txt.isdigit():
            try:
                os.kill(int(pid_txt), 0)
                proc_lines.append(f"orchestrator pid={pid_txt} RUNNING")
            except OSError:
                proc_lines.append(f"orchestrator pid={pid_txt} STOPPED")
    try:
        out = subprocess.check_output(
            ["pgrep", "-af", "stage3_routea2_pilot.py|pro5000_trainer_entry.py"],
            text=True,
            timeout=5,
        )
        for ln in out.splitlines():
            if "--status" not in ln:
                proc_lines.append(ln[:110])
    except subprocess.CalledProcessError:
        pass

    step_rows = _load_step_rows(work / "step-statistics")
    du = shutil.disk_usage("/data" if Path("/data").exists() else base)
    lines = [
        f"=== T-035 阶段 3 试跑进度 ({work.name}) ===",
        f"进程状态: {' | '.join(proc_lines) if proc_lines else '无运行中进程'}",
        f"已完成步数: {len(step_rows)} / 3 | restore_step_2={'YES' if (work / 'restore_step_2.json').is_file() else 'NO'} | summary={'READY' if (work / 'stage3_summary.json').is_file() else 'PENDING'}",
        f"/data 剩余: {du.free / 1e9:.2f} GB ({du.free / 1024**3:.2f} GiB)",
    ]
    loc = work / "checkpoints_location.txt"
    if loc.is_file():
        cdir = Path(loc.read_text(encoding="utf-8").strip())
        if cdir.parent.is_dir():
            lines.append(
                f"检查点目录: {cdir} | 所在盘剩余 {shutil.disk_usage(cdir.parent).free / 1e9:.2f} GB | {_mem_available_gb()}"
            )
    for step_num in sorted(step_rows):
        r = step_rows[step_num]
        m = r.get("metrics", {})
        pt = r.get("phase_timings", {})
        ram = r.get("routeA_metrics", {}).get("metrics", {})
        sec = m.get("timing_s/step")
        lines.append(
            f"  step {step_num}: {sec:.1f}s ({sec / 60:.2f}m) | "
            f"gen={pt.get('gen', {}).get('minutes', 0):.2f}m "
            f"old={pt.get('old_log_prob', {}).get('minutes', 0):.2f}m "
            f"upd={pt.get('update_actor', {}).get('minutes', 0):.2f}m | "
            f"reward={ram.get(_RA2 + 'reward_mean', 0):.3f} "
            f"G={ram.get(_RA2 + 'g_mean', 0):.3f} "
            f"u={ram.get(_RA2 + 'u_mean', 0):.3f} "
            f"close_think={ram.get(_RA2 + 'has_close_think_turn_rate', 0):.3f} "
            f"teach_rej={ram.get(_RA2 + 'gate_teaching_any_rate', 0):.3f}"
            if isinstance(sec, (int, float))
            else f"  step {step_num}: timing N/A"
        )
    try:
        gpu_csv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        )
        lines.append("8 卡显存与利用率:")
        lines.extend(f"  GPU {ln.strip()}" for ln in gpu_csv.splitlines() if ln.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    for name in ("stage3_bg.log",):
        bg_log = work / name
        if bg_log.is_file():
            tail = bg_log.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]
            if tail:
                lines.append("最近日志:")
                lines.extend(f"  {ln}" for ln in tail)
    return "\n".join(lines)


def _mem_available_gb() -> str:
    try:
        info = {
            ln.split(":")[0]: int(ln.split()[1])
            for ln in Path("/proc/meminfo").read_text(encoding="ascii").splitlines()
            if ln.startswith(("MemTotal:", "MemAvailable:", "Shmem:"))
        }
        return " ".join(f"{k}={v / 1e6:.1f}GB" for k, v in info.items())
    except (OSError, ValueError, IndexError):
        return "meminfo=NA"


def _load_step_rows(steps_dir: Path) -> Dict[int, Dict[str, Any]]:
    rows: Dict[int, Dict[str, Any]] = {}
    if steps_dir.is_dir():
        for p in steps_dir.glob("*.json"):
            if p.stem.isdigit():
                try:
                    rows[int(p.stem)] = json.loads(p.read_text(encoding="utf-8"))
                except ValueError:
                    pass
    return rows


def _bottleneck_hint(steps_summary: List[Dict[str, Any]]) -> str:
    slow_steps = [s for s in steps_summary if (s.get("ratio_vs_t026") or 0.0) > MAX_STEP_RATIO_VS_T026]
    if not slow_steps:
        return "none"
    s = slow_steps[0]
    judge_wall = float(s.get("judge_27b_busy_wall_s") or 0.0)
    stu_wall = float(s.get("student_combined_busy_wall_s") or 0.0)
    tutor_wall = float(s.get("tutor_gen_busy_est_s") or 0.0)
    gen_s = float(s.get("gen_seconds") or 0.0)
    role_walls = {
        "27B_judge_plus_grader": judge_wall,
        "student_8b": stu_wall,
        "tutor_4b_gen": tutor_wall,
    }
    top_role = max(role_walls, key=role_walls.get)  # type: ignore[arg-type]
    return f"top_busy_role={top_role} (gen_s={gen_s:.1f}, walls={role_walls})"


def _routea2_step_stats(ram: Dict[str, Any]) -> Dict[str, Any]:
    def f(key: str) -> float:
        return float(ram.get(_RA2 + key, 0.0) or 0.0)

    stats = {
        "reward_mean": f("reward_mean"),
        "g_mean": f("g_mean"),
        "g_std": f("g_std"),
        "g_median": f("g_median"),
        "g_valid_rate": f("g_valid_rate"),
        "within_group_rg_r2": f("within_group_rg_r2"),
        "u_mean": f("u_mean"),
        "teacher_turns_total": int(round(f("teacher_turns_total"))),
        "has_close_think_turns_total": int(round(f("has_close_think_turns_total"))),
        "has_close_think_turn_rate": f("has_close_think_turn_rate"),
        "unterminated_think_turns_total": int(round(f("unterminated_think_turns_total"))),
        "unterminated_think_turn_rate": f("unterminated_think_turn_rate"),
        "empty_visible_turns_total": int(round(f("empty_visible_turns_total"))),
        "empty_visible_turn_rate": f("empty_visible_turn_rate"),
        "empty_visible_only_turns_total": int(round(f("empty_visible_only_turns_total"))),
        "thinking_tokens_per_turn": f("thinking_tokens_per_turn"),
        "teaching_any_rate": f("gate_teaching_any_rate"),
        "leak_any_rate": f("gate_leak_any_rate"),
        "both_fail_rate": f("gate_both_rate"),
        "any_fail_rate": f("gate_any_fail_rate"),
        "all_failed_simple_dialogues": int(round(f("simple_all_failed_dialogues"))),
        "posttest_student_calls_mean_non_vetoed": f("student_calls_non_vetoed_mean"),
    }
    return stats


def summarize_stage3_routea2(
    work: Path,
    layout: Dict[str, Any],
    step2_ckpt_bytes: int,
    *,
    gpu_totals_mib: Optional[Dict[int, float]] = None,
    expected_source_ids: Optional[Dict[int, List[str]]] = None,
) -> Dict[str, Any]:
    loaded = {k: v for k, v in _load_step_rows(work / "step-statistics").items() if k in (1, 2, 3)}

    restore_path = work / "restore_step_2.json"
    restore = json.loads(restore_path.read_text(encoding="utf-8")) if restore_path.is_file() else {}
    cmp2_path = work / "step2-comparison.json"
    cmp2 = json.loads(cmp2_path.read_text(encoding="utf-8")) if cmp2_path.is_file() else {}

    totals_mib = dict(gpu_totals_mib or {})
    steps_summary: List[Dict[str, Any]] = []
    gpu_peak_overall: Dict[str, float] = {}

    for step_num in sorted(loaded):
        s = loaded[step_num]
        m = s.get("metrics", {})
        pt = s.get("phase_timings", {})
        telem = s.get("telemetry", {})
        per_gpu_peak: Dict[str, float] = {}
        for phase in ("gen", "old_log_prob", "update_actor"):
            for gid, gvals in telem.get(phase, {}).get("gpus", {}).items():
                mx = gvals.get("used_mib", {}).get("max")
                if mx is not None:
                    per_gpu_peak[gid] = max(per_gpu_peak.get(gid, 0.0), float(mx))
                    gpu_peak_overall[gid] = max(gpu_peak_overall.get(gid, 0.0), float(mx))

        jp = s.get("judge_proxy", {})
        sp = s.get("student_proxy", {})
        qm = s.get("queues", {}).get("groups", {})
        gate_qm = qm.get("judge", {})
        grader_qm = qm.get("hybrid_grader", {})
        stu_int_qm = qm.get("student_interaction", {})
        stu_fin_qm = qm.get("student_final", {})

        vote = s.get("vote_log_counts", {})
        gate_parse = int(vote.get("parse", 0))
        gate_recov = int(vote.get("recovery", 0))
        gate_calls = int(gate_qm.get("calls") or vote.get("requests") or 0)

        ra_block = s.get("routeA_metrics", {})
        ram = ra_block.get("metrics", {})
        grader_llm_calls = int(round(ram.get("eduardo/routeA_grader_llm_calls_total", 0.0)))
        grader_llm_unknown = int(round(ram.get("eduardo/routeA_grader_llm_unknown_total", 0.0)))
        grader_tech_failed = int(round(ram.get("eduardo/routeA_grader_tech_failed_total", 0.0)))
        grader_qm_calls = int(grader_qm.get("calls", 0))
        post_calls = int(round(ram.get("eduardo/routeA_student_calls_total", 0.0)))
        post_failed = int(round(ram.get("eduardo/routeA_student_failed_total", 0.0)))

        gen_sec = float(m.get("timing_s/gen") or 0.0)
        gen_gpus = telem.get("gen", {}).get("gpus", {})
        tutor_utils = [
            float(gen_gpus[str(g)]["util_pct"]["mean"])
            for g in layout["tutor_gpus"]
            if str(g) in gen_gpus and gen_gpus[str(g)].get("util_pct", {}).get("mean") is not None
        ]
        tutor_busy_s = round(gen_sec * (sum(tutor_utils) / len(tutor_utils)) / 100.0, 2) if tutor_utils and gen_sec > 0 else None

        step_s = m.get("timing_s/step")
        t026_s = T026_PILOT_STEP_SECONDS.get(step_num)
        ratio = round(float(step_s) / t026_s, 4) if (step_s is not None and t026_s) else None

        sids = [str(x) for x in (s.get("step_source_ids") or ra_block.get("source_ids") or [])]
        exp_sids = (expected_source_ids or {}).get(step_num)
        sid_match = None if (exp_sids is None or not sids) else (sorted(set(sids)) == sorted(set(exp_sids)))

        a2 = _routea2_step_stats(ram)
        flags = {
            k: round(a2[k] - ref, 4)
            for k, ref in STAGE2_BASE_REF.items()
            if abs(a2[k] - ref) >= FLAG_DIFF_ABS
        }

        steps_summary.append(
            {
                "step": step_num,
                "total_num_tokens": m.get("perf/total_num_tokens"),
                "step_seconds": step_s,
                "t026_step_seconds": t026_s,
                "ratio_vs_t026": ratio,
                "gen_seconds": round(gen_sec, 2),
                "phases": {
                    p: {
                        "minutes": round(pt[p]["minutes"], 3) if p in pt else None,
                        "ms_per_token": round(pt[p]["ms_per_token"], 4) if p in pt else None,
                    }
                    for p in ("gen", "old_log_prob", "update_actor")
                },
                "gpu_peak_mib": per_gpu_peak,
                "judge_27b_proxy_requests": int(jp.get("total_chat_requests") or 0),
                "judge_27b_non_2xx": int(jp.get("non_2xx", 0)),
                "judge_27b_proxy_errors": int(jp.get("errors", 0)),
                "judge_27b_busy_wall_s": jp.get("combined_busy_wall_s"),
                "gate_calls": gate_calls,
                "gate_wait_p95_ms": gate_qm.get("wait_p95_ms"),
                "gate_service_p95_ms": gate_qm.get("service_p95_ms"),
                "gate_attempt_errors": int(gate_qm.get("attempt_errors", 0)),
                "gate_parse_default_reject": gate_parse,
                "gate_parse_default_reject_rate": round(gate_parse / gate_calls, 6) if gate_calls > 0 else None,
                "gate_regex_recoveries": gate_recov,
                "gate_regex_recovery_rate": round(gate_recov / gate_calls, 6) if gate_calls > 0 else None,
                "hybrid_grader_qm_calls": grader_qm_calls,
                "hybrid_grader_wait_p95_ms": grader_qm.get("wait_p95_ms"),
                "hybrid_grader_service_p95_ms": grader_qm.get("service_p95_ms"),
                "hybrid_grader_llm_calls": grader_llm_calls,
                "hybrid_grader_llm_unknown": grader_llm_unknown,
                "hybrid_grader_tech_failed": grader_tech_failed,
                "student_proxy_requests": int(sp.get("total_chat_requests") or 0),
                "student_non_2xx": int(sp.get("non_2xx", 0)),
                "student_attempt_errors": int(stu_int_qm.get("attempt_errors", 0)) + int(stu_fin_qm.get("attempt_errors", 0)),
                "posttest_student_calls": post_calls,
                "posttest_student_failed": post_failed,
                "student_combined_busy_wall_s": sp.get("combined_busy_wall_s"),
                "tutor_gen_busy_est_s": tutor_busy_s,
                "n_rollouts": int(ra_block.get("n_rollouts", 0)),
                "source_ids_count": len(set(sids)),
                "source_ids_match_stage1_dryrun": sid_match,
                "routeA2": a2,
                "flag_vs_stage2_base_ge_15pp": flags,
                "actor_grad_norm": m.get("actor/grad_norm"),
                "actor_pg_loss": m.get("actor/pg_loss"),
            }
        )

    gate_failures: List[str] = []

    steps_ok = set(loaded.keys()) == {1, 2, 3}
    resume_ok = restore.get("global_step") == 2 and restore.get("data_batches") == 2
    if not steps_ok:
        gate_failures.append(f"missing_steps={sorted({1, 2, 3} - set(loaded.keys()))}")
    if not resume_ok:
        gate_failures.append(f"resume_mismatch={restore}")

    vram_violations: List[str] = []
    vram_peak_pct: Dict[str, float] = {}
    for gid_str, mx in sorted(gpu_peak_overall.items(), key=lambda kv: int(kv[0])):
        tot = float(totals_mib.get(int(gid_str), GPU_TOTAL_MIB_DEFAULT))
        pct = mx / tot if tot > 0 else 1.0
        vram_peak_pct[gid_str] = round(100.0 * pct, 2)
        if pct > MAX_VRAM_FRAC:
            vram_violations.append(f"GPU {gid_str}: {mx:.0f}/{tot:.0f} MiB ({100 * pct:.2f}% > 95%)")
    gate_failures.extend(vram_violations)

    serving_violations: List[str] = []
    for row in steps_summary:
        st = row["step"]
        if row["judge_27b_non_2xx"] != 0 or row["judge_27b_proxy_errors"] != 0:
            serving_violations.append(f"step {st}: 27B non_2xx={row['judge_27b_non_2xx']} errors={row['judge_27b_proxy_errors']}")
        gc = row["gate_calls"]
        gp = row["gate_parse_default_reject"]
        if gc <= 0 or gp > MAX_FAIL_FRAC * gc:
            serving_violations.append(f"step {st}: gate_parse_default_reject={gp}/{gc} (>1% or 0 calls)")
        hc = row["hybrid_grader_llm_calls"]
        hf = row["hybrid_grader_tech_failed"]
        if hc > 0 and hf > MAX_FAIL_FRAC * hc:
            serving_violations.append(f"step {st}: hybrid_tech_fail={hf}/{hc} (>1%)")
        gp95 = row["gate_service_p95_ms"]
        if gp95 is None or gp95 >= MAX_SERVICE_P95_MS:
            serving_violations.append(f"step {st}: gate_service_p95_ms={gp95} >= 300000")
        hp95 = row["hybrid_grader_service_p95_ms"]
        if row["hybrid_grader_qm_calls"] > 0 and (hp95 is None or hp95 >= MAX_SERVICE_P95_MS):
            serving_violations.append(f"step {st}: hybrid_service_p95_ms={hp95} >= 300000")
        pc = row["posttest_student_calls"]
        pf = row["posttest_student_failed"]
        if pc <= 0 or pf > MAX_FAIL_FRAC * pc:
            serving_violations.append(f"step {st}: posttest_student_failed={pf}/{pc} (>1% or 0 calls)")
    gate_failures.extend(serving_violations)

    u_violations: List[str] = []
    for row in steps_summary:
        a2 = row["routeA2"]
        if row["n_rollouts"] <= 0 or a2["teacher_turns_total"] <= 0:
            u_violations.append(f"step {row['step']}: no routeA2 rollout metrics")
            continue
        if a2["has_close_think_turns_total"] == 0:
            u_violations.append(f"step {row['step']}: no </think> in any teacher turn")
        if a2["unterminated_think_turn_rate"] >= UNTERM_STOP_FRAC:
            u_violations.append(
                f"step {row['step']}: unterminated_think_turn_rate={a2['unterminated_think_turn_rate']:.4f} >= 0.95"
            )
    gate_failures.extend(u_violations)

    timing_violations: List[str] = []
    for row in steps_summary:
        ratio = row.get("ratio_vs_t026")
        if ratio is None or ratio > MAX_STEP_RATIO_VS_T026:
            timing_violations.append(
                f"step {row['step']}: {row.get('step_seconds')}s vs T-026 {row.get('t026_step_seconds')}s (ratio={ratio} > 1.6)"
            )
    gate_failures.extend(timing_violations)

    sid_mismatch = [row["step"] for row in steps_summary if row["source_ids_match_stage1_dryrun"] is False]

    gates_passed = len(gate_failures) == 0
    all_secs = [float(r["step_seconds"]) for r in steps_summary if r.get("step_seconds") is not None]
    steady_secs = [float(r["step_seconds"]) for r in steps_summary[1:] if r.get("step_seconds") is not None] or all_secs
    avg_all3_s = (sum(all_secs) / len(all_secs)) if all_secs else 0.0
    avg_steady_s = (sum(steady_secs) / len(steady_secs)) if steady_secs else 0.0

    return {
        "status": "STAGE3_PILOT_DONE" if gates_passed else "STAGE3_PILOT_GATES_FAILED",
        "rc": 0 if gates_passed else 4,
        "gates_passed": gates_passed,
        "gate_failures": gate_failures,
        "per_gate": {
            "steps_and_resume": steps_ok and resume_ok,
            "vram_under_95pct": not vram_violations,
            "serving_quality": not serving_violations,
            "u_sanity": not u_violations,
            "step_time_within_1_6x": not timing_violations,
        },
        "source_ids_mismatch_steps": sid_mismatch,
        "bottleneck_hint": _bottleneck_hint(steps_summary),
        "layout": layout,
        "restore": restore,
        "step2_comparison": cmp2,
        "step2_ckpt_gb": round(step2_ckpt_bytes / 1e9, 2),
        "gpu_peak_overall_mib": gpu_peak_overall,
        "gpu_peak_pct_of_capacity": vram_peak_pct,
        "steps": steps_summary,
        "all3_avg_step_s": round(avg_all3_s, 2),
        "steady_avg_step_s": round(avg_steady_s, 2),
        "estimated_100_steps_hours_all3": round(100.0 * avg_all3_s / 3600.0, 2),
        "estimated_100_steps_hours_steady": round(100.0 * avg_steady_s / 3600.0, 2),
    }


def print_fixed_summary(summary: Dict[str, Any]) -> None:
    """Fixed-format tail (工人须知第 13 条): one `field: value` per line."""
    steps = summary.get("steps", [])
    calls = sum(
        int(r.get("judge_27b_proxy_requests", 0)) + int(r.get("student_proxy_requests", 0)) for r in steps
    )
    failures = sum(
        int(r.get("judge_27b_non_2xx", 0)) + int(r.get("judge_27b_proxy_errors", 0))
        + int(r.get("gate_parse_default_reject", 0)) + int(r.get("hybrid_grader_tech_failed", 0))
        + int(r.get("posttest_student_failed", 0)) + int(r.get("student_non_2xx", 0))
        for r in steps
    )
    print(f"status: {summary['status']}")
    print(f"rc: {summary['rc']}")
    print(f"calls: {calls}")
    print(f"failures: {failures}")
    print(f"gates_passed: {summary['gates_passed']}")
    for k, v in summary.get("per_gate", {}).items():
        print(f"gate_{k}: {v}")
    print(f"gate_failures: {len(summary.get('gate_failures', []))}")
    print(f"source_ids_mismatch_steps: {summary.get('source_ids_mismatch_steps')}")
    print(f"restore: {json.dumps(summary.get('restore', {}), separators=(',', ':'))}")
    print(f"step2_ckpt_gb: {summary.get('step2_ckpt_gb')}")
    print(f"pilot_ckpts_deleted: {summary.get('pilot_ckpts_deleted')}")
    print(f"ckpt_dir: {summary.get('ckpt_dir')}")
    print(f"post_run_ckpt_fs_free_gb: {summary.get('post_run_ckpt_fs_free_gb')}")
    print(f"post_run_disk_free_gb: {summary.get('post_run_disk_free_gb')}")
    print(f"vram_peak_pct: {json.dumps(summary.get('gpu_peak_pct_of_capacity', {}), separators=(',', ':'))}")
    print(f"estimated_100_steps_hours_steady: {summary.get('estimated_100_steps_hours_steady')}")
    for r in steps:
        st = r["step"]
        ph = r["phases"]
        a2 = r["routeA2"]
        print(
            f"step{st}_time: {r['step_seconds']} ratio_t026={r['ratio_vs_t026']} "
            f"gen_m={ph['gen']['minutes']} old_m={ph['old_log_prob']['minutes']} upd_m={ph['update_actor']['minutes']} "
            f"old_ms_tok={ph['old_log_prob']['ms_per_token']} upd_ms_tok={ph['update_actor']['ms_per_token']}"
        )
        print(
            f"step{st}_serving: gate_calls={r['gate_calls']} parse_default_reject={r['gate_parse_default_reject']} "
            f"regex_recovered={r['gate_regex_recoveries']} gate_p95_ms={r['gate_service_p95_ms']} "
            f"hybrid_llm={r['hybrid_grader_llm_calls']} hybrid_tech_fail={r['hybrid_grader_tech_failed']} "
            f"hybrid_p95_ms={r['hybrid_grader_service_p95_ms']} 27b_non2xx={r['judge_27b_non_2xx']} "
            f"post_calls={r['posttest_student_calls']} post_failed={r['posttest_student_failed']} "
            f"stu_attempt_err={r['student_attempt_errors']} stu_non2xx={r['student_non_2xx']}"
        )
        print(
            f"step{st}_turns: turns={a2['teacher_turns_total']} close_think={a2['has_close_think_turn_rate']:.4f} "
            f"unterm={a2['unterminated_think_turn_rate']:.4f} empty={a2['empty_visible_turn_rate']:.4f} "
            f"u={a2['u_mean']:.4f} think_tok_turn={a2['thinking_tokens_per_turn']:.1f} "
            f"teach_rej={a2['teaching_any_rate']:.4f} leak={a2['leak_any_rate']:.4f} both={a2['both_fail_rate']:.4f}"
        )
        print(
            f"step{st}_reward: R={a2['reward_mean']:.4f} G={a2['g_mean']:.4f}±{a2['g_std']:.4f} "
            f"med={a2['g_median']:.4f} rg_r2={a2['within_group_rg_r2']:.4f} "
            f"all_failed_dlgs={a2['all_failed_simple_dialogues']} post_calls_nonveto={a2['posttest_student_calls_mean_non_vetoed']:.2f} "
            f"n_rollouts={r['n_rollouts']} sids={r['source_ids_count']} sid_match={r['source_ids_match_stage1_dryrun']}"
        )
        print(f"step{st}_flag_vs_stage2_base: {json.dumps(r['flag_vs_stage2_base_ge_15pp'], separators=(',', ':'))}")
        print(f"step{st}_gpu_peak_mib: {json.dumps(r['gpu_peak_mib'], separators=(',', ':'))}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--tutor-model", type=Path, default=None)
    parser.add_argument("--judge-concurrency", type=int, default=16)
    parser.add_argument("--grader-max-concurrency", type=int, default=32)
    parser.add_argument("--student-concurrency", type=int, default=32)
    parser.add_argument("--lambda-len", type=float, default=0.1)
    parser.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)

    import pro5000_config as pcfg
    from stage2_pilot import default_base

    base = (args.base or default_base()).resolve()
    if args.status:
        print(format_stage3_status(base, run_dir=args.run_dir))
        return 0

    from pro5000_trainer_entry import verify_model_extra_checkpoint, write_json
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
    from stage3_formal import verify_stage3_gpus_clean
    from telemetry import Sampler

    tutor_model = args.tutor_model or pcfg.TEACHER_MODEL_DEFAULT
    lambda_len = float(args.lambda_len)
    py_exe = Path(sys.executable).resolve()
    data_dir = base / "data" / "routeA2_t035"
    prereq_info = verify_routea2_prereqs(base, tutor_model, data_dir)
    repo = ensure_eduardo_repo(base)
    print(
        f"[preflight] math-verify={prereq_info['math-verify']} latex2sympy2-extended={prereq_info['latex2sympy2-extended']} "
        f"hg={prereq_info['hybrid_grader_sha256'][:8]} train={prereq_info['parquet_sha256']['train.parquet'][:8]} "
        f"val={prereq_info['parquet_sha256']['val.parquet'][:8]} reward=simple lambda_leak={LAMBDA_LEAK} "
        f"lambda_len={lambda_len} attempts={SIMPLE_ATTEMPTS} dtype=bfloat16",
        flush=True,
    )

    free_bytes = shutil.disk_usage("/data").free
    print(f"[preflight] /data free = {free_bytes / 1e9:.2f} GB ({free_bytes / 1024**3:.2f} GiB)", flush=True)
    if free_bytes < PILOT_DATA_FLOOR_BYTES:
        print("STOP: /data 剩余低于 5G")
        return 3
    ckpt_root = args.ckpt_root.resolve()
    if not ckpt_root.parent.is_dir():
        print(f"STOP: 检查点上级目录不存在（不新建）: {ckpt_root.parent}")
        return 3
    ckpt_root.mkdir(mode=0o700, exist_ok=True)
    ckpt_fs_free = shutil.disk_usage(ckpt_root).free
    print(
        f"[preflight] ckpt_root={ckpt_root} free = {ckpt_fs_free / 1e9:.2f} GB; {_mem_available_gb()}",
        flush=True,
    )
    if ckpt_fs_free < PILOT_CKPT_FS_FLOOR_BYTES:
        print(f"STOP: {ckpt_root} 剩余低于 40G（一份检查点 20G + 20G 余量）")
        return 3

    first = snapshot_gpus()
    time.sleep(2)
    second = snapshot_gpus()
    verify_stage3_gpus_clean(first, second)
    gpu_totals_mib = {idx: float(info["total_mib"]) for idx, info in second.items()}

    tutor_gpus = [0, 1, 2, 3]
    student_gpus = [4, 6]
    judge_gpus = [5, 7]
    all_gpus = [0, 1, 2, 3, 4, 5, 6, 7]
    layout = {
        "mode": "8gpu",
        "tutor_gpus": tutor_gpus,
        "student_gpus": student_gpus,
        "judge_gpus": judge_gpus,
        "judge_tp": 2,
        "optimizer_offload": True,
        "student_concurrency": args.student_concurrency,
        "judge_concurrency": args.judge_concurrency,
        "grader_max_concurrency": args.grader_max_concurrency,
        "reward_mode": "simple",
        "lambda_leak": LAMBDA_LEAK,
        "lambda_len": lambda_len,
        "simple_total_attempts": SIMPLE_ATTEMPTS,
    }
    print(f"[preflight] 固定 8 卡布局: {layout}", flush=True)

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
    print(f"[preflight] 模型就绪: student={student_model} -> {student_model.resolve()} ; judge={judge_model} -> {judge_model.resolve()}", flush=True)

    if args.preflight_only and args.run_dir is None:
        work = Path(tempfile.mkdtemp(dir=base / "tmp", prefix=".t035_s3_pf_"))
    else:
        run_name = f"t035_stage3_pilot_{time.strftime('%Y%m%d_%H%M%S')}"
        work = args.run_dir.resolve() if args.run_dir else (base / "runs" / run_name)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    (work / "queue-metrics").mkdir(mode=0o700, exist_ok=True)
    (work / "routeA-metrics").mkdir(mode=0o700, exist_ok=True)
    ckpt_dir = ckpt_root / work.name
    ckpt_dir.mkdir(mode=0o700, exist_ok=True)
    (work / "checkpoints_location.txt").write_text(f"{ckpt_dir}\n", encoding="utf-8")
    print(f"[preflight] ckpt_dir={ckpt_dir}", flush=True)

    # Stage 1 sampler dry run (CPU-only subprocess): expected 16 source ids for steps 1-3
    # (and T-026 parity again).
    parity = run_sampler_dryrun_cpu(py_exe, base, repo, tutor_model, data_dir, work / ".sampler_dryrun.json")
    expected_sids = {int(k): list(v) for k, v in parity["steps_source_ids"].items()}
    write_json(work / "sampler_dryrun_source_ids.json", {str(k): v for k, v in expected_sids.items()})
    print(
        f"[preflight] sampler dry run: kept={parity['routea2_kept_rows']} match_t026="
        f"{parity['sampler_step1_3_indices_match'] and parity['sampler_step1_3_source_ids_match']} "
        f"per_step={[len(set(v)) for _, v in sorted(expected_sids.items())]}",
        flush=True,
    )

    ports = pick_free_ports([18961, 18962, 18971, 18972, 18973])
    s_lb_port, j_proxy_port, s0_port, s1_port, j_port = ports
    student_api_base = f"http://127.0.0.1:{s_lb_port}/v1"
    judge_api_base = f"http://127.0.0.1:{j_proxy_port}/v1"
    print(f"[preflight] ports={ports}", flush=True)

    token = os.environ.get("SERVING_API_KEY") or secrets.token_urlsafe(32)
    user_tag = os.environ.get("USER") or "root"
    student_name = f"Llama-3.1-8B-Instruct-{user_tag}"
    interaction = write_interaction_yaml(repo, work, student_name, student_api_base, layout["student_concurrency"])
    access_cfg = write_access_log_config(work)
    env_base = base_subprocess_env(base)
    env_base["VLLM_API_KEY"] = token
    env_base["SERVING_API_KEY"] = token
    conv_dir = work / "eduardo_conversations"
    conv_dir.mkdir(mode=0o700, exist_ok=True)
    env_base["EDUARDO_CONV_DIR"] = str(conv_dir)

    trainer_entry = PRO5000_DIR / "pro5000_trainer_entry.py"

    def make_overrides(raytmp: Path, total_steps: int, save_freq: int, resume_step: int | None = None) -> List[str]:
        kw: Dict[str, Any] = {}
        if resume_step is not None:
            kw["resume_step"] = resume_step
        return pcfg.build_overrides(
            base=base,
            work=work,
            ckpt_dir=ckpt_dir,
            raytmp=raytmp,
            student_name=student_name,
            interaction=interaction,
            total_steps=total_steps,
            save_freq=save_freq,
            test_freq=25,
            tutor_gpus=len(tutor_gpus),
            optimizer_offload=True,
            student_concurrency=layout["student_concurrency"],
            judge_concurrency=layout["judge_concurrency"],
            reward_mode="simple",
            data_dir=data_dir,
            theta_scale=0.25,
            ladder_num_climbs=8,
            grader_max_concurrency=args.grader_max_concurrency,
            lambda_leak=LAMBDA_LEAK,
            lambda_len=lambda_len,
            simple_total_attempts=SIMPLE_ATTEMPTS,
            eduardo_conv_dir=str(conv_dir),
            code_root=CODE_ROOT,
            **kw,
        )

    def make_trainer_env(raytmp: Path, start_step: int, total_steps: int, save_freq: int, ckpt_hint: int | None = None) -> dict[str, str]:
        env_d = build_trainer_env(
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
            start_step=start_step,
            total_steps=total_steps,
            save_freq=save_freq,
            test_freq=25,
            max_ckpt_keep=None,
            check_step1_judge=False,
            check_step2_ratio=(start_step == 0),
            experiment="routeA2-t035-stage3",
            ckpt_hint=ckpt_hint,
        )
        env_d.update(
            {
                "PYTHONPATH": f"{CODE_ROOT}:{PRO5000_DIR}:{repo}",
                "PRO5000_REWARD_MODE": "simple",
                "PRO5000_DATA_DIR": str(data_dir),
                "PRO5000_THETA_SCALE": "0.25",
                "PRO5000_LADDER_CLIMBS": "8",
                "PRO5000_GRADER_CONC": str(args.grader_max_concurrency),
                "PRO5000_LAMBDA_LEAK": str(LAMBDA_LEAK),
                "PRO5000_LAMBDA_LEN": str(lambda_len),
                "PRO5000_SIMPLE_ATTEMPTS": str(SIMPLE_ATTEMPTS),
                "ROUTEA_STEP_METRICS_DIR": str(work / "routeA-metrics"),
                "PRO5000_ROUTEA_ENFORCE_GATES": "0",
            }
        )
        return env_d

    raytmp_a = make_ray_tmp(base)
    try:
        overrides_a = make_overrides(raytmp_a, total_steps=2, save_freq=2)
        env_a = make_trainer_env(raytmp_a, 0, 2, 2)
        pcfg.run_preflight(
            python_exe=py_exe,
            trainer_entry=trainer_entry,
            repo=repo,
            work=work,
            tutor_model=tutor_model,
            student_api_base=student_api_base,
            judge_api_base=judge_api_base,
            overrides=overrides_a,
            check_env=dict(env_base, **env_a),
            code_root=CODE_ROOT,
        )
    except Exception:
        shutil.rmtree(raytmp_a, ignore_errors=True)
        if args.preflight_only and args.run_dir is None:
            shutil.rmtree(work, ignore_errors=True)
        raise

    print("[preflight] Hydra Route A-2 阶段 3 预检通过", flush=True)
    if args.preflight_only:
        shutil.rmtree(raytmp_a, ignore_errors=True)
        if args.run_dir is None:
            shutil.rmtree(work, ignore_errors=True)
        print("status: STAGE3_PREFLIGHT_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        return 0

    write_json(
        work / "run_meta.json",
        {
            "task": "T-035",
            "stage": "stage3_pilot",
            "prereqs": prereq_info,
            "layout": layout,
            "started_at": time.time(),
        },
    )

    managed_procs: List[tuple[str, subprocess.Popen]] = []
    sampler: Sampler | None = None
    step2_ckpt_bytes = 0
    try:
        def spawn(name: str, cmd: List[str], extra_env: Dict[str, str], log_name: str) -> subprocess.Popen:
            log = (work / log_name).open("ab")
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=dict(env_base, **extra_env),
                    cwd=work,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log.close()
            managed_procs.append((name, proc))
            return proc

        student_backends: List[str] = []
        for idx, (gpu_id, port) in enumerate(zip(student_gpus, (s0_port, s1_port))):
            cmd = [
                str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
                "--model", str(student_model), "--served-model-name", student_name,
                "--host", "127.0.0.1", "--port", str(port),
                "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
                "--max-model-len", "32768", "--max-num-seqs", "256",
                "--tensor-parallel-size", "1", "--data-parallel-size", "1",
                "--enable-chunked-prefill", "--enable-prefix-caching",
                "--log-config-file", str(access_cfg),
            ]
            spawn(f"student_{idx}", cmd, {"CUDA_VISIBLE_DEVICES": str(gpu_id)}, f"student_{idx}.log")
            student_backends.append(f"http://127.0.0.1:{port}")

        judge_cmd = [
            str(py_exe), "-B", "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(judge_model), "--served-model-name", "judge-local",
            "--host", "127.0.0.1", "--port", str(j_port),
            "--dtype", "bfloat16", "--gpu-memory-utilization", "0.9",
            "--max-model-len", "32768", "--max-num-seqs", "256",
            "--tensor-parallel-size", "2", "--data-parallel-size", "1",
            "--enable-chunked-prefill", "--enable-prefix-caching",
            "--log-config-file", str(access_cfg),
        ]
        spawn("judge", judge_cmd, {"CUDA_VISIBLE_DEVICES": ",".join(map(str, judge_gpus))}, "judge.log")

        proxy_cmd = [
            str(py_exe), "-B", str(PRO5000_DIR / "serving_proxy.py"),
            "--work", str(work),
            "--student-port", str(s_lb_port), "--student-backends", *student_backends,
            "--judge-port", str(j_proxy_port), "--judge-backends", f"http://127.0.0.1:{j_port}",
        ]
        spawn("proxy", proxy_cmd, {"CUDA_VISIBLE_DEVICES": ""}, "proxy.log")

        for name, proc in managed_procs:
            if name.startswith("student_"):
                port = s0_port if name == "student_0" else s1_port
                print(f"[serving] waiting for {name} (GPU {student_gpus[int(name[-1])]})...", flush=True)
                wait_for_http_health(f"http://127.0.0.1:{port}/health", proc, name, timeout_s=420)
            elif name == "judge":
                print(f"[serving] waiting for judge TP=2 (GPUs {judge_gpus})...", flush=True)
                wait_for_http_health(f"http://127.0.0.1:{j_port}/health", proc, name, timeout_s=600)
            elif name == "proxy":
                wait_for_http_health(f"http://127.0.0.1:{s_lb_port}/health", proc, "proxy-student", timeout_s=30)
                wait_for_http_health(f"http://127.0.0.1:{j_proxy_port}/health", proc, "proxy-judge", timeout_s=30)
        print("[serving] all serving backends & proxies healthy!", flush=True)

        sampler = Sampler(work / "tutor-telemetry.jsonl", tuple(all_gpus), lambda: (), interval=10)
        sampler.start()

        # Phase A: steps 1-2 + save [model, extra]
        print("[phase A] starting steps 1-2 (will save step-2 model+extra checkpoint and stop)...", flush=True)
        cmd_a = [
            str(py_exe), "-B", str(trainer_entry),
            "--config-path", str(repo / "eduardo" / "configs"), "--config-name", "eduardo_base",
            *overrides_a,
        ]
        log_a = (work / "trainer_phaseA.log").open("xb")
        proc_a = None
        try:
            proc_a = subprocess.Popen(
                cmd_a,
                env=dict(env_base, **env_a),
                cwd=work,
                stdin=subprocess.DEVNULL,
                stdout=log_a,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_a.close()
        try:
            rc_a = proc_a.wait()
        finally:
            terminate_pg(proc_a.pid)
            shutil.rmtree(raytmp_a, ignore_errors=True)
        if rc_a != 0:
            raise RuntimeError(f"阶段 3 前两步训练退出异常 rc={rc_a}")

        ckpt_step2 = ckpt_dir / "global_step_2"
        ckpt_info = verify_model_extra_checkpoint(ckpt_step2, world_size=len(tutor_gpus))
        step2_ckpt_bytes = ckpt_info["size_bytes"]
        print(f"[phase A] step-2 [model,extra] checkpoint verified: {ckpt_info}", flush=True)

        # Phase B: fresh trainer resume from global_step_2 -> step 3
        print("[phase B] starting fresh trainer to resume from global_step_2 -> step 3...", flush=True)
        raytmp_b = make_ray_tmp(base)
        proc_b = None
        try:
            overrides_b = make_overrides(raytmp_b, total_steps=3, save_freq=25, resume_step=2)
            env_b = make_trainer_env(raytmp_b, 2, 3, 25, ckpt_hint=step2_ckpt_bytes)
            pcfg.run_preflight(
                python_exe=py_exe,
                trainer_entry=trainer_entry,
                repo=repo,
                work=work,
                tutor_model=tutor_model,
                student_api_base=student_api_base,
                judge_api_base=judge_api_base,
                overrides=overrides_b,
                check_env=dict(env_base, **env_b),
                code_root=CODE_ROOT,
            )
            cmd_b = [
                str(py_exe), "-B", str(trainer_entry),
                "--config-path", str(repo / "eduardo" / "configs"), "--config-name", "eduardo_base",
                *overrides_b,
            ]
            log_b = (work / "trainer_phaseB.log").open("xb")
            try:
                proc_b = subprocess.Popen(
                    cmd_b,
                    env=dict(env_base, **env_b),
                    cwd=work,
                    stdin=subprocess.DEVNULL,
                    stdout=log_b,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log_b.close()
            rc_b = proc_b.wait()
        finally:
            if proc_b is not None:
                terminate_pg(proc_b.pid)
            shutil.rmtree(raytmp_b, ignore_errors=True)
        if rc_b != 0:
            raise RuntimeError(f"阶段 3 第 3 步续训退出异常 rc={rc_b}")

        if sampler is not None:
            sampler.stop()
            sampler = None
        terminate_procs(managed_procs)
        managed_procs.clear()

        summary = summarize_stage3_routea2(
            work,
            layout,
            step2_ckpt_bytes,
            gpu_totals_mib=gpu_totals_mib,
            expected_source_ids=expected_sids,
        )
        if summary["gates_passed"]:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            summary["pilot_ckpts_deleted"] = not ckpt_dir.exists()
        else:
            summary["pilot_ckpts_deleted"] = False

        summary["ckpt_dir"] = str(ckpt_dir)
        summary["post_run_ckpt_fs_free_gb"] = round(shutil.disk_usage(ckpt_root).free / 1e9, 2)
        summary["post_run_disk_free_gb"] = round(shutil.disk_usage("/data").free / 1e9, 2)
        summary["work_dir"] = str(work)
        write_json(work / "stage3_summary.json", summary)

        print("=== STAGE 3 SUMMARY ===")
        for msg in summary["gate_failures"]:
            print(f"[gate_failure] {msg}")
        print_fixed_summary(summary)
        return int(summary["rc"])
    finally:
        if sampler is not None:
            sampler.stop()
        terminate_procs(managed_procs)


if __name__ == "__main__":
    raise SystemExit(main())
