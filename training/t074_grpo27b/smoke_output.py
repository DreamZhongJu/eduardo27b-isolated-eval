"""Public smoke output. The private logs, lock and JSONL rows are untrusted."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
import re
from typing import Callable, Sequence

SERVICES = {s: s + ".log" for s in ("student_0", "student_1", "qwen4_judge", "serving_proxy", "trainer")}
STAGES = ("arguments", "plan", "gpu_guard", "inputs", "judge_probe", "fsdp_wrap",
          "ray_tmp", "configuration", "manifest", "service_start", "health",
          "trainer", "step_audit", "cleanup", "report", "progress", "bootstrap")
GPU_REASONS = ("ALL_8_GPUS_IDLE", "gpu_mem_query_failed", "gpu_mem_parse_error",
               "duplicate_gpu_index", "incomplete_gpu_set", "gpu_memory_busy",
               "gpu_proc_query_failed", "gpu_compute_process_present")
TYPES = ("RuntimeError", "ValueError", "TypeError", "AssertionError", "AttributeError",
         "FileNotFoundError", "ModuleNotFoundError", "ImportError", "PermissionError",
         "TimeoutError", "CalledProcessError", "TimeoutExpired", "JSONDecodeError",
         "UnicodeDecodeError", "KeyError", "IndexError", "OSError", "GateTimeoutError",
         "EngineDeadError", "OutOfMemoryError", "ConfigKeyError", "ConfigAttributeError",
         "ConfigCompositionException", "MissingMandatoryValue", "ValidationError",
         "KeyboardInterrupt", "SystemExit", "Exception")
# Only constants from these tables may be returned, never a capture from a log.
HINTS = (
    ("--language-model-only not found", "--language-model-only not found"),
    ("unrecognized arguments", "unrecognized arguments"),
    ("unrecognized option", "unrecognized option"), ("invalid argument", "invalid argument"),
    ("argument --", "argument error"), ("unexpected keyword argument", "unexpected keyword argument"),
    ("missing mandatory value", "missing mandatory value"), ("not found in config", "unknown config key"),
    ("invalid choice", "invalid choice"),
    ("invalid literal for int", "invalid integer"),
    ("grader failed", "grader failed"),
    ("cudaerrorunsupportedptxversion", "cudaErrorUnsupportedPtxVersion"),
    ("unsupported toolchain", "unsupported toolchain"),
    ("cuda error", "CUDA error"), ("out of memory", "out of memory"),
    ("address already in use", "address already in use"),
    ("no space left", "no space left"), ("nccl", "NCCL"),
    ("profile_encoder_cache", "profile_encoder_cache"),
    ("quota 解析失败", "quota parse failed"), ("/data remaining", "data quota low"),
    ("/dev/shm free", "shared memory low"), ("refusing to reuse", "run directory not clean"),
    ("missing recorded checksum", "missing recorded checksum"),
    ("recorded checksum conflict", "recorded checksum conflict"),
    ("manifest id or order conflict", "manifest ID or order conflict"),
    ("manifest metadata conflict", "manifest metadata conflict"),
    ("prior report conflict", "prior report conflict"),
    ("sft shard count or size conflict", "SFT shard count or size conflict"),
    ("smoke_24", "smoke manifest"), ("missing sft", "SFT weights missing"),
    ("missing student", "student weights missing"), ("missing qwen4", "judge weights missing"),
    ("fsdp2 wrap classes missing", "FSDP2 wrap classes missing"),
    ("tutor architectures", "tutor architecture mismatch"),
    ("no usable ray temp", "Ray socket limit"), ("exited early", "service exited early"),
    ("health check timed out", "health check timed out"),
    ("configuration", "configuration"), ("hydra.errors", "configuration"),
    ("omegaconf.errors", "configuration"), ("config mismatch", "configuration mismatch"), ("config error", "configuration"),
    ("error parsing override", "override parse error"), ("could not override", "override rejected"),
    ("not in struct", "unknown config key"), ("resolved ", "configuration"),
    ("traceback (most recent call last)", "Traceback"),
)
OPTIONS = ("--language-model-only", "--reasoning-parser", "--moe-backend",
           "--disable-flashinfer-autotune", "--tensor-parallel-size", "--max-model-len",
           "--gpu-memory-utilization", "--max-num-seqs", "--dtype", "--enable-prefix-caching",
           "policy_loss.loss_mode", "algorithm.adv_estimator", "algorithm.norm_adv_by_std_in_grpo",
           "data.max_response_length", "per_turn_max_tokens", "lora_rank", "preserve_thinking",
           "omit_teacher_turns", "fsdp_config.model_dtype", "fsdp_config.wrap_policy",
           "trainer.test_freq", "object_store_memory", "save_contents", "use_shm")
OTHER = ("ERROR", "unknown exception", "message withheld", "trainer exited",
         "incomplete steps", "interrupted", "bootstrap failed", "log unavailable",
         "reward_t074", "routeA_reward", "trainer_entry", "fsdp_utils", "configuration frame")
LABELS = frozenset((*TYPES, *OPTIONS, *GPU_REASONS, *OTHER, *(v for _, v in HINTS)))
_TYPE = re.compile(r"\b(" + "|".join(TYPES) + r")\b")
_ERROR = re.compile(r"\b(?:ERROR|FATAL|OOM|Error|error|[A-Za-z0-9_]+(?:Error|Exception))\b")


def diagnostic(line: str) -> str:
    low = line.lower()
    tags = []
    match = _TYPE.search(line)
    if match:
        tags.append(next(t for t in TYPES if t == match[1]))
    if 'File "' in line:
        for key, label in (("training/routeA_reward/", "routeA_reward"),
                           ("reward_t074.py", "reward_t074"), ("trainer_entry.py", "trainer_entry"),
                           ("fsdp_utils.py", "fsdp_utils"), ("config.py", "configuration frame")):
            if key in line:
                tags.append(label)
    tags.extend(label for key, label in HINTS if key in low)
    if tags or _ERROR.search(line) or "argument --" in line:
        tags.extend(key for key in OPTIONS if key in line)
        return " | ".join(dict.fromkeys(tags or ["ERROR"]))
    return ""


def exception_reason(exc: BaseException) -> str:
    kind = next((t for t in TYPES if t == type(exc).__name__), "unknown exception")
    # Never call custom __str__ or repr on arbitrary exception arguments.
    args = BaseException.args.__get__(exc)
    detail = diagnostic(args[0]) if args and type(args[0]) is str else ""
    return " | ".join(dict.fromkeys([kind] + (detail.split(" | ") if detail else [])))


def _render_log_line(raw_lines: Sequence[str], i: int) -> str:
    tag = diagnostic(raw_lines[i])
    return f"L{i + 1}: {tag or 'unknown exception'} [message withheld]"


def extract_earliest_error_snippet(log_path: Path, *, max_head_lines: int = 15,
                                   max_root_lines: int = 10) -> list[str]:
    """Deduplicate fixed diagnostics, retaining later root causes after long stacks."""
    out, seen = [], set()
    try:
        if log_path.is_symlink() or not log_path.is_file():
            return ["log unavailable"]
        with log_path.open(encoding="utf-8", errors="replace") as f:
            for number, line in enumerate(f, 1):
                tag = diagnostic(line)
                if tag and tag not in seen:
                    seen.add(tag)
                    out.append(f"L{number}: {tag} [message withheld]")
                    if len(out) >= max_head_lines + max_root_lines:
                        break
    except Exception:
        out.append("log unavailable")
    return out or ["message withheld"]


def safe_reason(reason: str) -> str:
    tokens = reason.split(" | ")
    if len(tokens) <= len(LABELS) and all(t in LABELS for t in tokens):
        return " | ".join(dict.fromkeys(tokens))
    return diagnostic(reason) or "message withheld"


def format_failure_summary(*, run_dir: Path, error_message: str,
                           failed_logs: Sequence[tuple[str, str]], stage: str = "trainer",
                           service_rc: dict | None = None) -> str:
    lines = ["===FAILURE_SUMMARY_BEGIN===",
             "failure_stage: " + (stage if stage in STAGES else "bootstrap"),
             "failure_reason: " + safe_reason(error_message)]
    for service, filename in SERVICES.items():
        if (service, filename) not in failed_logs:
            continue
        rc = (service_rc or {}).get(service)
        value = str(rc) if type(rc) is int and -255 <= rc <= 255 else "unknown"
        lines.append(f"failed_service: {service} rc={value}")
        lines.extend(extract_earliest_error_snippet(run_dir / filename))
    lines.append("===FAILURE_SUMMARY_END===")
    return "\n".join(lines)


def receipt(emit: Callable, status: str, rc: int) -> None:
    emit(f"status: {status}")
    emit(f"rc: {rc}")
    emit("calls: 0")
    emit(f"failures: {int(rc != 0)}")


def _rows(path: Path):
    if path.is_symlink():
        raise ValueError()
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError()
                    yield row


def counts(run_dir: Path, emit: Callable) -> None:
    try:
        steps = sum(row.get("event") == "step_update_audit"
                    for row in _rows(run_dir / "t074_step_audit.jsonl"))
        emit(f"steps_done: {steps}/3")
    except Exception:
        emit("steps_done: unavailable")
    try:
        lessons = student = grader = student_unclosed_tag = 0
        for row in _rows(run_dir / "transcripts" / "t074_lessons.jsonl"):
            lessons += 1
            if row.get("reject_category") == "student_unclosed_tag":
                student_unclosed_tag += 1
            if not isinstance(row["posttest_trials"], list):
                raise ValueError()
            for variants in row["posttest_trials"]:
                if not isinstance(variants, list):
                    raise ValueError()
                student += variants.count("student_failed")
                grader += variants.count("grader_failed")
        emit(f"lessons_done: {lessons}/96")
        emit(f"student_failed: {student}")
        emit(f"grader_failed: {grader}")
        emit(f"student_unclosed_tag_lessons: {student_unclosed_tag}")
    except Exception:
        emit("lessons_done: unavailable")


_FLAGS = {
    "status": ("T074_SMOKE_FAILED", "T074_SMOKE_DONE", "GPU_BUSY_ABORT", "CHECK_ONLY_OK"),
    "gpus_after_ok": ("True", "False"),
    "gpus_after_reason": GPU_REASONS,
    "gpu_guard_reason": GPU_REASONS,
    "ray_tmp_kept": ("True",),
    "lora_ckpt_save_method": ("verl_builtin_lora_adapter", "fallback_standalone_lora_export"),
    "lora_ckpt_reload_exact_match": ("True", "False"),
}


def checkpoint_flags(run_dir: Path, emit: Callable) -> None:
    path = run_dir / "t074_smoke_summary.json"
    if path.is_file() and not path.is_symlink():
        row = json.loads(path.read_text(encoding="utf-8")).get("lora_ckpt_verify") or {}
        method = row.get("save_method")
        if method in _FLAGS["lora_ckpt_save_method"]:
            emit(f"lora_ckpt_save_method: {method}")
        if type(row.get("reload_exact_match")) is bool:
            emit(f"lora_ckpt_reload_exact_match: {row['reload_exact_match']}")
        n = row.get("full_model_shards_found")
        if type(n) is int and 0 <= n <= 999:
            emit(f"lora_ckpt_full_model_shards: {n}")


_RESULT = "t074_launcher_result.json"


def publish_result(run_dir: Path, rc: int, record: list[str]) -> None:
    """Atomically publish only the launcher's own public fields, separate from its log."""
    tmp = tempfile.NamedTemporaryFile(mode="w", dir=run_dir, delete=False, encoding="utf-8")
    try:
        with tmp:
            json.dump([run_dir.stat().st_ino, rc, record], tmp)
        os.replace(tmp.name, run_dir / _RESULT)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _result_lines(run_dir: Path):
    path = run_dir / _RESULT
    if path.is_symlink():
        raise ValueError()
    if path.exists():
        if not path.is_file() or path.stat().st_size > 262144:
            raise ValueError()
        inode, rc, record = json.loads(path.read_text(encoding="utf-8"))
        if type(inode) is not int or inode != run_dir.stat().st_ino:
            raise ValueError()
        if type(rc) is not int or not -255 <= rc <= 255 or not isinstance(record, list):
            raise ValueError()
        lines = "\n".join(record).splitlines()
        # Only a complete independent result for this run can establish success.
        expected = ["status: T074_SMOKE_FAILED" if rc else "status: T074_SMOKE_DONE",
                    f"rc: {rc}", "calls: 0", f"failures: {int(rc != 0)}"]
        terminal = [line for line in lines if line.startswith(("status:", "rc:", "calls:", "failures:"))]
        if terminal != expected:
            raise ValueError()
        if not rc:
            if lines[-4:] != expected or any(line.startswith(("failure_", "failed_service:", "==="))
                                             for line in lines):
                raise ValueError()
            return lines
        return _complete_failure(lines, lines.index(expected[0]))

    # Bootstrap and input failures may precede creation of the run directory.
    # Log text alone can never prove success. Stop at the first failed receipt.
    log = run_dir.with_name(run_dir.name + "_launcher.log")
    if log.is_symlink() or not log.is_file():
        return None
    lines = []
    with log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("status:"):
                if lines:
                    break
                if line not in ("status: T074_SMOKE_FAILED", "status: GPU_BUSY_ABORT"):
                    raise ValueError()
            elif not lines:
                continue
            lines.append(line)
            if line == "===FAILURE_SUMMARY_END===":
                break
    return _complete_failure(lines) if lines else []


def _complete_failure(output, start=0):
    lines = output[start:]
    if (len(lines) < 8 or not re.fullmatch(r"rc: -?[1-9][0-9]{0,2}", lines[1])
            or lines[2:4] != ["calls: 0", "failures: 1"]
            or lines.count("===FAILURE_SUMMARY_BEGIN===") != 1
            or lines[-1] != "===FAILURE_SUMMARY_END==="
            or not any(x.startswith("failure_stage: ") for x in lines)):
        raise ValueError()
    return output


def progress(base: Path, run_dir: Path | None, emit: Callable) -> int:
    """Read only fixed paths. Never source the lock or replay the launcher summary."""
    if run_dir is None:
        root = base / "runs" / "t074_grpo27b_v1" / "smoke"
        lock = root / ".smoke_v8_launched.lock"
        if lock.is_symlink():
            raise ValueError()
        if not lock.exists():
            emit("status: NOT_LAUNCHED")
            return 0
        if not lock.is_file() or lock.stat().st_size > 4096:
            raise ValueError()
        values = [x[8:] for x in lock.read_text(encoding="utf-8").splitlines() if x.startswith("RUN_DIR=")]
        if len(values) != 1:
            raise ValueError()
        run_dir = Path(values[0])
        if run_dir.parent != root or not re.fullmatch(r"smoke_v8_[0-9]{8}_[0-9]{6}", run_dir.name):
            raise ValueError()
    if run_dir.is_symlink():
        raise ValueError()
    counts(run_dir, emit)
    lines = _result_lines(run_dir)
    if lines is None:
        emit("status: LOG_UNAVAILABLE")
        return 1
    fields, services = {}, {}
    stage, reason = "bootstrap", "message withheld"
    seen = set()
    for line in lines:
        key, sep, val = line.rstrip("\r\n").partition(": ")
        if not sep:
            continue
        if key in (*_FLAGS, "rc", "trainer_rc", "failure_stage", "failure_reason", "calls", "failures",
                   "incomplete_steps", "lora_ckpt_full_model_shards", "smoke_report_error"):
            if key in seen:
                raise ValueError()
            seen.add(key)
        if key in _FLAGS and val in _FLAGS[key]:
            fields[key] = val
        elif key in ("rc", "trainer_rc") and re.fullmatch(r"-?[0-9]{1,3}", val) and -255 <= int(val) <= 255:
            fields[key] = int(val)
        elif key == "incomplete_steps" and re.fullmatch(r"[0-3]/[23]", val):
            fields[key] = val
        elif key == "lora_ckpt_full_model_shards" and re.fullmatch(r"[0-9]{1,3}", val):
            fields[key] = int(val)
        elif key == "failure_stage" and val in STAGES:
            stage = val
        elif key == "smoke_report_error":
            fields[key] = safe_reason(val)
        elif key == "failure_reason":
            reason = safe_reason(val)
        elif key == "failed_service":
            name, _, code = val.partition(" rc=")
            if name in SERVICES:
                if name in services:
                    raise ValueError()
                services[name] = int(code) if re.fullmatch(r"-?[0-9]{1,3}", code) else None
    if "status" not in fields:
        emit("status: NO_FINAL_FLAGS_YET")
        return 0
    if "rc" not in fields:
        raise ValueError()
    for k, v in fields.items():
        emit(f"{k}: {v}")
    if fields["status"] in ("T074_SMOKE_FAILED", "GPU_BUSY_ABORT"):
        emit(format_failure_summary(run_dir=run_dir, error_message=reason, stage=stage,
                                    failed_logs=[(s, SERVICES[s]) for s in services],
                                    service_rc=services))
    return 0
