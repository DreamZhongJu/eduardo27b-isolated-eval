"""T-070 Stage 2 entrypoint (Test-500 full ablation grid + A7/A1 source-masked post-test).

Per T-070 v2 Inbox #2 (user approved same-batch rerun of A1 / A4 / A7) & Inbox #5:
  - 7 arms same-batch standard rollout + post-test: A1..A7 (499 unique problems x 4 = 1,996 segs/arm)
  - Interleaving across 2 tutor TP2 slots on 8 GPUs (Student 8B + Qwen4 resident across both groups):
      * Group 1 (base_sft_group): A1, A2, A3, A6 (Qwen3.6-27B TP2) + A7 (CS-BSP-27B-SFT TP2),
        interleaved per problem.
      * Group 2 (eduardo_group): A4, A5 (2 x Eduardo-27B TP2), interleaved per problem.
      * Cross-group comparisons explicitly annotated.
  - Dialogue-level concurrency semaphore (``slot_sem``) for high vLLM prefix-cache hit rate +
    JSONL checkpoint resume by ``(arm_id, source_id, dialogue_idx)``.
  - A7 merged weight handling (Inbox #5): verifies ``/dev/shm/zhujie_a_group/t053_work/cs_bsp_27b_sft_merged``
    2-shard SHA-256 before Group 1; if lost after Pro 5000 reboot, automatically CPU re-merges
    from ``/data/.../t053_cs_bsp_27b_v1/sft_best_adapter_backup`` (``23b4df39...``) and re-verifies.
  - Source-masked post-test on A7 and A1 (gated on Stage 1 Echo screening passing).
  - Pre-flight hard assertions: locked_manifest.json, T-056 6 weight manifests, pretest SHA-256
    prefix ``4ae4cf5f``, 499 self-built / 493 author unique problems, 1,996 segs/arm, 16x post-test,
    bf16, math-verify==0.8.0, latex2sympy2_extended==1.10.2, GPU release <= 50 MiB.

Hard safety gate:
  - Stage 2 refuses live execution without explicit ``--confirm-stage2-approved``.
  - Supports ``--dry-run`` (0 GPU, zero test-file reads) for Stage 0/1 verification.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from training.t056_test500.weights_lock import (
    LOCKED_ADAPTER_SHA256,
    LOCKED_MERGED_SHARDS,
    ensure_sft_merged_and_verify,
    sha256_file,
)
from training.t070_csbsp_supplement.arm_configs import (
    DEFAULT_MODEL_PATHS,
    PRO5000_BASE,
    STAGE2_ARMS,
    assert_locked_manifest_unchanged,
    assert_no_forbidden_stage01_path,
    build_all_t070_arm_specs,
    export_locked_config_manifest,
    sha256_canonical_json,
)
from training.t070_csbsp_supplement.gpu_budget import estimate_t070_gpu_hours
from training.t070_csbsp_supplement.stats import (
    ArmModeFailureTracker,
    compute_phase2_five_rates,
    evaluate_primary_grid,
    evaluate_test_masking_retention,
    should_retry_slot,
)

LOCKED_T056_PRETEST_SHA256_PREFIX = "4ae4cf5f"
EXPECTED_TEST_SELFBUILT_PROBLEMS = 499
EXPECTED_TEST_AUTHOR_PROBLEMS = 493
EXPECTED_TEST_POSTTEST_ITEMS = 1982
EXPECTED_SEGS_PER_ARM = 1996
EXPECTED_POSTTEST_K = 16
EXPECTED_WEIGHT_MANIFEST_COUNT = 6

GROUP1_BASE_SFT_ARMS: tuple[str, ...] = ("A1", "A2", "A3", "A6", "A7")
GROUP2_EDUARDO_ARMS: tuple[str, ...] = ("A4", "A5")
DEFAULT_STAGE2_MASK_ARMS: tuple[str, ...] = ("A7", "A1")


def build_stage2_interleaved_schedules(
    problem_ids: Sequence[str],
    *,
    dialogues_per_problem: int = 4,
) -> dict[str, list[tuple[str, str, int]]]:
    """Build per-problem interleaved schedules for Group 1 (base/SFT) and Group 2 (Eduardo)."""
    g1: list[tuple[str, str, int]] = []
    g2: list[tuple[str, str, int]] = []
    for d_idx in range(int(dialogues_per_problem)):
        for pid in problem_ids:
            for arm in GROUP1_BASE_SFT_ARMS:
                g1.append((str(pid), arm, d_idx))
            for arm in GROUP2_EDUARDO_ARMS:
                g2.append((str(pid), arm, d_idx))
    return {"base_sft_group": g1, "eduardo_group": g2}


def assert_t056_preflight_locks(
    *,
    weight_manifests: Sequence[str],
    pretest_sha256: str,
    n_selfbuilt_problems: int,
    n_author_problems: int,
    n_posttest_items: int,
    segs_per_arm: int,
    posttest_k: int,
) -> None:
    """Hard pre-flight checks required by T-070 v2 Review #12."""
    if len(weight_manifests) != EXPECTED_WEIGHT_MANIFEST_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_WEIGHT_MANIFEST_COUNT} T-056 weight manifests, got {len(weight_manifests)}"
        )
    if not str(pretest_sha256).startswith(LOCKED_T056_PRETEST_SHA256_PREFIX):
        raise AssertionError(
            f"Pretest SHA-256 {pretest_sha256!r} does not match locked prefix {LOCKED_T056_PRETEST_SHA256_PREFIX!r}"
        )
    if int(n_selfbuilt_problems) != EXPECTED_TEST_SELFBUILT_PROBLEMS:
        raise AssertionError(f"Expected {EXPECTED_TEST_SELFBUILT_PROBLEMS} selfbuilt problems, got {n_selfbuilt_problems}")
    if int(n_author_problems) != EXPECTED_TEST_AUTHOR_PROBLEMS:
        raise AssertionError(f"Expected {EXPECTED_TEST_AUTHOR_PROBLEMS} author problems, got {n_author_problems}")
    if int(n_posttest_items) != EXPECTED_TEST_POSTTEST_ITEMS:
        raise AssertionError(f"Expected {EXPECTED_TEST_POSTTEST_ITEMS} posttest items, got {n_posttest_items}")
    if int(segs_per_arm) != EXPECTED_SEGS_PER_ARM:
        raise AssertionError(f"Expected {EXPECTED_SEGS_PER_ARM} segs/arm, got {segs_per_arm}")
    if int(posttest_k) != EXPECTED_POSTTEST_K:
        raise AssertionError(f"Expected posttest_k={EXPECTED_POSTTEST_K}, got {posttest_k}")


def ensure_a7_merged_ready(
    *,
    base_dir: Path = Path(PRO5000_BASE),
    shm_merged_dir: Path = Path(DEFAULT_MODEL_PATHS["cs_bsp_27b_sft"]),
    allow_cpu_remerge: bool = True,
) -> dict[str, Any]:
    """Verify A7 merged 2-shard SHA-256 in /dev/shm; CPU re-merge from /data adapter if lost (Inbox #5)."""
    adapter_backup = base_dir / "runs" / "t053_cs_bsp_27b_v1" / "sft_best_adapter_backup"
    base_qwen = base_dir / "weights" / "Qwen3.6-27B"
    return ensure_sft_merged_and_verify(
        adapter_backup_dir=adapter_backup,
        base_qwen_dir=base_qwen,
        shm_merged_dir=shm_merged_dir,
        expected_adapter_sha256=LOCKED_ADAPTER_SHA256,
        expected_merged_shards=LOCKED_MERGED_SHARDS,
        allow_cpu_remerge=allow_cpu_remerge,
        require_shm_prefix="/dev/shm/",
    )


def load_completed_slots_jsonl(jsonl_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load completed (source_id, dialogue_idx) records from a 0600 JSONL checkpoint for resume."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return out
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[(str(rec["source_id"]), int(rec["dialogue_idx"]))] = rec
    return out


def _append_jsonl_0600(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line)


SOURCE_MASK_DISABLED_NOTE = "未做（阶段 1 Echo 未过筛）"


def assert_source_mask_allowed(
    enable_source_mask: bool,
    stage1_summary_json: Optional[str | Path],
) -> None:
    """Inbox #9 #1: Refuse Test-500 source-masking unless Stage 1 summary has echo_screen_passed == True."""
    if not enable_source_mask:
        return
    if not stage1_summary_json:
        raise PermissionError(
            "HARD STOP: --enable-source-mask requires --stage1-summary-json with echo_screen_passed == True."
        )
    p = Path(stage1_summary_json)
    if not p.is_file():
        raise PermissionError(
            f"HARD STOP: --enable-source-mask refused; missing Stage 1 summary: {p}"
        )
    obj = json.loads(p.read_text(encoding="utf-8"))
    passed = bool(((obj.get("echo_screening") or {}).get("screen_passed")) is True)
    if not passed:
        raise PermissionError(
            f"HARD STOP: --enable-source-mask refused; Stage 1 echo_screen_passed is not True in {p} "
            f"(来源遮蔽：{SOURCE_MASK_DISABLED_NOTE})."
        )


def build_stage2_plan(
    *,
    run_dir: str,
    enable_source_mask: bool = False,
    mask_arms: Sequence[str] = DEFAULT_STAGE2_MASK_ARMS,
) -> dict[str, Any]:
    """Return the frozen Stage 2 execution plan (zero test-set files read)."""
    specs = build_all_t070_arm_specs()
    assert set(GROUP1_BASE_SFT_ARMS) | set(GROUP2_EDUARDO_ARMS) == set(STAGE2_ARMS)
    for a in mask_arms:
        if a not in STAGE2_ARMS:
            raise ValueError(f"Invalid Stage 2 mask arm: {a!r}")

    budget = estimate_t070_gpu_hours()
    return {
        "stage": "stage2_test500",
        "run_dir": str(run_dir),
        "same_batch_rerun_approved": True,
        "arms_all": list(STAGE2_ARMS),
        "a7_weight_policy": {
            "shm_merged_dir": DEFAULT_MODEL_PATHS["cs_bsp_27b_sft"],
            "data_adapter_backup": f"{PRO5000_BASE}/runs/t053_cs_bsp_27b_v1/sft_best_adapter_backup",
            "adapter_sha256": LOCKED_ADAPTER_SHA256,
            "merged_shards_sha256": dict(LOCKED_MERGED_SHARDS),
            "on_reboot_missing": "cpu_remerge_from_data_adapter_and_reverify_shards",
        },
        "qwen4_weight_policy": {
            "configured_path": DEFAULT_MODEL_PATHS["qwen4_judge"],
            "preflight": "verify_exists_config_index_and_shards_hard_stop_no_autocopy",
        },
        "interleave_groups": {
            "group1_base_sft": {
                "arms": list(GROUP1_BASE_SFT_ARMS),
                "gpu_layout": {
                    "qwen36_27b_tp2": "0,1",
                    "cs_bsp_27b_sft_tp2": "2,3",
                    "qwen4_tp2": "4,5",
                    "students_2x": ["6", "7"],
                },
            },
            "group2_eduardo": {
                "arms": list(GROUP2_EDUARDO_ARMS),
                "gpu_layout": {
                    "eduardo_27b_tp2_slot0": "0,1",
                    "eduardo_27b_tp2_slot1": "2,3",
                    "qwen4_tp2": "4,5 (resident)",
                    "students_2x": ["6", "7 (resident)"],
                },
            },
        },
        "source_mask_enabled": bool(enable_source_mask),
        "source_mask_status": "开启（Stage 1 Echo 过筛）" if enable_source_mask else SOURCE_MASK_DISABLED_NOTE,
        "source_mask_arms": list(mask_arms) if enable_source_mask else [],
        "expected_locks": {
            "weight_manifests": EXPECTED_WEIGHT_MANIFEST_COUNT,
            "pretest_sha256_prefix": LOCKED_T056_PRETEST_SHA256_PREFIX,
            "selfbuilt_problems": EXPECTED_TEST_SELFBUILT_PROBLEMS,
            "author_problems": EXPECTED_TEST_AUTHOR_PROBLEMS,
            "posttest_items": EXPECTED_TEST_POSTTEST_ITEMS,
            "segs_per_arm": EXPECTED_SEGS_PER_ARM,
            "posttest_k": EXPECTED_POSTTEST_K,
        },
        "arm_config_hashes": {a: specs[a].config_hash() for a in STAGE2_ARMS},
        "gpu_budget": budget["stage2_test500_7arms_no_mask_by_group"],
    }


async def _run_stage2_group_async(args: argparse.Namespace) -> int:
    """Execute one Stage 2 interleave group (base_sft_group or eduardo_group) or summarize.

    Supports ``--dataset test500`` (full Test-500, requires ``--confirm-stage2-approved``)
    and ``--dataset dev_smoke`` (Dev 3 problems x 7 arms x 1 seg = 21 segs, standard post-test
    ONLY, ZERO test-set reads; Inbox #9 #3) using the EXACT same ``_run_one`` loop.
    """
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer

    from training.cs_bsp_t051.qwen4_judges import Qwen4HybridGrader
    from training.t049_test_sw.pretest import load_pretest_ckpt
    from training.t070_csbsp_supplement.live_rollout import (
        evaluate_dialogue_posttest_mode,
        rollout_t070_dialogue,
        verify_qwen4_weight_lock,
    )

    is_dev_smoke = str(getattr(args, "dataset", "test500")) == "dev_smoke"
    if is_dev_smoke and args.enable_source_mask:
        raise ValueError("Dev smoke runs standard post-test ONLY (source-masking forbidden).")
    assert_source_mask_allowed(bool(args.enable_source_mask), getattr(args, "stage1_summary_json", None))

    base_path = Path(args.base)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    transcripts_dir = run_dir / "transcripts"
    transcripts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    specs = build_all_t070_arm_specs()
    manifest_info = assert_locked_manifest_unchanged(run_dir / "locked_manifest.json", specs)
    manifest_sha = manifest_info["manifest_sha256"]

    if args.group == "summarize":
        if is_dev_smoke:
            raise ValueError("summarize is not used for dev_smoke")
        return _summarize_stage2(run_dir, manifest_sha=manifest_sha, enable_source_mask=args.enable_source_mask)

    # Pre-flight Qwen4 weight existence & hardcoded config/index SHA-256 + shard count/bytes check (Inbox #11 #1)
    t056_lock_path = base_path / "runs" / "t056_test500_cs_bsp_27b_v1" / "locks" / "weights_lock.json"
    qwen4_info = verify_qwen4_weight_lock(
        qwen4_dir=base_path / "weights" / "Qwen4-35B-A3B",
        t056_weights_lock_json=t056_lock_path if t056_lock_path.is_file() else None,
    )

    a7_info: Optional[dict[str, Any]] = None
    if args.group == "base_sft_group":
        a7_info = ensure_a7_merged_ready(base_dir=base_path, allow_cpu_remerge=True)
        group_arms = GROUP1_BASE_SFT_ARMS
    elif args.group == "eduardo_group":
        group_arms = GROUP2_EDUARDO_ARMS
    else:
        raise ValueError(f"Unknown Stage 2 group: {args.group!r}")

    if is_dev_smoke:
        # Strict anti-test-set guard: Dev-100 ONLY (never imports or touches Test-500!)
        from training.cs_bsp_t051.dataset_and_pretest import load_t051_dev100_dataset
        from training.cs_bsp_t052.eval_dev100_4b import (
            _seed_t051_author_lookup_cache,
            attach_t051_pretest_strict,
        )
        from training.routeA2_train.prepare_parquet import DEFAULT_T026_VAL_PARQUET

        dev_pretest_path = Path(args.dev_pretest_path)
        for p in (base_path, run_dir, dev_pretest_path, DEFAULT_T026_VAL_PARQUET):
            assert_no_forbidden_stage01_path(p)
        pretest_map = load_pretest_ckpt(dev_pretest_path)
        if len(pretest_map) != 278:
            raise AssertionError(f"Expected 278 Dev pretest keys, got {len(pretest_map)}")
        _seed_t051_author_lookup_cache(base_path, run_dir)
        ds = load_t051_dev100_dataset(
            base=base_path,
            run_dir=run_dir,
            val_parquet=DEFAULT_T026_VAL_PARQUET,
            verify_sha256=True,
        )
        all_dev_problems, _ = attach_t051_pretest_strict(ds["problems"], pretest_map)
        problems = all_dev_problems[: int(args.smoke_problems)]
    else:
        from training.t056_test500.dataset_500 import apply_pretest_weights_500, build_test500_union

        pretest_path = Path(args.t056_pretest_ckpt)
        pretest_sha = sha256_file(pretest_path)
        pretest_map = load_pretest_ckpt(pretest_path)
        ds = build_test500_union(
            base_path / "t021_bundle",
            base_path / "data" / "author494_eval" / "test.parquet",
            require_exact_totals=True,
        )
        problems = apply_pretest_weights_500(ds["problems"], pretest_map, strict_no_extra=True)
        weight_manifests = (
            [x.strip() for x in args.verified_weight_manifests.split(",") if x.strip()]
            if args.verified_weight_manifests
            else (
                sorted((json.loads(t056_lock_path.read_text(encoding="utf-8")).get("models") or {}).keys())
                if t056_lock_path.is_file()
                else []
            )
        )
        assert_t056_preflight_locks(
            weight_manifests=weight_manifests,
            pretest_sha256=pretest_sha,
            n_selfbuilt_problems=int(ds["stats"]["selfbuilt_count"]),
            n_author_problems=int(ds["stats"]["author_dedup_count"]),
            n_posttest_items=int(ds["stats"]["total_posttest_items"]),
            segs_per_arm=len(problems) * int(args.dialogues_per_problem),
            posttest_k=EXPECTED_POSTTEST_K,
        )

    prob_by_id = {str(p["source_id"]): p for p in problems}
    pids = [str(p["source_id"]) for p in problems]
    schedule = build_stage2_interleaved_schedules(
        pids, dialogues_per_problem=int(args.dialogues_per_problem)
    )[args.group]

    arm_endpoints = json.loads(Path(args.arm_endpoints_json).read_text(encoding="utf-8"))
    tokenizers = {
        a: AutoTokenizer.from_pretrained(
            arm_endpoints[a]["tokenizer_path"], local_files_only=True, trust_remote_code=False
        )
        for a in group_arms
    }
    tutor_clients = {
        a: [
            AsyncOpenAI(base_url=u, api_key=args.api_key, timeout=600.0, max_retries=0)
            for u in arm_endpoints[a]["api_bases"]
        ]
        for a in group_arms
    }
    student_clients = [
        AsyncOpenAI(base_url=u.strip(), api_key=args.api_key, timeout=300.0, max_retries=0)
        for u in str(args.student_api_bases).split(",")
        if u.strip()
    ]
    qwen4_client = AsyncOpenAI(
        base_url=args.qwen4_api_base, api_key=args.api_key, timeout=300.0, max_retries=0
    )
    grader = Qwen4HybridGrader(
        client=qwen4_client, model=args.qwen4_model_name, semaphore=asyncio.Semaphore(24)
    )

    # Load existing checkpoints for resume
    done_by_arm = {
        a: load_completed_slots_jsonl(transcripts_dir / f"{a}.jsonl") for a in group_arms
    }

    # Dialogue-level & request-level semaphores (keeps vLLM prefix cache hot & prevents 8B post-test timeouts)
    slot_sem = asyncio.Semaphore(int(args.concurrency))
    tutor_sem = asyncio.Semaphore(int(args.concurrency))
    student_sem = asyncio.Semaphore(int(args.concurrency))
    student_posttest_sem = asyncio.Semaphore(min(16, max(4, int(args.concurrency))))
    trackers: dict[tuple[str, str], ArmModeFailureTracker] = {}
    lock = asyncio.Lock()
    total_calls = 0
    total_failures = 0
    mask_checks = 0
    a2_smoke_telemetry: list[dict[str, Any]] = []
    t0 = time.monotonic()

    def _tr(arm: str, mode: str) -> ArmModeFailureTracker:
        k = (arm, mode)
        if k not in trackers:
            trackers[k] = ArmModeFailureTracker(arm_id=arm, mode=mode)
        return trackers[k]

    async def _run_one(idx: int, pid: str, arm_id: str, d_idx: int) -> None:
        nonlocal total_calls, total_failures, mask_checks
        if (pid, d_idx) in done_by_arm[arm_id]:
            return
        async with slot_sem:
            prob = prob_by_id[pid]
            spec = specs[arm_id]
            t_clis = tutor_clients[arm_id]
            t_cli = t_clis[idx % len(t_clis)]
            s_cli = student_clients[idx % len(student_clients)]
            t_model = str(arm_endpoints[arm_id]["served_model_name"])

            roll: dict[str, Any] = {}
            c_acc = 0
            f_acc = 0
            for attempt in range(3):
                roll = await rollout_t070_dialogue(
                    spec=spec,
                    problem=str(prob["problem"]),
                    gold_answer=str(prob["answer"]),
                    tutor_client=t_cli,
                    tutor_model=t_model,
                    student_client=s_cli,
                    student_model=args.student_model_name,
                    grader=grader,
                    tokenizer=tokenizers[arm_id],
                    tutor_semaphore=tutor_sem,
                    student_semaphore=student_sem,
                )
                c_acc += int(roll["calls"])
                f_acc += int(roll["failures"])
                _tr(arm_id, "rollout").record_attempt(
                    calls=roll["calls"], failures=roll["failures"], is_retry=(attempt > 0)
                )
                if not should_retry_slot(
                    tech_failed=bool(roll["tech_failed"]),
                    attempt_idx=attempt,
                    normal_blank_or_hit_cap=bool(roll["blanked_turns"] > 0 or roll["hit_10"] or roll["truncated_seq"]),
                ):
                    break

            modes = (
                ("standard", "source_masked")
                if (args.enable_source_mask and arm_id in DEFAULT_STAGE2_MASK_ARMS)
                else ("standard",)
            )
            mode_results: dict[str, Any] = {}
            m_ok = 0
            for m in modes:
                pt: dict[str, Any] = {}
                for attempt in range(3):
                    pt = await evaluate_dialogue_posttest_mode(
                        prob=prob,
                        dialogue_messages=roll["messages"],
                        mode=m,
                        dialogue_idx=d_idx,
                        student_clients=student_clients,
                        student_model=args.student_model_name,
                        grader=grader,
                        student_semaphore=student_posttest_sem,
                        rr_offset=idx,
                    )
                    c_acc += int(pt["calls"])
                    f_acc += int(pt["failures"])
                    _tr(arm_id, f"posttest_{m}").record_attempt(
                        calls=pt["calls"], failures=pt["failures"], is_retry=(attempt > 0)
                    )
                    if not should_retry_slot(tech_failed=bool(pt["tech_failed"]), attempt_idx=attempt):
                        break
                if pt.get("mask_integrity_ok"):
                    m_ok += 1
                mode_results[m] = pt

            rec = {
                "arm_id": arm_id,
                "source_id": pid,
                "dialogue_idx": d_idx,
                **{k: v for k, v in roll.items() if k != "token_metrics"},
                "posttest_modes": mode_results,
            }
            async with lock:
                total_calls += c_acc
                total_failures += f_acc
                mask_checks += m_ok
                if arm_id == "A2":
                    a2_turns = int(roll.get("tutor_turns", 0))
                    a2_msg_counts = list(roll.get("a2_teacher_msg_counts", []))
                    if not roll.get("tutor_failed"):
                        assert a2_turns == len(a2_msg_counts), (
                            f"A2 turn count mismatch: tutor_turns={a2_turns} != len(msg_counts)={len(a2_msg_counts)}"
                        )
                    a2_smoke_telemetry.append(
                        {
                            "source_id": pid,
                            "dialogue_idx": d_idx,
                            "assume_thinking": bool(roll.get("assume_thinking")),
                            "teacher_turns": a2_turns,
                            "teacher_msg_counts": a2_msg_counts,
                        }
                    )
                _append_jsonl_0600(transcripts_dir / f"{arm_id}.jsonl", rec)

    await asyncio.gather(
        *[_run_one(i, pid, arm, d_idx) for i, (pid, arm, d_idx) in enumerate(schedule)]
    )
    for tr in trackers.values():
        tr.check_abort()

    wall_s = round(time.monotonic() - t0, 2)
    segs_done = len(schedule)
    segs_per_hour = round((segs_done / wall_s) * 3600.0, 2) if wall_s > 0 else 0.0
    prefix = "T070_STAGE2_DEV_SMOKE" if is_dev_smoke else "T070_STAGE2"
    print(f"status: {prefix}_{args.group.upper()}_DONE")
    print("rc: 0")
    print(f"dataset: {'dev_smoke' if is_dev_smoke else 'test500'}")
    print(f"group: {args.group}")
    print(f"segments_completed: {segs_done}")
    print(f"calls: {total_calls}")
    print(f"failures: {total_failures}")
    print(f"wall_seconds: {wall_s}")
    print(f"throughput_segs_per_hour: {segs_per_hour}")
    print(f"source_mask_status: {'开启（Stage 1 Echo 过筛）' if args.enable_source_mask else SOURCE_MASK_DISABLED_NOTE}")
    print(f"locked_manifest_sha256: {manifest_sha}")
    for a in group_arms:
        print(f"arm_hash_{a}: {specs[a].config_hash()}")
    print(
        f"qwen4_weight_check: ok={qwen4_info['qwen4_ok']} symlink={qwen4_info['is_symlink']} "
        f"realpath={qwen4_info['realpath']} shards={qwen4_info['n_shards_verified']} "
        f"config_sha256={qwen4_info['config_sha256'][:16]} index_sha256={(qwen4_info['index_sha256'] or '')[:16]}"
    )
    if a7_info is not None:
        print(f"a7_merged_check: {json.dumps({k: v for k, v in a7_info.items() if k != 'shards'}, sort_keys=True, ensure_ascii=False)}")
        print(f"a7_locked_shards_sha256: {json.dumps(LOCKED_MERGED_SHARDS, sort_keys=True)}")
    if a2_smoke_telemetry:
        for item in sorted(a2_smoke_telemetry, key=lambda x: (x["source_id"], x["dialogue_idx"])):
            print(
                f"a2_check_{item['source_id']}_d{item['dialogue_idx']}: "
                f"assume_thinking={item['assume_thinking']} turns={item['teacher_turns']} "
                f"teacher_msg_counts={item['teacher_msg_counts']}"
            )
    print(f"mask_integrity_checks_passed: {mask_checks}")

    for clis in tutor_clients.values():
        for c in clis:
            await c.close()
    for c in student_clients + [qwen4_client]:
        await c.close()
    return 0


def _summarize_stage2(run_dir: Path, *, manifest_sha: str, enable_source_mask: bool) -> int:
    """Pure CPU Stage 2 summary: Bonferroni 98.75% primary grid + A7/A1 masking retention."""
    tdir = run_dir / "transcripts"
    std_by_arm: dict[str, list[dict[str, Any]]] = {}
    srcmask_by_arm: dict[str, list[dict[str, Any]]] = {}
    p2_by_arm: dict[str, Any] = {}

    for arm in STAGE2_ARMS:
        loaded = load_completed_slots_jsonl(tdir / f"{arm}.jsonl")
        raw_recs = list(loaded.values())
        std_by_arm[arm] = []
        srcmask_by_arm[arm] = []
        for r in raw_recs:
            pm = r.get("posttest_modes") or {}
            st = pm.get("standard") or {}
            std_by_arm[arm].append(
                {
                    "source_id": r["source_id"],
                    "dialogue_idx": r["dialogue_idx"],
                    "tech_failed": bool(r.get("tech_failed", False) or st.get("tech_failed", False)),
                    "wnorm_g_over_w": st.get("wnorm_g_over_w"),
                    "author_transfer_g": st.get("author_transfer_g"),
                }
            )
            if "source_masked" in pm:
                sm = pm["source_masked"]
                srcmask_by_arm[arm].append(
                    {
                        "source_id": r["source_id"],
                        "dialogue_idx": r["dialogue_idx"],
                        "tech_failed": bool(r.get("tech_failed", False) or sm.get("tech_failed", False)),
                        "wnorm_g_over_w": sm.get("wnorm_g_over_w"),
                        "author_transfer_g": sm.get("author_transfer_g"),
                    }
                )
        p2_by_arm[arm] = compute_phase2_five_rates(raw_recs)

    grid = evaluate_primary_grid(std_by_arm, same_batch=True)
    summary: dict[str, Any] = {
        "stage": "stage2_test500",
        "locked_manifest_sha256": manifest_sha,
        "source_mask_enabled": bool(enable_source_mask),
        "source_mask_status": "开启（Stage 1 Echo 过筛）" if enable_source_mask else SOURCE_MASK_DISABLED_NOTE,
        "primary_grid": grid,
        "phase2_five_rates": p2_by_arm,
    }
    if enable_source_mask and srcmask_by_arm.get("A7") and srcmask_by_arm.get("A1"):
        summary["test_masking_a7_vs_a1"] = {
            "tiered_hw": evaluate_test_masking_retention(
                a7_std=std_by_arm["A7"],
                a1_std=std_by_arm["A1"],
                a7_srcmask=srcmask_by_arm["A7"],
                a1_srcmask=srcmask_by_arm["A1"],
                metric_key="wnorm_g_over_w",
            ),
            "eduardo_hw": evaluate_test_masking_retention(
                a7_std=std_by_arm["A7"],
                a1_std=std_by_arm["A1"],
                a7_srcmask=srcmask_by_arm["A7"],
                a1_srcmask=srcmask_by_arm["A1"],
                metric_key="author_transfer_g",
            ),
        }
    (run_dir / "stage2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("status: T070_STAGE2_SUMMARY_DONE")
    print("rc: 0")
    print("calls: 0")
    print("failures: 0")
    print(f"locked_manifest_sha256: {manifest_sha}")
    print(f"source_mask_status: {summary['source_mask_status']}")
    print(f"contribution_framing: {grid['contribution_framing']}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T-070 Stage 2 runner (Test-500 or Dev smoke)")
    parser.add_argument("--base", default=PRO5000_BASE)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset", choices=("test500", "dev_smoke"), default="test500")
    parser.add_argument("--group", choices=("base_sft_group", "eduardo_group", "summarize"), default="base_sft_group")
    parser.add_argument("--arm-endpoints-json", default="")
    parser.add_argument("--student-api-bases", default="")
    parser.add_argument("--student-model-name", default="student-8b")
    parser.add_argument("--qwen4-api-base", default="")
    parser.add_argument("--qwen4-model-name", default="qwen4-35b-a3b")
    parser.add_argument("--t056-pretest-ckpt", default=f"{PRO5000_BASE}/runs/t056_test500_cs_bsp_27b_v1/pretest/pretest_ckpt.jsonl")
    parser.add_argument("--dev-pretest-path", default=f"{PRO5000_BASE}/runs/t051_cs_bsp_dev100_v1/pretest/pretest_ckpt.jsonl")
    parser.add_argument("--smoke-problems", type=int, default=3)
    parser.add_argument("--verified-weight-manifests", default="")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--dialogues-per-problem", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--enable-source-mask", action="store_true", default=False)
    parser.add_argument("--no-source-mask", dest="enable_source_mask", action="store_false")
    parser.add_argument(
        "--stage1-summary-json",
        default=f"{PRO5000_BASE}/runs/t070_csbsp_supplement_v1/stage1/full/stage1_full_summary.json",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate plan without GPU or test data")
    parser.add_argument(
        "--confirm-stage2-approved",
        action="store_true",
        help="Required safety flag confirming Stage 1 dual review & user release of Stage 2 Test-500",
    )
    args = parser.parse_args(argv)

    assert_source_mask_allowed(bool(args.enable_source_mask), args.stage1_summary_json)

    plan = build_stage2_plan(
        run_dir=args.run_dir,
        enable_source_mask=args.enable_source_mask,
    )

    if args.dry_run:
        out_dir = Path(args.run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "stage2_plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        manifest = export_locked_config_manifest()
        (out_dir / "locked_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print("status: T070_STAGE2_DRYRUN_OK")
        print("rc: 0")
        print("calls: 0")
        print("failures: 0")
        print(f"locked_manifest_sha256: {sha256_canonical_json(manifest)}")
        print(f"source_mask_status: {plan['source_mask_status']}")
        print(f"planned_standard_dialogues: {len(STAGE2_ARMS) * EXPECTED_SEGS_PER_ARM}")
        return 0

    if args.dataset == "test500" and not args.confirm_stage2_approved:
        raise PermissionError(
            "HARD STOP: Stage 2 touches the red-zone Test-500 set and requires "
            "--confirm-stage2-approved after Stage 1 dual review and explicit user release."
        )

    return asyncio.run(_run_stage2_group_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
