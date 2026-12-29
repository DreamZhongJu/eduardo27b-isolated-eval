# T-074 Full-Parameter 27B DPPO Verification Probe (`t074_dppo_probe`)

Independent thin adapter package for T-074 Inbox #34 (0-checkpoint, 1–2 step engineering probe starting from read-only A7 `CS-BSP-27B-SFT` merged weights).

## Frozen Boundaries
- **Does NOT modify** frozen T-017 (`526ee983679e9406f3eb517eefb972f4ed214f82`), EduardoRL (`e8c89b7293e65e632149571b16a1c2d4e33c77fe`), legacy T-074 files (`training/t074_grpo27b/`), shared environments, or original A7 weights.
- Reuses Repro-A author DPPO-TV (`loss_mode=dppo_tv`, GRPO without std normalization, KL off, token-mean), teacher-student loop, masked post-test (`omit_teacher_turns=true`), math grading, double hard gate (`-0.2`), and learning-gain reward.
- Full-parameter training (`lora_rank=0`, `freeze_vision_tower=false`); separately reports trainable vs grad-bearing parameter counts with vision tower (`460,730,096`) isolated.

## Implementation of All 7 Audit Items
1. **FSDP2 + CPU AdamW (`config_builder.py`, `verification_probes.py`, `probe_trainer_entry.py`)**: Locks `strategy=fsdp2`, `offload_policy=true`, `param_offload=false`, `optimizer_offload=false`, asserts resolved values at startup, hooks `DataParallelPPOActor` (`update_policy` & `_optimizer_step`) to intercept `dp_actor.py:410-412` silent skipped updates on non-finite grad norms, and verifies `exp_avg` & `exp_avg_sq` reside on CPU.
2. **TP=4 & 2-Minibatch Assertions (`config_builder.py`, `probe_trainer_entry.py`)**: Asserts `tutor_replicas * tutor_tp == 4` (`1 * 4 == 4`), `actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=6144`, `train_batch_size=4`, `rollout.n=16`, `ppo_mini_batch_size=2` (two 2-problem minibatches exercising `old_log_prob`), replacing 4B geometry and step-time assertions.
3. **Zero Implicit Writes & `/tmp` Ban (`no_write_guard.py`, `config_builder.py`)**: Patches sender (`vllm_rollout.py:98`) and replaces vLLM `"mp"` subprocess extension via `++actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=t074_dppo_probe.no_write_guard.T074vLLMColocateWorkerExtension` (enforces `RLIMIT_CORE=(0,0)`, reads `T074_ZMQ_DIR` within 107-byte `AF_UNIX` limit, exposes sampled-only readback RPC); bans `/tmp` fallback in Ray temp dir; configures `_system_config` as per-subkey Mapping (`automatic_object_spilling_enabled=false`); propagates `PYTHONPATH` and all required EduardoRL env vars into `ray_init.runtime_env.env_vars`; sets `save_freq=-1`, `test_freq=-1`, traps checkpoint saves; removes T-017 `stage3_formal.py:534-538` post-run export hooks.
4. **CPU Threads & NUMA (`cpu_numa.py`, `no_write_guard.py`)**: Overrides Ray's default `OMP_NUM_THREADS=1` via `install_worker_guards` with strict floor check (`MIN_EFFECTIVE_CPU_THREADS`) and appends per-worker `pid / effective_torch_num_threads / prior_omp / numa` records to `logs/worker_cpu_numa.jsonl`.
5. **True Update, True Weight Sync, Watchdog & 7-Phase Timing (`verification_probes.py`, `resource_watchdog.py`, `probe_trainer_entry.py`)**:
   - First-clip independent FP64 L2 norm with distributed `torch.distributed.all_reduce(..., SUM)` and locked tolerance `rtol=1e-4, atol=1e-6`.
   - Zero-advantage minibatch halts cleanly as `"没验到"` (`framework_failed=False`).
   - Post-sync rollout-side loaded weights verified elementwise via O(1)-memory sampled `collective_rpc` readback (`<=64` indices/layer, `<=8` layers, ZERO full-model `.clone()`, counts only).
   - 1 Hz watchdog enforcing locked stop thresholds (`GPU >= 66,073 MiB`, `MemAvailable < 96 GiB`, temp writes `>= 2 GiB`, single step `>= 45 min`, personal quota over `300 GiB` soft limit, release deadline `105 min`, hard limit `120 min`, default serving `gpu_util=0.72` for headroom below `66,073 MiB`) + `ProbeProcessOrchestrator` guaranteed 8-GPU release.
   - Step 1 -> Step 2 gate: enters Step 2 only when all Step 1 evidence passes AND projected finish fits before minute 105; when stopping after Step 1, separates `step1_new_weights_loaded_on_rollout` vs `step1_new_weights_used_in_next_step`.
6. **Approved Training Pool Only & Visible-Text Guard (`dataset_pool.py`, `sanitize_guard.py`, `probe_trainer_entry.py`)**: Deterministic single-transfer selection compatible with real T-023 fields (`n_scored==16`, `n_correct_hybrid`, `transfer_problem`/`problem`, `transfer_answer`/`answer`); author-aligned `build_eduardo_row` (`agent_name="eduardo_agent"`, `interaction_kwargs["answer"]`, frozen `teacher_prompt.txt` fail-closed); visible-text sanitization (`assume_thinking=True` clears 662-truncated no-tag thinking to `""`) hooked in Ray workers on `EduardoInteraction._flip_perspective`, `eduardo_reward_func`, `judge_quality.majority_vote`, and `correctness._build_final_attempt_messages` while preserving raw `msgs` for `_analyze_teacher_turn`; `StudentUnclosedTagStopError` immediately stops without scoring.
7. **Read-Only EduardoRL Version Check & Recomputed Resource Budgets (`resource_watchdog.py`, `verification_probes.py`)**: Read-only version check never auto-switches git state; exact `CachingHostAllocator` pow2 rounding yields `495.24 GiB` (all-grad) / `489.21 GiB` (text-only) vs raw `407.65 GiB`, and receiver-side clone revises sync peak to `32.2–38.5 GiB/GPU`.

## Zero-GPU Preflight & Tests (cu04)
```bash
PYTHONPATH=. /home/m20265227048/.local/envs/mhpo/bin/python -m pytest t074_dppo_probe/tests -v
PYTHONPATH=. /home/m20265227048/.local/envs/mhpo/bin/python -m t074_dppo_probe.run_probe --check-only --mode cu04-dryrun --work-root /home/m20265227048/tmp
```
