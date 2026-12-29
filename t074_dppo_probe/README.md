# T-074 full-parameter 27B DPPO probe (`t074_dppo_probe`)

A 1-2 step, zero-checkpoint engineering probe that starts from the read-only A7 `CS-BSP-27B-SFT` merged weights
(collector inbox item 34). It does not modify frozen T-017 (`526ee98`), EduardoRL (`e8c89b7`), `training/t074_grpo27b/`,
shared environments or the A7 weights. Package v4 supersedes v1-v3.

## How a run is wired

```
run_probe --launch-approval <phrase> --run-dir <empty dir>      blocked with rc=3 without the lead's phrase
  live preflight (8 GPUs empty, RAM, quota, EduardoRL version, assets)
  launch_orchestrator  (outside Ray)
    1 Hz watchdog + 120-minute timer
    services: 2x Llama-8B (GPU 6, 7), Qwen4 judge TP=2 (GPU 4, 5), balancer (serving_proxy, copied from T-017)
    trainer_launch     (Hydra -> veRL reward migration -> 150+512 budgets handed back -> main_ppo.run_ppo)
      T074TaskRunner   (Ray actor) -> T074FullParamDPPOTrainer.fit()
        worker_probes  (inside the 4 training ranks), T074vLLMColocateWorkerExtension (inside the 4 vLLM ranks)
    release: close trainer and Ray -> close services -> reap leftovers -> check 8 GPUs -> clean scratch
```

The trainer's `t074_release_hook` and `t074_verify_post_release_gpu_fn` only hand over to the orchestrator: the trainer
runs inside Ray while its own GPU workers are alive, so it cannot truthfully report empty GPUs.

| Module | Purpose |
| --- | --- |
| `config_builder.py` | Hydra overrides, resolved-config assertions, serving commands |
| `eduardo_hooks.py`, `sanitize_guard.py` | visible-text cleaning, unclosed student tag stop, 662-token cap check, inline grading time |
| `worker_probes.py`, `dist_utils.py`, `verification_probes.py` | clip norm, skipped updates, AdamW, advantages; verdicts agreed across ranks |
| `weight_probe.py` | HF/vLLM name mapping, sampled bf16 comparison of rollout and training weights (counts only) |
| `probe_trainer_entry.py`, `task_runner.py` | trainer subclass, step 1 -> 2 gate, failure classification |
| `launch_orchestrator.py`, `resource_watchdog.py` | processes, stop limits, release order |
| `no_write_guard.py`, `cpu_numa.py`, `dataset_pool.py` | no `/tmp`, no core dumps, no checkpoints; CPU threads; training pool only |

Stop limits: GPU >= 66,073 MiB, MemAvailable < 96 GiB, scratch >= 2 GiB, one step >= 45 min, quota over 300 GiB,
release at 105 min, hard limit 120 min.

## Tests (CPU only)

```bash
python -B -m pytest -p no:cacheprovider t074_dppo_probe/tests
python -B -m t074_dppo_probe.run_probe --check-only --mode cu04-dryrun --work-root ~/tmp/<own dir> \
    --eduardorl-dir <EduardoRL e8c89b7>
```

Tests marked `real_stack` need real `ray==2.55.1`, `verl==0.7.1`, `hydra-core==1.3.2` and the EduardoRL tree
(`T074_TEST_EDUARDORL_DIR`); without them they are skipped, which proves nothing about the integration.
`test_launch_e2e.py` runs the real launch command. Only the 27B network, the vLLM engine, the served models, the lesson
text, `nvidia-smi` and `quota` are stand-ins (list in `tests/stubs/toy_cluster.py`).

Not covered by any CPU test: CUDA memory peaks, CUDA IPC weight transfer, a real vLLM TP=4 engine and its parameter names,
real service start-up, and run time. These need the Pro 5000.
