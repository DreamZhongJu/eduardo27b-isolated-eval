# T-052: CS-BSP-4B Release Kit

Code-only release kit for Pro 5000 execution of T-052:
- `run_stage1.sh`: Stage 1 gate (preflight + 3x 4B weight verification + 20-dialogue `dev_hard46` in-machine audit + 50-problem stratified synthesis with T-039 `n`-batching & local `Qwen4` + `<think>` causal normalization + 2-step 8-GPU FSDP SFT smoke + vLLM smoke check -> clean & release all 8 GPUs -> STOP for review).
- `run_stage2_3.sh`: Stage 2 (900-problem synthesis) + Stage 3A (8-GPU full-param FSDP SFT) + Stage 3B (Dev-100 3-arm fair head-to-head: `CS-BSP-4B` vs `Repro-A` vs `Route A-2`, verbatim 21-line `teacher_prompt.txt`, `max_tokens=2048`). Do NOT run until Stage 1 passes dual review.
- `test_cs_bsp_t052.py`: All 5 synthetic-data unit test suites.
