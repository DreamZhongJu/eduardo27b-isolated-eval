# T-092 Homework Similarity Screening Package (Stage 0)

Standalone Qwen4-35B-A3B (`enable_thinking=False`, 3-vote majority, `max_tokens=4096`) screening package for T-092.

## Contents
- `t092_homework_screen/t092_core.py` — exact §3 English prompt, hard guards (test-set block, student-score ban, raw-text summary leak guard, resource caps `<= 8` GPUs / `<= 3h`), digit-placeholder `<NUM>` char 5-gram Jaccard `>= 0.8` exact integer check, strict JSON vote parser & C/D invalidation, safe `0600` atomic I/O, fixed machine summary formatter.
- `t092_homework_screen/t092_inventory.py` — read-only 0-GPU Pro 5000 asset inventory (distinguishes existence/readability, verified complete solutions, joinable counts, runnable interfaces; never hashes files, never reads test sets or student scores).
- `t092_homework_screen/t092_client.py` — local vLLM OpenAI-compatible HTTP client (`chat_template_kwargs.enable_thinking=False`), 3-vote runner with at-most-1 parse-failure retry per vote, supplement solver rejecting answer-only strings, and deterministic CPU mocks.
- `t092_homework_screen/t092_pipeline.py` — calibration (fixed denominator 94, `>= 85` A/B and `>= 85` E, derangement check, no prefilter bypass, max 1 prompt revision, descriptive-only old 22, server-local `0600` spotcheck <=5 per A–D), train/dev screening (resumable checkpoint, source isolation blocking `paper_transfer` and author overlap, Dev-500 exclusion, reconciliation assertion, T-093 allocation & GRPO tier counts, budget stop), and hard-gated `test-tag` stub.
- `t092_homework_screen/t092_cli.py` — formal CLI entrypoint (`inventory`, `calibrate`, `screen`, `test-tag`).
- `run_t092_stage1.sh` — Pro 5000 launcher (`inventory`, `calibrate`, `screen`; idle GPU check ignoring GPU 6 util, graceful trap cleanup of own PIDs only).
- `test_t092_homework_screen.py` — CPU synthetic positive, negative, boundary, and formal CLI subprocess tests.

## Quick Verification (cu04, 0 GPU)
```bash
CUDA_VISIBLE_DEVICES="" python3 -B -W error::SyntaxWarning -m unittest test_t092_homework_screen -v
```
