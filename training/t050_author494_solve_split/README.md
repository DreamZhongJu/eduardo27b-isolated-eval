# T-050 CPU-Only Author-494 Solve-Status Split

Read-only CPU-only diagnostic on existing Author-494 evaluation artifacts (`T-020` Repro-A, `T-022` Eduardo-27B, `T-033` Route A, `T-040` Route A-2, plus optional `T-018` CSV check):

- Zero GPUs (`CUDA_VISIBLE_DEVICES=""`), `nice -n 19`, max 4 threads, zero model servers, zero Agnes calls, zero post-test re-runs.
- Reuses `training/context_mining/features.py` student-side answer extraction and `math-verify==0.8.0` / `latex2sympy2_extended==1.10.2` grading against each problem's `answer` (skipping the pre-seeded opening turn; tutor turns excluded from features).
- Token counts use `Meta-Llama-3.1-8B-Instruct` tokenizer on CPU.
- Problem-level bootstrap (`10,000` draws, `seed=42`) across Tables 1–4 plus 492-problem deduplication sensitivity appendix.
- Output directory on Pro 5000: `${BASE}/runs/t050_author494_solve_split_v1` (permissions `0600`/`0700`, zero raw text written or printed).
