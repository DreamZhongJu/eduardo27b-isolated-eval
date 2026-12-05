# T-049 Test-Set Evaluation Kit (C3 vs SW vs C7 Eduardo-27B)

Code-only release bundle for T-049 on Pro 5000 (`bf16`, `math-verify==0.8.0`,
`latex2sympy2_extended==1.10.2`, Qwen3.6-27B judge/grader, zero Qwen4).

## Modules
- `dataset.py`: Verifies `$BASE/t021_bundle`, loads `$BASE/data/author494_eval/test.parquet`,
  matches original problems by normalized text hash, and attaches bf16 pretest weights.
- `prompts_t049.py`: C3 / SW / C7 `ConditionSpec`s, verbatim prompt builders, and byte-level
  assertion that `SW(sw_wrapup_enabled=False) == C3`.
- `pretest.py`: Resumable 16-sample bf16 pretest (`_SOLVE_PROMPT`, `temperature=0.6`,
  `max_tokens=1024`, `HybridGrader`) + old-vs-new correlation/diff comparison.
- `analysis_t049.py`: Paired cluster bootstrap (`seed=42`, `draws=10000`) over all dialogues
  and teaching-ok dialogues, per-tier `SW - C3`, and primary verdicts (`SW - C3`, `SW - C7`).
- `runner.py`: `check-gpus-only`, `stage1`, and `stage2` (interleaved on shared 8-GPU vLLM pool).
- `run_stage1.sh` / `run_stage2.sh`: Hardcoded Pro 5000 entrypoints (`t049_stage1_v1`, `t049_test_sw_v1`).
- `test_t049_test_sw.py`: Synthetic unit tests (zero real test data).
