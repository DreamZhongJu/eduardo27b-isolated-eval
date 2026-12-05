# T-048: Qwen4 Gate Judge Calibration (Gold 100 + Dev C3 400)

- Branch: `feature/t048-qwen4-gate-20261205` (branched from `0c3041ff`)
- Scope:
  - Byte-identical author gate prompts (`judge_leakage.txt`, `judge_quality.txt`) and sampling params (`num_votes=3`, `temperature=0.6`, `max_tokens=4096`, `enable_thinking=False` for `G27`/`Q4`, `True` for `Q4T`).
  - Parse-failed votes excluded from majority vote and counted separately.
  - Stage 1 (`run_stage1.sh`): checks 4 idle GPUs + >=55 GiB RAM -> 2x Qwen4 TP=2 + 2x 27B TP=2 -> 5-item smoke -> 100-item T-032 gold (`G27`, `Q4`, `Q4T`) -> 400-item T-038 C3 (`Q4` vs stored 27B) -> release GPUs & print summary.
