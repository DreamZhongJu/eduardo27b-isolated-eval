# T-047 CPU-Only Student Context Mining

Within-problem analysis of how student-only dialogue context features relate to post-test `G/W` across existing dev-set dialogue runs (`T-038`, `T-042`, `T-044`).

- Zero GPUs, zero model servers, zero Agnes calls, zero post-test re-runs.
- Student answer extraction & grading matches T-042 SW's online method (`boxed` -> `answer_is_line` -> `last_line` + `math-verify==0.8.0` / `latex2sympy2_extended==1.10.2` against `source_answer`).
- Token counts use `Meta-Llama-3.1-8B-Instruct` tokenizer on CPU (excluding the fixed opening prompt `user_msgs[0]` and all `assistant`/`system` messages).
- Problem-level cluster bootstrap: `10,000` draws, `seed=42`.
- Output directory on Pro 5000: `${BASE}/runs/t047_context_mining_v1` (zero problem/answer/dialogue text written or printed).
