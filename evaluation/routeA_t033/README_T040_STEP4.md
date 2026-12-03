# T-040 Step 4 Summary Kit (A-2 Step-100 vs Route A / Repro-A / Base)

CPU only, no GPU, no Agnes, read-only over existing Pro 5000 outputs.

- `analyze_t040_step4.py`:
  - Uses the frozen `paired_gain.py`, `summarize_base4b.py`, `import_bundle.py`, and `make_selfbuilt_paired_csv.py` from `--v3-dir` (`routeA_eval_t033_stage1_v4` or `v3`), plus `analyze_t033_stage3.py` and `analyze_author494_split_t033.py`.
  - Self-built 3-tier (1,489 entries, 499 sources): 4-arm comparison (`a2`, `route_a`, `a_group`, `base`) for main raw transfer 3-tier average, per-tier, orig merged, frozen `paired_gain` R1 (Formula 4), per-arm R0-R4 (`raw`, `R1`, `R2 Hake g`, `R3 Cohen d`, no-tutor `R4` noise floor), dialogue diagnostics, and optional `AUTHOR_RULE` summary. Self-checks: `T-021` R1 & `T-033` raw 3-tier.
  - Author 494 (494 problems): 4-arm comparison (`a2`, `route_a`, `a_group`, `base`) for `Δ_transfer`, `Δ_same`, raw `post - pre`, gated Δ, `R2 Hake g`, `R3 Cohen d`, `R1(ctl1->ctl2)` vs `R1(ctl1->post)` asymmetry, leak rate, teaching rejection, Ped./Fact. 1-5, dialogue diagnostics, paired diffs (`a2 - route_a`, `a2 - a_group`, `a2 - base`, plus references), and pre-transfer tercile / end-reason / blank / leak splits. Self-checks: `T-020` R1 + R2/R3 & `T-033` R1.
- `test_t040_step4.py`: synthetic-data unit tests.
- `run_t040_step4.sh [OUT_DIR]`: verifies `SHA256SUMS` of `--v3-dir`, runs unit tests, runs `analyze_t040_step4.py`, and emits machine summary (`status`, `rc`, `calls`, `failures`, ...).
