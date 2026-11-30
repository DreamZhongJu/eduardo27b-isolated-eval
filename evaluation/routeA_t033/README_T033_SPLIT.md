# T-033 split kit (inbox #6 / #7)

CPU only, no GPU, no Agnes. Reads the finished Author 494 outputs on Pro 5000 and prints aggregate numbers only.

- `analyze_author494_split_t033.py`: Route A − A-group (T-020) paired Δ_transfer / Δ_same with the frozen `paired_gain.py` (10,000 draws, seed 42, same seed derivation as T-020 verdict B); self-check that A-group − base reproduces T-020; splits by Route A end reason and blanked-turn count (0 / 1 / ≥2) with each group's contribution to the overall diff; token-budget truncation rate for Route A / A-group / base.
- `run_t033_split.sh [OUT_DIR]`: runs the unit tests, then the analysis; machine summary at the end (`status`, `rc`, `calls`, `failures`, ...).
- `test_split_t033.py`: synthetic-data unit tests.

## Stage 3 (inbox #8)

- `analyze_t033_stage3.py`: read-only CPU summary. Needs `--v3-dir` (kit-v3 code dir; frozen `paired_gain`, `summarize_base4b`, `import_bundle`, `make_selfbuilt_paired_csv`, `training.routeA_reward.stage2_analysis`) and EduardoRL on `PYTHONPATH`.
  - Self-built 3-tier: main metric = transfer post − pre, by source inside each tier, then the mean of the three tiers; route A − A-group / route A − base / A-group − base, source bootstrap 10,000; R1 (formula 4, `paired_gain`), per-arm R0–R4 and the no-tutor noise floor. Self-check: A-group − base R1 reproduces T-021.
  - Author 494 extras: pre-transfer terciles (pre-treatment split), R1(ctl1→ctl2) noise vs R1(ctl1→post), leak / teaching / Ped. / Fact. / gated Δ, unterminated turns.
  - Dev θ̂: ③a paired with T-024 base / A-group (T-024's own `paired_bootstrap`, self-check reproduces T-024), conditional unterminated-thinking counts, overlap with T-035 stage 2 by source id / sha256.
- `run_t033_stage3.sh [OUT_DIR]`: checks kit-v3 `SHA256SUMS`, runs unit tests, then the analysis; machine summary at the end.
