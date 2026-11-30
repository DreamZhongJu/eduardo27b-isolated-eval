# T-033 split kit (inbox #6 / #7)

CPU only, no GPU, no Agnes. Reads the finished Author 494 outputs on Pro 5000 and prints aggregate numbers only.

- `analyze_author494_split_t033.py`: Route A − A-group (T-020) paired Δ_transfer / Δ_same with the frozen `paired_gain.py` (10,000 draws, seed 42, same seed derivation as T-020 verdict B); self-check that A-group − base reproduces T-020; splits by Route A end reason and blanked-turn count (0 / 1 / ≥2) with each group's contribution to the overall diff; token-budget truncation rate for Route A / A-group / base.
- `run_t033_split.sh [OUT_DIR]`: runs the unit tests, then the analysis; machine summary at the end (`status`, `rc`, `calls`, `failures`, ...).
- `test_split_t033.py`: synthetic-data unit tests.
