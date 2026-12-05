# T-041 Overlap Check & Conditional T-040 Split Recompute Kit

CPU-only (`nice -n 19`, max 4 threads, `CUDA_VISIBLE_DEVICES=""`), read-only over Pro 5000 local data, zero Agnes / 27B / network calls.

- `overlap_check.py`:
  - Checks Left ① Self-built 3-tier (`$BASE/t021_bundle`: 499 orig, 1,489 variants by tier) and Left ② Author 494 (`$BASE/data/author494_eval/test.parquet`) against Right A (`author_prepared/train.parquet`), B (`author_prepared/val.parquet`), C (`official_5d7529f0/data/train-00000-of-00001.parquet`), and D (`routeA2_t035/train.parquet` & `val.parquet`), extracting both original problems and all variants on both sides.
  - Reports both exact (T-023 / T-038 `author_overlap.py` NFKC + LaTeX spacing + whitespace strip SHA-256) and approximate (character 5-gram Jaccard >= 0.8 via exact symmetric prefix filtering) overlap counts, broken down by right-side orig vs variant.
  - Stops immediately without recomputing if Author 494 matches A/B/C/D or either left set matches D.
  - Otherwise verifies unfiltered T-040 reproduction (`A-2 - Route A = +0.0015`, `A-2 - Repro-A = -0.0151`) and, if any self-built original problem matches A or B, recomputes T-040 Step 4 self-built paired metrics (`A-2 - Repro-A`, `Route A - Repro-A`, `A-2 - Route A`, `Repro-A - base`) separately on `seen_by_reproA` and `unseen_by_reproA` (10,000 paired bootstrap draws, seed 42).
  - Privacy: never prints or writes any problem text; individual matched IDs are saved only inside `out_dir` with `0600` permissions.
- `analyze_t040_step4.py`: adds `--source-ids-file` / `include_source_ids` filter parameter (bit-identical output to `6145150c` when omitted).
- `test_t041_overlap.py`: synthetic-data unit tests covering normalization equivalence with T-038, exact Jaccard 0.8 boundary, prefix-index vs brute-force exact equivalence, bit-identical unfiltered `analyze_t040_step4.py`, conditional recompute & unexpected-overlap stop, and zero text leakage across all outputs.
- `run_t041_overlap.sh [OUT_DIR]`: verifies `SHA256SUMS`, runs unit tests, executes `overlap_check.py` under `nice -n 19`, and prints machine summary.
