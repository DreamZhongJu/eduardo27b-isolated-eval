# T-088 Stage 1 Expand-40 Scripts (v2)

Standalone launcher and progress scripts for stage1_run2 (40 candidates/layer, reusing stage1_run1/stage1_tagged.jsonl).
Fixes v1 trailing-'r' corruption, moves second gpu_report before mv -nT, adds retries_succeeded summary check, and adds per-layer total counts for all 4 statuses.
NOT part of commit 63599fe. Reuses kits/t088-error-reteach-63599fe-v1.
