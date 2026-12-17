# T-073 Stage 0: GraphGPO Stratified Blind Source Audit Preparation

- Scope: Stage 0 only (CPU-only, GPU 0, Agnes 0, model calls 0).
- Read-only input: `/data/users/zhujie/bzhang/a_group_pro5000/runs/t061_graph_rl_v1/stage3_dev500_k4/conversations_stage3.jsonl` (pinned SHA-256 `d780472bb60f792eed038012f87c47dd855fe6500beb4e2d2ac7945cf3a24d05`).
- Output directory: `/data/users/zhujie/bzhang/a_group_pro5000/runs/t073_source_audit_v1` (owner-only `0700` dir, `0600` files).
- Re-running on a locked output directory performs verify-only integrity checks without re-sampling or re-shuffling.
- Data isolation: Blind items, mapping table, and per-segment artifacts remain on Pro 5000. Only aggregate receipt numbers are printed.
