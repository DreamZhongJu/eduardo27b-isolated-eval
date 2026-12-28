# T-088 阶段 1 发布包 v1

- `src/`：提交 `63599fe6bffd32477ce40dbf47e7043f5f6d3720` 的 `git archive` 原样内容，一字未改。`scripts` 和 `t088_error_reteach` 同级。
- `release/` 和本文件、`FILES.txt`：**不属于 63599fe**，是发布时另加的，只做检查、后台启动和看进度，不改 `src/` 里任何文件。
  - `common.sh`：写死的路径、读显存。
  - `check_ready.sh`：上卡前只读检查。不启服务、不占卡，日志只写本包 `check/`。
  - `start_stage1.sh`：再查一次卡，用 nohup 后台启动 `src/scripts/run_stage1_tag.sh`，参数原样传入；启动时间、结束时间、返回码、日志记在 `<out-dir>_launch/`。
  - `progress_stage1.sh`：只读进度，只打印数字和固定状态词。
- `FILES.txt`：每个文件的字节数和路径。
- 包里没有数据、日志、对话和密钥。阶段 2 未放行，`src/scripts/run_stage2_reteach.sh` 不要运行。
