# T-046: Qwen4-35B-A3B 替换 Agnes 补齐训练集迁移题

- 代码基线：`feature/a100-bf16-agnes-migration@dc75cd6`
- 变更范围：仅修改 `stream_train/__main__.py`（本机地址白名单、API 并发 `32`、AIMD `0.2s..5s`、空等 `0.5s`）与 `stream_train/pipeline.py`（`chat_template_kwargs: {'enable_thinking': bool(thinking)}`）；不改 Skill、提示词、学生采样参数与请求超时。
- 工具脚本：`tools/qwen4_datagen/`（缺口统计与输入生成、标定、3 方向并发运行、27B 抽查、合并与 5-gram Jaccard ≥ 0.8 查重）。
- 隐私红线：题目、答案与作答仅保存在 Pro 5000 `${BASE}/runs/t046_qwen4_datagen/`（权限 `0600`），严禁出服务器或打印到日志。
