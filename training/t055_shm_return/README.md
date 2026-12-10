# T-055 Stages 1 & 2 Kit: `/dev/shm` → `/data` Copy, Verify, Atomic Switch & CPU Smoke

按 T-055 卡第 1 版、收件箱第 1–3 条实现，包含 `copy`（阶段 1）与 `switch`（阶段 2），**不包含 `cleanup`，严禁删除任何 `.old_*` 目录**。

## 阶段 1（`shm_migrate.py copy`，已完成）

硬编码 9 项（`Qwen3.6-27B` 置顶）：`Qwen3.6-27B`、`t026_archive`、`t035_ckpt`、`t036_a2_lora`、`t036_ra_lora`、`t052_work`、`Qwen4-35B-A3B`、`Eduardo-27b-3bbf17e`、`Meta-Llama-3.1-8B-Instruct`。

## 阶段 2（`shm_migrate.py switch` + `run_stage2_switch.sh`）

- **硬前置检查（任一项不满足直接停机，零改动）**：
  1. 8 卡全空（显存 `< 500 MiB` 且 0 计算进程；忽略 GPU 6 利用率传感器）；
  2. 读取 `$BASE/runs/t055_shm_return_v1/stage1_summary.json` 及 9 份 `manifests/*.json` 确认阶段 1 全部 `VERIFIED`；
  3. 扫描当前用户 `/proc/*/maps` 与 `/proc/*/fd`，确认 0 进程打开名单 9 项、`data_offload` 或 6 个缓存路径；
  4. 全部源目录、`$BASE/models/` 软链、6 个缓存软链及 `data_offload` 状态预校验通过。
- **原子切换（不删目录、不碰 `t053_work` 与 `t036_a2_merged`）**：
  - 名单 9 项：同盘 `mv /dev/shm/zhujie_a_group/<X> .old_<X>` → 建软链 `<X> -> /data/...`（幂等）；
  - `$BASE/models/Qwen3.6-27B`、`Meta-Llama-3.1-8B-Instruct` 软链原子改指 `$BASE/weights/...`；
  - T-043 6 个缓存软链换回 `/data` 原路径空目录（`0700`），`data_offload` 改名为 `.old_data_offload`。
- **纯 CPU 冒烟（0 GPU、不起 vLLM）**：经切换后的 `/dev/shm/...` 软链读 4 套权重 `config.json`、`tokenizer_config.json`、分词器文件及全部 `.safetensors` 文件头；5 项检查点/产物验文件数/字节数及索引与元数据可读。
- **重启恢复脚本**：自动安装 `restore_shm_links.sh`（`0700`）至 `$BASE/runs/t055_shm_return_v1/restore_shm_links.sh`（幂等重建 9 条软链，不删文件）。
