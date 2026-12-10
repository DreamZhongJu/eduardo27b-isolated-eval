# T-055 Stage 1 Kit: Copy and SHA-256 Verify `/dev/shm` Data Back to `/data`

按 T-055 卡第 1 版、收件箱读到第 2 条实现，仅包含阶段 1（`shm_migrate.py copy`），**不包含 `switch` 或 `cleanup`**。

## 硬编码迁移顺序（9 项，`Qwen3.6-27B` 置顶）

1. `/dev/shm/zhujie_a_group/Qwen3.6-27B` → `$BASE/weights/Qwen3.6-27B`（比对 `$BASE/models/sha256_27B.txt`）
2. `/dev/shm/zhujie_a_group/t026_archive` → `$BASE/shm_archive/t026_archive`
3. `/dev/shm/zhujie_a_group/t035_ckpt` → `$BASE/shm_archive/t035_ckpt`
4. `/dev/shm/zhujie_a_group/t036_a2_lora` → `$BASE/shm_archive/t036_a2_lora`
5. `/dev/shm/zhujie_a_group/t036_ra_lora` → `$BASE/shm_archive/t036_ra_lora`
6. `/dev/shm/zhujie_a_group/t052_work` → `$BASE/shm_archive/t052_work`
7. `/dev/shm/zhujie_a_group/Qwen4-35B-A3B` → `$BASE/weights/Qwen4-35B-A3B`（比对 T-046 55 文件清单，含 35 个 LFS）
8. `/dev/shm/zhujie_a_group/Eduardo-27b-3bbf17e` → `$BASE/weights/Eduardo-27b-3bbf17e`（比对 T-022 9 文件清单）
9. `/dev/shm/zhujie_a_group/Meta-Llama-3.1-8B-Instruct` → `$BASE/weights/Meta-Llama-3.1-8B-Instruct`（比对 `$BASE/models/sha256_8B.txt`）

不在名单内的目录（`data_offload`、`t053_work`、`t036_a2_merged` 等）不触碰。

## 安全与核对规则

- 纯 Python 标准库，0 GPU，`CUDA_VISIBLE_DEVICES=""`，`nice -n 19`，`ionice -c3`，哈希最多 4 进程。
- 每项先查 `.partial`（存在即停，不自动删）、目标存在性（仅在运行目录已有对应 `VERIFIED` 清单时跳过，否则停）、源路径前缀/属主/非软链、`/data` 120 GiB 底线。
- 边读源边算 SHA-256 写入 `<目标>.partial` → `fsync` → `posix_fadvise(DONTNEED)` → 重读目标算 SHA-256；校验文件数、字节数、目录数、软链数与目标、以及原始哈希清单后，才将 `<目标>.partial` 原子改名为 `<目标>`。
- 运行目录 `$BASE/runs/t055_shm_return_v1`（`0700`），清单与日志 `0600`；不打印任何文件内容。
