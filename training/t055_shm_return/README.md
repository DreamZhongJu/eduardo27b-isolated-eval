# T-055 Stages 1–3 Kit: `/dev/shm` → `/data` Copy, Switch & Whitelist Cleanup

按 T-055 卡第 1 版、收件箱第 1–4 条实现，包含 `copy`（阶段 1）、`switch`（阶段 2）与 `cleanup`（阶段 3）。

## 阶段 1（`copy`，已完成）

硬编码 9 项（`Qwen3.6-27B` 置顶），边复制边双端 SHA-256 + `fsync` + `posix_fadvise(DONTNEED)` 核对。

## 阶段 2（`switch`，已完成）

8 卡全空、阶段 1 清单、`/proc` 零占用硬检 → 9 项原子切 `.old_*` + 软链、`$BASE/models/` 软链改指 `/data`、6 缓存换 `/data` 空目录、`data_offload` 改名 `.old_data_offload` → 纯 CPU 冒烟 + 安装 `restore_shm_links.sh`。

## 阶段 3（`cleanup` + `run_stage3_cleanup.sh`）

- **硬编码 10 个 `.old_*` 白名单**（9 项迁回旧份 + `.old_data_offload`），拒绝任何白名单外路径与通配符，绝不碰 `t053_work` 与 `t036_a2_merged`。
- **删前全项硬核对（任一项不对立即 `rc=2` 停机、零删除）**：
  - 9 项：`.old_<X>` 为属主真目录、阶段 1 清单 `VERIFIED` 且 `/data` 目标存在、`/dev/shm/zhujie_a_group/<X>` 为指向对应 `/data` 目标的软链、`/proc/*/maps` 与 `/proc/*/fd` 零占用；
  - `.old_data_offload`：为属主真目录、6 个 T-043 原缓存路径均为 `/data` 真目录、零占用。
- **安全删除**：自底向上 `scandir` + `lstat` 逐项清理，**绝不使用 `shutil.rmtree`、绝不跟随软链**；支持幂等重跑；删前删后打印 `df -h /dev/shm /data` 与 `free -g`。
