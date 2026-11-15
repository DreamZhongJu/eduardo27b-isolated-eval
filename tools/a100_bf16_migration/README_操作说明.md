# V100 到 A100 BF16：停止、导出和续跑

这套工具准备在 cu04 停止当前接续任务、保留结果并导出一致性快照，再在已有 `edu-contain` 容器里用一张 A100 80GB 的 BF16 学生模型接续。**不要现在执行停止命令**；等你决定迁移时执行。

## 1. 在 cu04 安全停止并导出

在 cu04 终端执行：

```bash
python3 '/home/m20265227048/项目/数学迁移/工具/bf16-migration-prep/export_snapshot.py' \
  --stop-and-export \
  --output "$HOME/数学迁移_V100续跑快照.zip"
```

脚本只停止该队列的控制器，等待 API 和学生作答落盘，备份 SQLite 和 WAL，再生成压缩包；不会删除旧数据。API 或学生请求可能运行较久，等待超时会安全失败，不会强杀。若输出提示仍有 `started`，数据会保留但导入会拒绝自动续跑，需先核查。

命令成功后，在 cu04 获取两个文件的 SHA-256，记录下来：

```bash
sha256sum "$HOME/数学迁移_V100续跑快照.zip" "$HOME/bf16-migration-tools.zip"
```

从 cu04 下载这两个 ZIP，上传到 A100 服务器宿主机的 `/data/bzhang/`。数据压缩包包括题目和学生作答，只能按服务器的数据规定传输；其中没有模型权重或 API 密钥。

## 2. 从宿主机放入容器

在 **A100 服务器宿主机**上执行：

```bash
docker exec edu-contain mkdir -m 700 /workspace/bf16-inbox-v1 && \
  docker cp /data/bzhang/bf16-migration-tools.zip edu-contain:/workspace/bf16-inbox-v1/bf16-migration-tools.zip && \
  docker cp '/data/bzhang/数学迁移_V100续跑快照.zip' edu-contain:/workspace/bf16-inbox-v1/v100-snapshot.zip && \
  docker exec -it edu-contain /bin/bash
```

进入容器后，先按提示分别粘贴 cu04 显示的两个 SHA-256；校验失败不要解压：

```bash
read -r -p '粘贴工具包 SHA-256: ' TOOL_SHA
printf '%s  %s\n' "$TOOL_SHA" /workspace/bf16-inbox-v1/bf16-migration-tools.zip | sha256sum -c
read -r -p '粘贴数据包 SHA-256: ' SNAP_SHA
printf '%s  %s\n' "$SNAP_SHA" /workspace/bf16-inbox-v1/v100-snapshot.zip | sha256sum -c
```

两项均显示 `OK` 后，解压到**全新目录**（如果目录已存在，`mkdir` 会失败，不能继续覆盖）：

```bash
mkdir /workspace/bf16-migration-prep && \
  unzip /workspace/bf16-inbox-v1/bf16-migration-tools.zip -d /workspace/bf16-migration-prep
ls /workspace/bf16-migration-prep/a100_migration.py
```

如果容器内 `/workspace/bf16-inbox-v1` 已存在，`mkdir` 会拒绝覆盖；请核对现有目录，或在上述两条 `docker cp` 和后续指令里使用一个新目录名。如果上传的实际文件名不同，先调整上述宿主机路径。工具包应把 `a100_migration.py`、`a100_run.py`、`a100_service_child.py`、`a100_status.py` 和 `runtime/` 放在 ZIP 顶层。

## 3. 在容器内准备学生模型与密钥

以下命令仅列出带权重索引的目录，帮助找到已有的 Llama 3.1 8B 学生模型；不读取题目或密钥：

```bash
find /workspace/models -maxdepth 5 -type f -name model.safetensors.index.json -printf '%h\n'
```

把下一行改为实际目录（这里的路径仅为示例），并确认存在配置和四片权重：

```bash
MODEL=/workspace/models/Meta-Llama-3.1-8B-Instruct
test -f "$MODEL/config.json" && ls "$MODEL"/model-0000*-of-00004.safetensors
```

可执行 Python 以原容器虚拟环境为例；如果路径不同，请修改：

```bash
PY=/workspace/eduardo-vllm018/bin/python
"$PY" -c 'import torch,vllm; print("torch",torch.__version__,"vllm",vllm.__version__)'
```

Agnes 密钥默认从 `/workspace/.secrets/agnes_api_key` 读取。若已存在，执行：

```bash
test -s /workspace/.secrets/agnes_api_key && chmod 600 /workspace/.secrets/agnes_api_key && echo '密钥文件已就绪'
```

若没有此文件，在容器内运行下面命令并按提示输入；输入不回显，也不会写入命令历史：

```bash
umask 077
mkdir -p /workspace/.secrets
python3 - <<'PY'
from getpass import getpass
from pathlib import Path
import os
p=Path('/workspace/.secrets/agnes_api_key')
if p.exists():
    raise SystemExit('文件已存在，未覆盖。')
key=getpass('Agnes API Key: ').strip()
if not key: raise SystemExit('密钥为空，未写入。')
fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,'w') as f: f.write(key+'\n')
print('密钥已写入。')
PY
```

本版本只允许向 `https://api.agnes-ai.cn/v1` 发送出题、审核及判分所需内容，学生模型只使用容器内回环地址。Agnes 额度或网络不可用时，程序会先用虚构题探测并在**不占 GPU**的情况下退避重试，最长每小时一次；持续响应格式异常会停止并保留记录。

## 4. 校验并导入独立续跑库

在 **容器内**执行，目标目录必须不存在：

```bash
mkdir -p /workspace/results
"$PY" /workspace/bf16-migration-prep/a100_migration.py \
  --bundle /workspace/bf16-inbox-v1/v100-snapshot.zip \
  --output /workspace/results/train-bf16-agnes-v1
```

导入工具核对 ZIP 摘要、数据库完整性、旧绑定和模型清单，保留旧结果及来源记录；未决任务建立独立尝试，已完成或已有判分的学生样本不会重做。迁移遇 `started` 将停止并要求核查，不会把它们强行设回 pending。成功后会创建 `IMPORT_READY`。

## 5. 后台启动并查看

选用一张当前没有其他人占用的 A100 80GB；下例 `--gpu 0` 是容器内 `nvidia-smi` 的编号。先查看：

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
```

确认 `MODEL`、`PY` 和 GPU 编号无误后，在容器内执行：

```bash
WORK=/workspace/results/train-bf16-agnes-v1
nohup "$PY" /workspace/bf16-migration-prep/a100_run.py --run \
  --work "$WORK" --model-dir "$MODEL" \
  --key-file /workspace/.secrets/agnes_api_key \
  --gpu 0 --workers 32 --max-num-seqs 32 \
  >> "$WORK/bf16-launch.log" 2>&1 < /dev/null &
echo '后台启动命令已提交；请用下面状态命令确认。'
```

启动器核对 9 个学生模型文件 SHA-256、GPU BF16 能力和端口，再用 BF16、TP=1、8192 上下文启动学生 vLLM。先做虚构题，优先做完整来源试点；如果已经没有可用的新审核题，就测试一个现有待处理学生样本或 API 任务；只剩退避任务时会如实标为“仅虚构题”。旧结果不覆盖。正式学生请求默认 32 并发，Agnes 最多 5 个并发；这是起点而不是速度保证。

随时在容器内查看中文表格：

```bash
/workspace/eduardo-vllm018/bin/python /workspace/bf16-migration-prep/a100_status.py \
  --work /workspace/results/train-bf16-agnes-v1
```

查看启动和额度等待信息：

```bash
tail -n 30 /workspace/results/train-bf16-agnes-v1/bf16-launch.log
```

`nohup` 能防止**终端断开**直接结束后台进程，但如果 **Docker 容器本身退出、宿主机重启或资源中断**，进程仍会停止；需要重新进入容器查看并按实际状态续跑。所有任务排空并稳定后启动器会结束本任务的学生服务并检查显存；未决保持未决。当前未实现容器重启后自动拉起。

## 数据口径

A100 新学生作答逐条记录 BF16、模型摘要及运行环境；旧 FP16/V100、旧 GPT 和原有 A100 记录保留其原有来源，不重写成 BF16。同一道候选的 16 份作答可能跨精度混合，不能直接标成“纯 BF16 通过率”。因模型后端和精度改变，应在分析时按来源识别或做敏感性分析。

这套程序已做 CPU 合成验证，**尚未在目标 A100 容器上完成真实 BF16/GPU/Agnes 端到端验证**。如校验或试点失败，先查看日志并保留队列；不要删除结果或反复重建目录。

## 6. 在容器内检查精度构成与导出结果

只读统计已有学生作答的精度来源与候选是否混合：

```bash
"$PY" /workspace/bf16-migration-prep/precision_report.py \
  --db /workspace/results/train-bf16-agnes-v1/working.sqlite
```

在容器内生成结构化结果（目标文件必须不存在）：

```bash
PYTHONPATH=/workspace/bf16-migration-prep/runtime "$PY" -m stream_train.gpt_export \
  --db /workspace/results/train-bf16-agnes-v1/working.sqlite \
  --output /workspace/results/train-bf16-agnes-v1/results.jsonl
```

结果明细包含题目、参考答案和学生作答，必须留在服务器受控环境中；不得上传 GitHub、下载到本机或发送给 Agnes 以外的服务，除非数据所有者另行明确允许。仅汇总数字可以报告。正在运行期间导出只是当时的一致性快照；最终统计请在队列处理完并停机后重做，使用新的输出文件名。
