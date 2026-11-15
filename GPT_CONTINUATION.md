# 本地 GPT 接续正式训练队列

`gpt_continuation.py` 在独立工作副本上复用原 `Store`、题目与判分 pipeline、AIMD 窗口和 API 退避监督器。原站快照必须保持只读，绝不编辑其协议或源记录；工作副本保留原 `metadata.protocol` 及全部旧任务和结果，另设本轮 GPT 运行绑定与来源关联表。`pending` 被正常领取；原 `unknown`/`started` 各创建一次独立新尝试并保留原记录。临时网络错误、HTTP 401/402/403（认证、额度或权限可能恢复）、408、429 和 5xx 会保留每次回执并创建独立续试；延迟从 60 秒指数增长，最高 3600 秒，排队期间仍计入 pending，防止误判完成。语义未决和其他永久请求错误保留待核查，不无限重发。服务端不保证幂等：超时后无法证明先前请求是否执行，本地只保证队列内唯一活动尝试和结果血缘，不声称恰好一次调用。判断为旧学生任务已有后续判分的记录保留供核对，不重复学生作答。

原 pipeline 的 API 请求在本进程中路由至 `http://127.0.0.1:8317/v1`，请求模型 `gpt-6.1-sol`；出题/审核/等价请求 medium、判分请求 low（均为请求值，提供方是否遵守需另证）。新执行的 API 成功、拒绝和未知结果记录代理、请求模型/强度、实际响应模型（有时）、worker 环境及适配器哈希。学生由本机 vLLM 提供；截断按本地规则判错，不冒称 GPT 判分。旧 Agnes 结果不重判、不覆盖，与 GPT 结果共同存在时需在结果解释中区分来源。

审核调度仍沿用原 API 公平轮转，优先领取自生成迁移题审核，随后处理作者题；单独索引只建立在工作副本中。`status --full` 以源ID、候选ID、题面SHA、样本ID分组，要求16个独立样本有作答、明确且无冲突的判分后计入完整候选；分别汇报自生成与作者题。完整不代表题目数学质量已验证。

先确认源站已停止、压缩包完整且得到数据处理许可。以下变量需替换为已确认的本机绝对路径；执行前检查足够存储空间，`WORK` 必须不存在：

```bash
SNAP=/绝对路径/解压后的快照
WORK=/data/m20265227048/独立续跑目录
python3 -m stream_train.gpt_continuation prepare \
  --source-db "$SNAP/formal.sqlite" --config "$SNAP/config.json" --output-dir "$WORK"
```

先确认学生服务为专用、本机 127.0.0.1:18761 的 `student-8b`，且和快照学生配置一致。`gpt_scoped_pilot.py` 只在这个同一工作库中对一条自生成审核及其学生和判分做试点；拒绝或未知保留，试点通过的记录作为正式数据，后续不会重复计算。快照的模型配置/分词器配置 SHA 将与本机核验，但源站权重未哈希，不能声称权重逐字节一致。勿与同库的其他 worker 同时试点。

```bash
python3 -m stream_train.gpt_scoped_pilot \
  --db "$WORK/working.sqlite" --config "$WORK/config.json" \
  --key-file "$HOME/services/cliproxyapi/api-key.txt" \
  --station-manifest "$SNAP/manifest.json" \
  --student-model-dir /data/m20265227048/models/Meta-Llama-3.1-8B-Instruct \
  --student-service-pid "$STUDENT_PID"
```

试点确认后，API 监督与学生消费者可各启动一个；请先验证服务可用、卡未被其他人占用，并使用 `stream_train.gpt_auto_stop_student` 包装器安排各进程及专用服务的安全停止；原停卡模块不识别新消费者。以下仅为入口，必须使用已经存在的工作库：

试点若遭遇可识别的临时 API 故障，后台脚本会释放学生卡、按 60 秒起步的指数退避等待，再重新申请空闲卡并试点；不可识别或永久错误会保留状态并停止，避免无休止地重发。

```bash
python3 -m stream_train.gpt_continuation supervise \
  --db "$WORK/working.sqlite" --config "$WORK/config.json" \
  --key-file "$HOME/services/cliproxyapi/api-key.txt" \
  --adaptive-log "$WORK/api.log" --max-concurrency 8

python3 -m stream_train.gpt_continuation _student_worker \
  --db "$WORK/working.sqlite" --config "$WORK/config.json" student --workers 4

python3 -m stream_train.gpt_continuation status --db "$WORK/working.sqlite" --full
```

原站学生使用 A100/vLLM 0.18，本机虚构题验证使用 3090/vLLM 0.6.6，环境存在差异；先记录差异、核验质量，不声称数值或结果与旧站完全等价。原 `export` 不知道独立新尝试的覆盖关系，不可直接用作合并最终数据集。
