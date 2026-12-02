# T-036：把 A 组第 100 步的权重差压成 LoRA（路线 E 支线 E-R 第一步）

任务卡：`组织/任务/T-036_A组权重差压成LoRA.md`。这个包只有代码，不含数据、权重或日志。

| 文件 | 阶段 | 做什么 |
|---|---|---|
| `common_t036.py` | 共用 | 命名归一、模块分类、Gram 矩阵求 σ²、能量、bf16 刻度、LoRA 分解、PEFT 读写、合并、KL、T-035 减速闸 |
| `stage1_spectrum.py`、`run_t036_stage1.sh` | 1（只用 CPU） | 逐个张量算 ΔW = W_A − W_base（fp32），报改动比例、相对范数、秩 8/32/128/512 的能量；A 侧是 bf16 时加报取整诊断，以及把 ≤1 刻度的元素清零后的能量 |
| `stage2_fidelity.py`、`stage2_vllm_check.py`、`run_t036_stage2.sh` | 2（1 张卡） | GPU 上精确 SVD，存 PEFT 适配器（秩 32/128/512）；在 A 组开发集对话的导师 token 上算 KL(A‖M)、保真度和 top-1 一致率；用 vLLM 把秩 32 当插件挂上，和合并版比 log-prob |
| `stage3_dev_eval.py`、`run_t036_stage3.sh` | 3（空档卡） | 把选中的档合并成完整模型，跑 T-033 的 ③ 开发集模拟（代码不改，只换导师锁），再做配对差、保留率和卡上的判据 |
| `calibrate_fp32.py`、`run_t036_calib.sh` | fp32 标定（收件箱第 1 条，只用 CPU、4 线程） | 拿 T-026 的 FSDP fp32 检查点和它自己的 bf16 导出，各对 base 算一份 ΔW 谱，报每档的能量差、fp32 里小于半个刻度的元素比例、取整误差，以及导出是否等于检查点取整到 bf16 |
| `calibrate2_subspace.py`、`run_t036_calib2.sh` | 标定 2（收件箱第 2 条，只用 CPU、4 线程） | 路线 A 上：取 bf16 ΔW 的前 r 个奇异方向，报 ① 子空间捕获 ‖U Uᵀ ΔW_fp32 V Vᵀ‖²/‖ΔW_fp32‖²、② 直接误差 ‖ΔW_fp32 − [ΔW_bf16]_r‖²/‖ΔW_fp32‖²，都和 fp32 自己的最优比；检查点被删或 T-035 有新运行目录就马上让开 |
| `a2_spectrum.py`、`run_t036_a2.sh` | A2-0 + A2-1（卡第 2 版，收件箱第 3、4 条，只用 CPU、4 线程） | A2-0：base 分片 sha256、检查点每个矩阵离 base 的相对改动 ≤ 0.02（否则不是同一份 base，停）、复现-A 导出对清单和 T-017 值、shm 和 `/data` 剩多少。A2-1：T-035 第 100 步 shm 里 fp32 检查点和 bf16 导出的谱并排比；从 fp32 ΔW 出秩 32/128/512 的 PEFT 适配器，写到本任务自己的 shm 目录，秩 32、128 另存到 `/data`（≤ 1 GB）；全秩 ΔW 存成 bf16 放 shm 的 `full_delta/`（base 的键名，带索引和 sha256 清单），报和 fp32 的余弦；shm 剩得不够给 T-034 留 100 GB 时不存全秩 ΔW，状态 `T036_A2SPEC_DONE_NO_FULL_DELTA`。T-035 还在跑时不启动，T-034 减速就停 |
| `test_t036.py` | 单测 | 卡第 6 条的三项，以及谱、取整、命名、KL、减速闸、判据，外加阶段 1 的小模型端到端测试 |
| `a2_common.py`、`a2_tools.py` | A2-2 到 A2-5 的 CPU 部分（卡第 2 版，收件箱第 4 条；代码先写，还没上服务器） | α 乘进 B（`scale-adapter`）；LoRA 和全秩 ΔW 按规范名合并到 base 或复现-A 上，fp32 相加再转回 bf16，只许写到 `/dev/shm`（`merge`）；对话存档的字段检查、`student_solved_before`（math-verify 判学生上一条消息）、逐文件行数和 sha256 清单（`manifest`），拟合时拒读 `split=dev`；A2-3 判据（D3 保留率、D4/D5 第 1–3 条、选哪个组合去盲标，`decide`）；A2-4 抽题、中性编号导出和封存对照表、统计（McNemar、作者裁判对盲标的 P/R/F1、κ）；A2-5 分叉点、前缀、长度 ±15% 筛选 |
| `a2_fidelity.py` | A2-2 第 2 步（1 张卡） | 在 D2 的对话上算 KL(A-2 ‖ base + LoRA_r) 保真度和区间，选 A2-3 用哪一档；vLLM 不合并挂载，挂在 base 和复现-A 上，α = 1.0 和 0.5，各和 fp32 合并再转 bf16 的版本比最大绝对差 |
| `a2_dev_sim.py` | A2-2 第 1 步（D2）和 A2-3（D0、D1、D3–D6），收件箱第 5 条 | 口径照 T-038：直接调 T-038 自己的 `headroom_runner.py`（固定 kit 版本），D0 走它的 C1，其余走 C2、只换 `--a2-tutor`；学生和 27B 裁判本脚本起一次，按外部地址传给每次调用；只用 `--gpus` 里的卡；D3–D6 的合并模型只放 `/dev/shm`，每档跑完就删；另写卡上“对话存档”格式（`t036_transcripts/`）、逐题指标表和 A2-3 判据要的比例 |
| `run_t036_a2_2.sh`、`run_t036_a2_3.sh`、`t036_gpu_env.sh` | A2-2、A2-3 入口 | 环境照 T-038 的 `run_headroom_test.sh`；先跑单测；T-035 还在跑就不启动 |
| `build_release_kit.py` | 打包 | 白名单只放 `.py`、`.sh`、`.md`，另附 `SHA256SUMS` |

口径说明：

- 能量是 Σ_{i≤r} σ_i² / Σ σ_i²。σ² 由短边 Gram 矩阵在 fp64 下求特征值得到，ΔW 本身按 fp32 算。248320×2560 的 embedding 分块累加，不会复制出整份 fp64。
- `random_floor` 等于 r / min(m, n)，是 i.i.d. 满秩噪声的大致下限，只作参考。
- 取整诊断：刻度指 base 权重处的 bf16 间隔。`frac_lt_1ulp` 是改动绝对值小于 1 个刻度（在 bf16 导出里就是没变）的元素比例；`energy_share_le_1ulp` 是改动正好 1 个刻度（多半是取整造成的）的那部分元素占 ‖ΔW‖² 的比例；`denoised_energy_r*` 是把这些元素清零以后重算的能量。
- 非矩阵参数（norm、conv1d、A_log、dt_bias）只报改动范数，阶段 2、3 一律用 base 的。embedding 和 lm_head 也不进 LoRA。
- T-035 减速闸读最新的 `runs/t035_*/**/step-statistics/<N>.json`。我们开跑以后完成的某一步，如果 `timing_s/step` 比前一步慢 10% 以上，就停下，状态写 `T036_STAGE1_STOPPED_T035_SLOWDOWN`。
