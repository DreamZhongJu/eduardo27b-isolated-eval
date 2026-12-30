# J-002（原 T-093）第 2 版：步骤 2–3 离线包

> 目录名 `t093_error_explanation/` 与包名按收件箱第 3 条保持不变；新汇报与交审材料统一以 `J-002` 开头。
> 本包零 `eduardo` 依赖，全部为自有代码。

## 核心规则（第 2 版）
- **完整解答**：`Qwen3.6-27B` 开思考生成并核答案（优先复用 T-065 可见解，否则最多 4 次重试，去思考，每题固定一份）。
- **学生例题取错**：冻结 `Meta-Llama-3.1-8B-Instruct`（bf16，`max_tokens=2048`）做例题 16 次；只从真错样本中选最多 3 份，优先不同最终答案；缺失、失败、判不出绝不当真错或全对。
- **教师讲解**：`Qwen3.6-27B` **关思考**（`temp=1.0`, `top_p=0.95`），使用方案第 2 版原提示词，严格输出 `<diagnosis>...</diagnosis>` 与 `<explanation>...</explanation>` 两段。
- **长度上限**：`max(250, floor(完整解答可见 token 数 / 2))`；不查重写全文、保留步骤、1.5 倍或讲解末答。
- **隔离**：老师不接触任何作业题面/解答/作答；学生仅在同一例题与完整解答后追加 `Teacher's note on your mistakes` 节中的讲解正文，绝不接收 `<diagnosis>` 或任何 `<think>`。两阶段先落盘锁定候选，再进入作业作答。
- **交叉验收**：`hw1 -> hw2` 与 `hw2 -> hw1` 双向挑选（平局取最小槽序，绝不看验收题），对比同批 `standard_solution`。平均差 ≤ 0 则触发停机规则 #1（不进入第 4 步）。

## 与 J-001（原 T-092）的机内清单接口（JSONL，每行一题）
- `source_id`: 非空唯一题号（不含测试集特征词）
- `split`: `"train"` 或 `"dev"`（禁止 `"test"`）
- `source_problem`: 例题题面
- `source_answer`: 例题标准答案
- `ref_solution` (可选): T-065 已核可见完整解
- `ref_solution_verified` (可选 bool): 是否已与 `source_answer` 核过
- `ref_solution_source` (可选): 如 `"t065_reused"`
- `homeworks`: 训练至少 2 道、开发至少 1 道互不相同的合格作业（仅 `C`/`D`，拒收 `A`/`B`/`E` 及原论文作业），每项含：
  - `homework_id`, `problem`, `answer`, `grade_label` (`"C"`/`"D"`), `source_type` (`"self_built"`), `solution` (可选), `difficulty` (可选: `"easy"`/`"medium"`/`"hard"`, 供第 5 步 GRPO)

## 入口命令
- 语法/预检：`bash run_t093_step2_3.sh preflight <manifest.jsonl> <fresh_run_dir>`
- 冒烟：`bash run_t093_step2_3.sh smoke <manifest.jsonl> <fresh_run_dir> --limit 3 --teacher-url ... --student-url ... --judge-url ... --tokenizer-path ...`
- 全量：`bash run_t093_step2_3.sh full <manifest.jsonl> <fresh_run_dir> --smoke-timing-json <smoke/timing.json> --teacher-url ... --student-url ... --judge-url ... --tokenizer-path ...`
