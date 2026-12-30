# j013_near_analysis（J-013 只读五项拆解工具）

独立、纯 CPU、零模型请求、零外部依赖（Python 3.8+ 标准库）的只读诊断脚本包。
仅代码白名单，不含任何数据、日志、权重或密钥；输出仅含汇总数字与计数，禁止包含题目/答案/讲解/作答原文。

## 覆盖范围（收件箱第 1 条）
1. **分组拆分**：分别统计 `dev_near51`（A/B 48 + 预筛 3）、`dev_author89`、`train_near140`（A/B 130 + 预筛 10）；连接 J-001 清单与原始裁判记录区分 A（换数字）、B（小改）、预筛、缺类及其他档。`calib_summary.json` 仅含聚合 `author_dist`，无逐题记录时绝不将论文 89 冒充 A/B。配对 95% 区间复用 `paired_bootstrap_ci_pp`（`seed=42`，`n_resamples=10000`）。
2. **例题 16 次答对分档**：按 `example_attempts.jsonl` 真实 16 次答对数分 `0–4`、`5–11`、`12–16`，未判/缺测单列；A/B 合计与预筛分列。
3. **同题近远对照**：`dev_near51`/`dev_author89` 对 `dev_far24`，`train_near140` 对 `train_far55`；另列训练换题同题可比覆盖（不混入 `far55` 主行），多作业先题内等权；逐题核验例题、原解、16 次、8 槽同源。
4. **讲解极差与前后 4 次排名**：严格沿用第 92/96 条 `far_group_item92.py`，按真实 `choice_index` `0..3` / `4..7` 切分，分别报 `valid_only` 与 `full8`，显式列分母、全并列、不可比、全对与半格全未判计数。
5. **泄答筛查与剔除后重算**：仅规则核查（零新增模型），区分 `confirmed_leak`、`suspect_uncertain`、`in_example_already`、`number_coincidence`、`clean_no_hit`、`uncheckable`；剔除后空题两边齐去，报 `exclude_confirmed` 与 `exclude_confirmed_and_suspect` 敏感性。

## 用法
```bash
PYTHONPATH=<解压目录> python3 -B -m j013_near_analysis.cli suite --help
```
