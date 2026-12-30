# j013_near_analysis v3（J-013 只读五项拆解 + 事项 217 同讲解两差之差表）

独立、纯 CPU、零模型请求、零外部依赖（Python 3.8+ 标准库）、不实算哈希。
仅代码白名单，不含任何数据、日志、权重或密钥；汇总 JSON 零原文，候选定位 JSONL 仅机内 `0o600` 留存。

## v3 主要修订（暂停 v2，合修原审全部意见与事项 217）
1. 支持 `--dev-author-spotcheck` / `--spotcheck-jsonl`（联接 `v8 calib_spotcheck_server_only.jsonl` `group=="author"` 抽查标签，未联接到单列缺类，绝不借聚合 `author_dist` 伪填 A/B）。
2. 严格四项同源校验（缺字段/空值标 `unconfirmable` 绝不当一致；核 `example_problem`、`ref_solution_visible`、16 次 `status/is_correct/truncated/extracted_answer/response_text(or text)/choice_index/selected(or selected_indices)`、8 槽 `valid/technical_failure/diagnosis/explanation/choice_index`，`all_correct_16` 免槽单计）。同时报 `raw_overlap_n` 与 `strict_same_source_n`。
3. 新增事项 217 **同题、同讲解换作业两差之差表**（`item3b_same_expl_diff_in_diffs`）：`dev_near51 vs dev_author89`（另列 `AB 48`、`prefilter 3`）与 `dev_far24 vs dev_author89`，配对重采样 `10000` 次、`seed=42`，两近组不合并。
4. 训练换题 `cross_hw` 严格按 `cross_hw_item77.py:29-94` 逐臂确判分母重算（整臂未判算缺测，缺槽绝不默认退回）。
5. 泄答筛查改多规则掩码（不再因例题先命中或共用模板长串遮蔽/误报）；支持 `--out-leak-candidates-jsonl`（机内 `0o600` 候选定位）与 `--leak-reviews-jsonl`（人工复核回填），仅按有效份重算（空题两边齐去）。
6. 新增 `--strict`（遇缺失组或未完成作业返回 `rc=2`）。
