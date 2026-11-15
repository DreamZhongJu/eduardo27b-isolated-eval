#!/usr/bin/env python3
"""Report completed student samples by evidenced precision without revealing data."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import unicodedata


def width(value):
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in str(value))


def pad(value, n):
    s = str(value)
    return s + ' ' * max(0, n - width(s))


def table(headers, rows):
    sizes = [max(width(row[i]) for row in [headers] + rows) for i in range(len(headers))]
    rule = '+' + '+'.join('-' * (n + 2) for n in sizes) + '+'
    print(rule)
    for number, row in enumerate([headers] + rows):
        print('| ' + ' | '.join(pad(v, sizes[i]) for i, v in enumerate(row)) + ' |')
        if number == 0: print(rule)
    print(rule)


def bound_sha(db, key):
    row = db.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
    if not row: return None
    try:
        value = json.loads(row[0])
    except (TypeError, ValueError): return None
    return value.get('sha256') if isinstance(value, dict) else None


def summarize(db):
    old_sha = bound_sha(db, 'gpt_remote_student_v1')
    bf16_sha = bound_sha(db, 'bf16_student_backend_v1')
    # Identity keys never leave the process. A missing or inconsistent identity
    # is counted separately; never silently treat duplicate results as 2 samples.
    rows = db.execute("""
        SELECT
          CASE WHEN json_valid(payload) THEN json_extract(payload,'$.source.source_id') END,
          CASE WHEN json_valid(payload) THEN json_extract(payload,'$.candidate.candidate_id') END,
          CASE WHEN json_valid(payload) THEN json_extract(payload,'$.sample_id') END,
          CASE WHEN json_valid(payload) THEN json_extract(payload,'$.sample_index') END,
          CASE WHEN json_valid(result) THEN json_extract(result,'$._continuation_execution.provider') END,
          CASE WHEN json_valid(result) THEN json_extract(result,'$._continuation_execution.precision') END,
          CASE WHEN json_valid(result) THEN json_extract(result,'$._continuation_execution.backend_manifest_sha256') END
        FROM jobs WHERE kind='student' AND state='done'
    """)
    samples = {}
    conflicted_candidates = set()
    bad_rows = 0
    for source, candidate, sid, index, provider, precision, manifest_sha in rows:
        if (not isinstance(source, str) or not source or not isinstance(candidate, str) or not candidate
                or not isinstance(sid, str) or not sid or type(index) is not int or not 0 <= index < 16):
            bad_rows += 1
            continue
        if provider == 'local_vllm_bf16' and precision == 'bfloat16' and bf16_sha and manifest_sha == bf16_sha:
            category = 'BF16'
        elif provider == 'remote_vllm' and precision == 'float16' and old_sha and manifest_sha == old_sha:
            category = 'V100-FP16'
        else:
            category = '未证实/其他'
        item = ((source, candidate), index, category)
        if sid not in samples:
            samples[sid] = item
        else:
            # Duplicate completed records for the same sample are ambiguous even
            # if labels agree: downstream cannot decide which answer to count.
            previous = samples[sid]
            conflicted_candidates.update((previous[0], item[0]))
            samples[sid] = (previous[0], previous[1], '重复/冲突')
    by_candidate = defaultdict(list)
    sample_counts = Counter()
    for candidate, index, precision in samples.values():
        by_candidate[candidate].append((index, precision))
        sample_counts[precision] += 1
    for candidate in conflicted_candidates:
        by_candidate[candidate]  # Include even a candidate present only in a duplicate row.
    categories = defaultdict(Counter)
    for candidate, entries in by_candidate.items():
        indices = [e[0] for e in entries]
        kinds = {e[1] for e in entries}
        if candidate in conflicted_candidates or '重复/冲突' in kinds or len(indices) != len(set(indices)):
            group = '重复/冲突'
        elif len(kinds) > 1:
            group = '混合来源/精度'
        else:
            group = {'BF16':'仅 BF16', 'V100-FP16':'仅 V100 FP16', '未证实/其他':'仅未证实/其他'}[next(iter(kinds))]
        complete = group != '重复/冲突' and set(indices) == set(range(16)) and len(indices) == 16
        categories[group]['候选数'] += 1
        categories[group]['16份齐全' if complete else '未齐全'] += 1
    return sample_counts, categories, bad_rows


def main():
    p = argparse.ArgumentParser(description='只读统计学生采样来源和精度；不打印原题或作答')
    p.add_argument('--db', required=True, type=Path)
    args = p.parse_args()
    path = args.db
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        p.error('需要现有的绝对路径数据库文件')
    try:
        db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=30)
        try:
            db.execute('PRAGMA query_only=ON')
            samples, categories, bad = summarize(db)
        finally:
            db.close()
    except (OSError, sqlite3.Error) as exc:
        print('只读统计失败：' + type(exc).__name__)
        return 1
    print('\n学生已完成样本的精度来源（只读）')
    names = ('BF16', 'V100-FP16', '未证实/其他', '重复/冲突')
    table(['样本标签', '样本数'], [[name, samples[name]] for name in names])
    print('\n候选题的已完成样本组成')
    groups = ('仅 BF16', '仅 V100 FP16', '仅未证实/其他', '混合来源/精度', '重复/冲突')
    table(['候选标签', '候选数', '16份齐全', '未齐全'],
          [[name, categories[name]['候选数'], categories[name]['16份齐全'], categories[name]['未齐全']] for name in groups])
    print('身份字段异常而未纳入的已完成作答行：%d。' % bad)
    print('“16份齐全”只表示序号 0–15 的学生作答已完成，不表示判分或数学质量已核验。')
    print('历史记录缺少可靠逐条精度凭据时标记为未证实，不推测为 BF16 或 FP16。')
    print('重复/冲突包含多条已完成记录或相同候选的重复样本序号，需单独核查。')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
