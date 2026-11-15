#!/usr/bin/env python3
"""Safely import a stopped V100 continuation snapshot into a new BF16/Agnes run.

No network, GPU, credentials, or source records are modified. All paths supplied
must be explicit; existing destination paths are never overwritten.
"""
import argparse
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile

SCHEMA = 'math-transfer-continuation-snapshot-v1'
MIGRATION = 'bf16-agnes-migration-v1'
FILES = ('working.sqlite', 'config.json', 'runtime-manifest.json', 'model-required-sha256.txt')
MEMBERS = frozenset(FILES + ('manifest.json',))

class MigrationError(Exception):
    pass


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def encode(item):
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def rename_noreplace(source, target):
    # Linux atomic no-replace avoids clobbering any concurrent destination.
    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, 'renameat2', None)
    if fn is None:
        raise MigrationError('系统不支持安全无覆盖发布；请使用其他 Linux 环境')
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    if fn(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        err = ctypes.get_errno()
        if err in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            # Some shared filesystems do not support RENAME_NOREPLACE.
            # Atomic mkdir reserves the destination; hard-link all files and
            # publish READY last. A crash leaves a visible incomplete folder
            # with no READY, which must never be started automatically.
            os.mkdir(target, 0o700)
            for item in sorted(source.iterdir()):
                if not item.is_file() or item.is_symlink():
                    raise MigrationError('暂存目录包含不可发布的文件')
                os.link(item, target / item.name)
            ready = source / 'IMPORT_READY'
            ready.write_text('bf16-agnes-import-v1\n')
            os.chmod(ready, 0o600)
            os.link(ready, target / 'IMPORT_READY')
            return
        raise OSError(err, os.strerror(err))


def check_manifest(z):
    entries = z.infolist()
    names = [x.filename for x in entries]
    if len(names) != len(MEMBERS) or set(names) != MEMBERS:
        raise MigrationError('压缩包文件清单异常')
    for entry in entries:
        if entry.is_dir() or (entry.external_attr >> 16) & 0o170000 == 0o120000:
            raise MigrationError('压缩包不能包含目录或符号链接')
    mf = z.getinfo('manifest.json')
    if mf.file_size > 1024 * 1024:
        raise MigrationError('清单异常过大')
    manifest = json.loads(z.read(mf))
    if manifest.get('schema') != SCHEMA or set(manifest.get('files', {})) != set(FILES):
        raise MigrationError('快照清单类型或文件列表不匹配')
    for name in FILES:
        item = manifest['files'][name]
        size = item.get('bytes')
        expected = item.get('sha256')
        if (type(size) is not int or size < 0 or size != z.getinfo(name).file_size
                or not isinstance(expected, str) or len(expected) != 64
                or any(c not in '0123456789abcdef' for c in expected)):
            raise MigrationError('快照清单格式错误：' + name)
    return manifest


def verify_snapshot(z, stage, manifest):
    for name in FILES:
        target = stage / name
        h = hashlib.sha256()
        n = 0
        with z.open(name, 'r') as source, target.open('xb') as out:
            os.chmod(target, 0o600)
            for block in iter(lambda: source.read(1024 * 1024), b''):
                out.write(block)
                h.update(block)
                n += len(block)
        item = manifest['files'][name]
        if n != item['bytes'] or h.hexdigest() != item['sha256']:
            raise MigrationError('快照校验失败：' + name)
    info = json.loads((stage / 'runtime-manifest.json').read_text())
    if info.get('weights_sha256_manifest') != digest(stage / 'model-required-sha256.txt'):
        raise MigrationError('原学生权重清单绑定不一致')


def check_db(db, stage, runtime, manifest):
    if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise MigrationError('快照数据库完整性检查失败')
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {'metadata', 'jobs', 'gpt_continuation_lineage_v1', 'gpt_transient_retries_v1'} <= tables:
        raise MigrationError('快照数据库缺少接续所需表')
    try:
        meta = {k: json.loads(v) for k, v in db.execute(
            "SELECT key,value FROM metadata WHERE key IN ('protocol','gpt_continuation_v1','gpt_remote_student_v1','bf16_agnes_migration_v1','bf16_student_backend_v1')")}
    except (TypeError, ValueError) as exc:
        raise MigrationError('数据库元数据无法读取') from exc
    if not {'protocol', 'gpt_continuation_v1', 'gpt_remote_student_v1'} <= set(meta):
        raise MigrationError('原始运行元数据不全')
    remote = meta['gpt_remote_student_v1']
    saved_runtime = json.loads((stage / 'runtime-manifest.json').read_text())
    if (not isinstance(remote, dict) or remote.get('manifest') != saved_runtime
            or remote.get('sha256') != digest(stage / 'runtime-manifest.json')
            or saved_runtime.get('precision') != 'float16'):
        raise MigrationError('原 V100 学生服务绑定与快照不一致')
    if 'bf16_agnes_migration_v1' in meta or 'bf16_student_backend_v1' in meta:
        raise MigrationError('数据已迁移或身份已绑定，拒绝重复迁移')
    cfg = json.loads((stage / 'config.json').read_text())
    if set(cfg) != {'namespace', 'api_base', 'api_model', 'student_base', 'student_model'}:
        raise MigrationError('原始配置字段不符合预期')
    protocol = meta['protocol']
    for key in cfg:
        if cfg[key] != protocol.get(key):
            raise MigrationError('快照配置和冻结协议不一致：' + key)
    if cfg['api_base'] != 'https://api.agnes-ai.cn/v1' or cfg['api_model'] != 'agnes-3.0-flash':
        raise MigrationError('快照不是当前已知 Agnes 协议')
    if cfg['student_base'] != 'http://127.0.0.1:18761/v1' or cfg['student_model'] != 'student-8b':
        raise MigrationError('学生服务不符合本地 BF16 续跑接口')
    if manifest.get('namespace') != cfg['namespace']:
        raise MigrationError('命名空间不一致')
    for name in ('__main__.py', 'pipeline.py', 'store.py'):
        code = runtime / 'stream_train' / name
        if not code.is_file() or code.is_symlink() or digest(code) != protocol.get('code_sha256', {}).get(name):
            raise MigrationError('冻结代码校验失败：' + name)
    groups = db.execute('SELECT kind,state,COUNT(*) FROM jobs GROUP BY kind,state').fetchall()
    if any(k not in ('generate', 'review', 'equivalence', 'student', 'grade') or
           state not in ('pending', 'started', 'done', 'rejected', 'unknown') for k, state, _ in groups):
        raise MigrationError('未知任务类型或状态')
    started = [(k, n) for k, state, n in groups if state == 'started' and n]
    if started:
        raise MigrationError('快照有在途状态，必须先核对，不自动重发：' + str(started))
    for table in ('gpt_continuation_lineage_v1', 'gpt_transient_retries_v1'):
        expected = manifest.get('database', {}).get('lineage_count' if table == 'gpt_continuation_lineage_v1' else 'transient_retry_count')
        if type(expected) is not int or db.execute('SELECT count(*) FROM ' + table).fetchone()[0] != expected:
            raise MigrationError('接续链记录数不一致：' + table)
    return cfg, groups


def seed_unresolved(db):
    """Create at most one new Agnes attempt per genuinely unresolved lineage.

    Historical unknown records are immutable. A logical task with any
    successful/rejected or pending/in-flight attempt is already accounted for.
    """
    roots = {}

    def bind(job, root):
        if job is None:
            return
        previous = roots.setdefault(job, root)
        if previous != root:
            raise MigrationError('旧重试链身份冲突，拒绝自动迁移')

    for original, attempt in db.execute(
            'SELECT original_job_id,attempt_job_id FROM gpt_continuation_lineage_v1'):
        bind(original, original)
        bind(attempt, original)
    for attempt, root in db.execute('SELECT retry_job_id,root_job_id FROM gpt_transient_retries_v1'):
        bind(attempt, roots.get(root, root))

    candidates = set()
    for (job,) in db.execute("SELECT id FROM jobs WHERE state='unknown'"):
        candidates.add(roots.get(job, job))
    groups = {}
    for job, kind, state, updated in db.execute('SELECT id,kind,state,updated FROM jobs'):
        root = roots.get(job, job)
        if root not in candidates:
            continue
        group = groups.setdefault(root, {'kind': kind, 'states': set(), 'latest': None})
        if group['kind'] != kind:
            raise MigrationError('同一重试链包含不同任务类型')
        group['states'].add(state)
        if state == 'unknown':
            rank = (float(updated or 0), job)
            if group['latest'] is None or rank > group['latest']:
                group['latest'] = rank

    db.execute('CREATE TABLE bf16_agnes_retry_v1 ('
               'root_job_id TEXT PRIMARY KEY, parent_job_id TEXT NOT NULL, '
               'attempt_job_id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, created_unix REAL NOT NULL)')
    added = {}; skipped_grade = 0
    now = time.time()
    for root, group in sorted(groups.items()):
        if group['states'] & {'pending', 'started', 'done', 'rejected'}:
            continue
        if group['latest'] is None:
            continue
        parent = group['latest'][1]
        kind = group['kind']
        row = db.execute('SELECT payload FROM jobs WHERE id=? AND state=?', (parent, 'unknown')).fetchone()
        if not row:
            raise MigrationError('未决父任务不存在')
        if kind == 'student':
            payload = json.loads(row[0])
            sample_id = payload.get('sample_id') if isinstance(payload, dict) else None
            if not isinstance(sample_id, str) or not sample_id:
                raise MigrationError('未决学生作答缺失样本身份')
            grade_id = 'grade:' + hashlib.sha256(encode(sample_id).encode()).hexdigest()
            if db.execute('SELECT 1 FROM jobs WHERE id=?', (grade_id,)).fetchone():
                skipped_grade += 1
                continue
        new_id = 'bf16-agnes-retry-v1:' + hashlib.sha256(root.encode()).hexdigest()
        if db.execute('SELECT 1 FROM jobs WHERE id=?', (new_id,)).fetchone():
            raise MigrationError('新重试任务身份冲突')
        db.execute('INSERT INTO jobs(id,kind,payload,state,result,created,updated) '
                   'VALUES(?,?,?,?,?,?,?)', (new_id, kind, row[0], 'pending', None, now, now))
        db.execute('INSERT INTO bf16_agnes_retry_v1 VALUES(?,?,?,?,?)',
                   (root, parent, new_id, kind, now))
        added[kind] = added.get(kind, 0) + 1
    return added, skipped_grade


def migrate(bundle, output, runtime):
    if not bundle.is_absolute() or bundle.is_symlink() or not bundle.is_file():
        raise MigrationError('请提供现有绝对路径压缩包')
    if not runtime.is_absolute() or runtime.is_symlink() or not runtime.is_dir():
        raise MigrationError('请提供现有绝对路径 runtime 目录')
    if not output.is_absolute() or output.exists() or not output.parent.is_dir() or output.parent.is_symlink():
        raise MigrationError('输出目录需为不存在的绝对路径，且父目录需存在')
    adapter = runtime / 'stream_train' / 'gpt_continuation.py'
    if not adapter.is_file() or adapter.is_symlink():
        raise MigrationError('缺少 BF16 Agnes 适配器')
    archive_sha = digest(bundle)
    tmp = Path(tempfile.mkdtemp(prefix='.bf16-migrate-', dir=str(output.parent)))
    try:
        with zipfile.ZipFile(bundle) as z:
            manifest = check_manifest(z)
            need = sum(manifest['files'][n]['bytes'] for n in FILES)
            if shutil.disk_usage(str(output.parent)).free < need + 512 * 1024 * 1024:
                raise MigrationError('目标空间不足，至少需要解压大小加 512 MiB')
            print('校验并解包源快照，保留所有已有任务。', flush=True)
            verify_snapshot(z, tmp, manifest)
        if digest(bundle) != archive_sha:
            raise MigrationError('压缩包在校验期间变化')
        dbpath = tmp / 'working.sqlite'
        db = sqlite3.connect(str(dbpath), timeout=30, isolation_level=None)
        try:
            cfg, groups = check_db(db, tmp, runtime, manifest)
            old_hash = manifest['files']['working.sqlite']['sha256']
            migration = {'version': MIGRATION, 'run_id': secrets.token_hex(16),
                         'snapshot_sha256': archive_sha, 'snapshot_db_sha256': old_hash,
                         'api_model': cfg['api_model'], 'api_base': cfg['api_base'],
                         'adapter_sha256': digest(adapter), 'precision': 'bfloat16',
                         'student_model': cfg['student_model'],
                         'prior_result_policy': 'preserve_old_rows_and_execution_provenance',
                         'started_policy': 'refuse_unresolved_started',
                         'source_current_run_precision': 'float16',
                         'source_precision_scope': 'v100_continuation_only',
                         'created_unix': time.time()}
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT INTO metadata(key,value) VALUES(?,?)', ('bf16_agnes_migration_v1', encode(migration)))
            added, skipped_grade = seed_unresolved(db)
            db.commit()
            checkpoint = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
            if checkpoint and checkpoint[0] != 0:
                raise MigrationError('数据库 WAL 无法完成检查点')
        except BaseException:
            if db.in_transaction: db.rollback()
            raise
        finally:
            db.close()
        # A self-contained destination starts without dangling temporary WAL.
        for suffix in ('-wal', '-shm'):
            sidecar = Path(str(dbpath) + suffix)
            if sidecar.exists() and sidecar.stat().st_size and suffix == '-wal':
                raise MigrationError('数据库 WAL 尚未安全合并')
        report = {'schema': 'bf16-agnes-import-receipt-v1', 'migration': migration,
                  'source_counts': [{'kind': k, 'state': s, 'count': n} for k, s, n in groups],
                  'original_jobs_modified': 0, 'new_unresolved_attempts': added,
                  'student_unknown_skipped_existing_grade': skipped_grade,
                  'target_db_sha256': digest(dbpath),
                  'source_manifest': manifest}
        (tmp / 'migration.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        os.chmod(tmp / 'migration.json', 0o600)
        # Keep original manifest and all provenance with the imported run.
        (tmp / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        os.chmod(tmp / 'manifest.json', 0o600)
        for suffix in ('-wal', '-shm'):
            sidecar = Path(str(dbpath) + suffix)
            if sidecar.exists(): sidecar.unlink()
        # On filesystems supporting atomic rename, publish the READY marker
        # together with the directory. The fallback publishes it last.
        try:
            rename_noreplace(tmp, output)
            if not (output / 'IMPORT_READY').exists():
                # The whole directory is already atomically published.
                (output / 'IMPORT_READY').write_text('bf16-agnes-import-v1\n')
                os.chmod(output / 'IMPORT_READY', 0o600)
        except BaseException:
            # Never clean or overwrite a partially published destination.
            raise
        print('导入完成：' + str(output), flush=True)
        print('旧任务全部保留，未修改任何旧任务状态；在途任务：0。', flush=True)
        print('新增未决接续尝试（按阶段）：' + json.dumps(added, ensure_ascii=False), flush=True)
        print('已有判分而保留的未决学生样本：%d。' % skipped_grade, flush=True)
        print('下一步先启动 BF16 学生服务并进行小规模验证。', flush=True)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--runtime', type=Path, default=Path(__file__).resolve().parent / 'runtime')
    a = p.parse_args()
    os.umask(0o077)
    try:
        migrate(a.bundle, a.output, a.runtime)
    except (MigrationError, OSError, ValueError, KeyError, sqlite3.Error, zipfile.BadZipFile) as e:
        print('迁移未完成：' + str(e), file=sys.stderr)
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
