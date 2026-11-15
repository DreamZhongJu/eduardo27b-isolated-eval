#!/usr/bin/env python3
"""Safely drain the current Slurm continuation and export a consistent snapshot.

No actions occur on import. Production entrypoint is intentionally pinned to the
specific live run; no credentials, log files, or model files enter the archive.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import sqlite3
import stat
import tempfile
import time
from urllib.parse import quote, urlsplit
import zipfile

WORK = Path('/data/m20265227048/train-gpt-continuation-slurm-v2')
CODE = Path('/home/m20265227048/项目/数学迁移/代码与工作树/eduardo-v100-student-remote')
RUNTIME = Path('/data/m20265227048/artifacts/v100-bzhang-student/gdzhou-student-manifest.json')
MODEL_MANIFEST = Path('/data/m20265227048/artifacts/v100-bzhang-student/model-required-sha256.txt')
MODULE = 'stream_train.slurm_student_coordinator'
SCHEMA = 'math-transfer-continuation-snapshot-v1'
DEFAULT_OUTPUT = Path('/home/m20265227048/数学迁移_V100续跑快照.zip')
SECRET_PATTERN = re.compile(rb'(?i)(?:(?:sk|cpk)-[a-z0-9_-]{24,}|bearer\s+[a-z0-9_.-]{24,})')
KINDS = ('generate', 'review', 'equivalence', 'student', 'grade')
STATES = ('pending', 'started', 'done', 'rejected', 'unknown')


class ExportError(Exception):
    pass


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_process(pid):
    p = Path('/proc') / str(pid)
    if p.stat().st_uid != os.geteuid():
        raise ExportError('进程所有者不匹配')
    raw = (p / 'cmdline').read_bytes().split(b'\0')
    args = [x.decode('utf-8', 'surrogateescape') for x in raw if x]
    fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
    return args, int(fields[19])  # starttime, procfs field 22


def option(args, flag):
    return [args[i + 1] for i, x in enumerate(args[:-1]) if x == flag]


def work_processes(work):
    result = {'coordinator': [], 'worker': []}
    db = str(work / 'working.sqlite')
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            if p.stat().st_uid != os.geteuid():
                continue
            args, stamp = read_process(int(p.name))
            coordinator = MODULE in args and option(args, '--work') == [str(work)]
            related = (db in option(args, '--db') and any(
                x in args for x in ('stream_train.remote_student_worker',
                                    'stream_train.gpt_continuation',
                                    'stream_train.api_adaptive_external',
                                    'stream_train.api_retry_supervisor')))
            if coordinator:
                result['coordinator'].append((int(p.name), stamp))
            elif related:
                result['worker'].append((int(p.name), stamp))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, IndexError) as exc:
            raise ExportError('无法安全扫描同账号进程: ' + type(exc).__name__) from None
    return result


def pidfd_call(number, *args):
    if os.uname().sysname != 'Linux' or os.uname().machine not in ('x86_64', 'amd64'):
        raise ExportError('当前平台不支持安全进程句柄')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    value = libc.syscall(ctypes.c_long(number), *[ctypes.c_long(a) for a in args])
    if value < 0:
        raise ExportError('无法安全操作进程句柄，未继续')
    return value


def signal_coordinator(pid, stamp, work):
    fd = pidfd_call(434, pid, 0)  # pidfd_open
    try:
        args, now = read_process(pid)
        if now != stamp or MODULE not in args or option(args, '--work') != [str(work)]:
            raise ExportError('协调器身份变化，未发送停止信号')
        pidfd_call(424, fd, int(signal.SIGTERM), 0, 0)  # pidfd_send_signal
        return fd
    except BaseException:
        os.close(fd)
        raise


def acquire_existing_lock(path):
    fd = os.open(str(path), os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid():
            raise ExportError('协调器锁文件身份异常')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def drain_and_lock(work, timeout):
    seen = work_processes(work)
    if len(seen['coordinator']) > 1:
        raise ExportError('发现多个本队列协调器，未停止')
    deadline = time.monotonic() + timeout
    handle = None
    if seen['coordinator']:
        pid, stamp = seen['coordinator'][0]
        handle = signal_coordinator(pid, stamp, work)
        print('已请求协调器安全停止，等待 API 和学生在途任务落盘。', flush=True)
    try:
        if handle is not None:
            poller = select.poll()
            poller.register(handle, select.POLLIN)
            if not poller.poll(max(0, int((deadline-time.monotonic())*1000))):
                raise ExportError('等待协调器排空超时；未强杀、未导出')
        while True:
            alive = work_processes(work)
            if not alive['coordinator'] and not alive['worker']:
                try:
                    lock = acquire_existing_lock(work / '.gpt-background.lock')
                    break
                except BlockingIOError:
                    pass
            if time.monotonic() >= deadline:
                raise ExportError('队列进程或锁尚未退出；未导出')
            time.sleep(1)
        if any(work_processes(work).values()):
            os.close(lock)
            raise ExportError('获得锁后检测到同队列进程，未导出')
        return lock
    finally:
        if handle is not None:
            os.close(handle)


def backup_db(source, destination):
    src = sqlite3.connect('file:' + quote(str(source), safe='/') + '?mode=ro', uri=True, timeout=15)
    dst = sqlite3.connect(str(destination), timeout=15)
    try:
        src.backup(dst, pages=2048, sleep=.05)
    finally:
        dst.close()
        src.close()


def inspect_db(path):
    db = sqlite3.connect('file:' + quote(str(path), safe='/') + '?mode=ro', uri=True, timeout=15)
    try:
        if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise ExportError('快照完整性检查失败')
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        need = {'jobs', 'metadata', 'gpt_continuation_lineage_v1', 'gpt_transient_retries_v1', 'gpt_pilot_receipts_v1'}
        if not need <= tables:
            raise ExportError('快照缺少接续或回执表')
        counts = {}
        for kind, state, n in db.execute('SELECT kind,state,COUNT(*) FROM jobs GROUP BY kind,state'):
            if kind not in KINDS or state not in STATES:
                raise ExportError('出现无法识别的队列类型或状态')
            counts.setdefault(kind, {})[state] = n
        meta = dict(db.execute('SELECT key,value FROM metadata'))
        for key in ('protocol', 'source_sha256', 'gpt_continuation_v1', 'gpt_remote_student_v1'):
            if key not in meta:
                raise ExportError('缺少队列绑定信息')
        source = json.loads(meta['source_sha256'])
        if not isinstance(source, str) or not re.fullmatch(r'[0-9a-f]{64}', source):
            raise ExportError('原始来源摘要无效')
        continuation = json.loads(meta['gpt_continuation_v1'])
        if not isinstance(continuation, dict):
            raise ExportError('接续执行信息无效')
        return {
            'source_sha256': source,
            'counts': counts,
            'started_total': sum(v.get('started', 0) for v in counts.values()),
            'metadata_sha256': {k: hashlib.sha256(str(v).encode('utf-8')).hexdigest()
                                for k, v in meta.items()},
            'lineage_count': db.execute('SELECT COUNT(*) FROM gpt_continuation_lineage_v1').fetchone()[0],
            'transient_retry_count': db.execute('SELECT COUNT(*) FROM gpt_transient_retries_v1').fetchone()[0],
            'continuation_api_model': continuation.get('api_model'),
            'continuation_reasoning_effort': continuation.get('requested_reasoning_effort'),
        }
    finally:
        db.close()


def known_secrets():
    """Read known local credential files only for comparison; never export them."""
    values = []
    for p in (Path('/home/m20265227048/services/cliproxyapi/api-key.txt'),
              Path('/home/m20265227048/.config/math-transfer/agnes.key')):
        try:
            if p.is_file() and not p.is_symlink() and p.stat().st_size <= 4096:
                value = p.read_bytes().strip()
                if len(value) >= 16:
                    values.append(value)
        except OSError:
            continue
    return tuple(values)


def secret_scan(path):
    """Best effort scan of text/blob content; absence of a match is not a guarantee."""
    db = sqlite3.connect('file:' + quote(str(path), safe='/') + '?mode=ro', uri=True, timeout=15)
    try:
        private_values = known_secrets()
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            name = '"' + table.replace('"', '""') + '"'
            for row in db.execute('SELECT * FROM ' + name):
                for value in row:
                    if isinstance(value, str):
                        value = value.encode('utf-8', 'surrogatepass')
                    if isinstance(value, bytes) and (SECRET_PATTERN.search(value) or any(
                            secret in value for secret in private_values)):
                        raise ExportError('数据库出现疑似密钥，未发布压缩包')
    finally:
        db.close()


def text_has_secret(data):
    return bool(SECRET_PATTERN.search(data) or any(value in data for value in known_secrets()))


def make_manifest(stage, work, runtime, code, code_hashes):
    database = inspect_db(stage / 'working.sqlite')
    config = json.loads((stage / 'config.json').read_text(encoding='utf-8'))
    required = {'namespace', 'api_base', 'api_model', 'student_base', 'student_model'}
    if set(config) != required or not all(isinstance(v, str) for v in config.values()):
        raise ExportError('配置结构无法识别；未导出')
    for key in ('api_base', 'student_base'):
        url = urlsplit(config[key])
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ExportError('配置包含无法安全导出的 URL')
    if text_has_secret((stage / 'config.json').read_bytes()):
        raise ExportError('配置中出现疑似密钥；未导出')
    secret_scan(stage / 'working.sqlite')
    files = {}
    for name in ('working.sqlite', 'config.json', 'runtime-manifest.json', 'model-required-sha256.txt'):
        p = stage / name
        files[name] = {'sha256': digest(p), 'bytes': p.stat().st_size}
    return {'schema': SCHEMA, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'namespace': config['namespace'], 'student_model': config['student_model'],
            'student_model_id': 'meta-llama/Llama-3.1-8B-Instruct',
            'source_run': {'slurm_job_id': '254859', 'precision': 'float16',
                           'hardware': 'Tesla V100-SXM2-32GB', 'vllm_version': '0.6.6.post1',
                           'gpt_provider': 'local_gpt_proxy',
                           'scope': 'v100_continuation_only; archive also contains unchanged earlier A100 results',
                           'initial_snapshot_manifest_sha256': code_hashes['initial_manifest']},
            'next_run': {'precision': 'bfloat16', 'api_provider': 'agnes',
                         'requires_isolated_runtime_binding': True},
            'started_policy': 'preserved_unmodified_do_not_resubmit_automatically',
            'secret_scan': 'best_effort_not_guaranteed', 'database': database,
            'code_sha256': {k: v for k, v in code_hashes.items() if k != 'initial_manifest'},
            'files': files}


def export_locked(work, runtime, code, output, model_manifest=MODEL_MANIFEST):
    source = work / 'working.sqlite'
    config = work / 'config.json'
    for p in (source, config, runtime, model_manifest):
        if not p.is_file() or p.is_symlink():
            raise ExportError('必要输入不存在或是符号链接')
    if output.exists():
        raise ExportError('目标文件已存在，不覆盖')
    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(output.parent)).free
    if free < source.stat().st_size * 2 + 256 * 1024 * 1024:
        raise ExportError('目标目录空间不足，需保留至少两倍数据库大小')
    code_files = ('stream_train/pipeline.py', 'stream_train/gpt_continuation.py',
                  'stream_train/remote_student_coordinator.py', 'stream_train/slurm_student_coordinator.py')
    code_hashes = {name: digest(code / name) for name in code_files}
    code_hashes['initial_manifest'] = digest(Path('/data/m20265227048/math-transfer-station-snapshot-3e56d5bd/manifest.json'))
    with tempfile.TemporaryDirectory(prefix='.math-bf16-export-', dir=str(output.parent)) as tmp:
        stage = Path(tmp)
        print('正在生成包含已提交 WAL 的 SQLite 一致性快照。', flush=True)
        backup_db(source, stage / 'working.sqlite')
        shutil.copyfile(config, stage / 'config.json')
        shutil.copyfile(runtime, stage / 'runtime-manifest.json')
        shutil.copyfile(model_manifest, stage / 'model-required-sha256.txt')
        runtime_info = json.loads((stage / 'runtime-manifest.json').read_text(encoding='utf-8'))
        if runtime_info.get('weights_sha256_manifest') != digest(stage / 'model-required-sha256.txt'):
            raise ExportError('模型逐文件摘要清单与原运行绑定不一致')
        if text_has_secret((stage / 'runtime-manifest.json').read_bytes()):
            raise ExportError('运行信息出现疑似密钥，未导出')
        print('正在校验完整性、绑定和疑似密钥；原始数据不在终端显示。', flush=True)
        manifest = make_manifest(stage, work, runtime, code, code_hashes)
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        archive = stage / 'bundle.zip'
        print('正在压缩快照，请稍候。', flush=True)
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
            for name in ('working.sqlite', 'config.json', 'runtime-manifest.json', 'model-required-sha256.txt', 'manifest.json'):
                z.write(stage / name, arcname=name)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ExportError('压缩包完整性校验失败')
        if output.exists():
            raise ExportError('目标文件已出现，不覆盖')
        os.link(str(archive), str(output))  # atomic no-overwrite on the same filesystem
        os.chmod(output, 0o600)
    print('快照已完成：%s' % output, flush=True)
    print('压缩包 SHA-256：%s' % digest(output), flush=True)
    print('仍标记进行中的任务：%d；状态原样保留。' % manifest['database']['started_total'], flush=True)
    if manifest['database']['started_total']:
        print('存在未确认的在途记录，导入后必须先核对，不得自动重发。', flush=True)


def main():
    parser = argparse.ArgumentParser(description='安全停止当前任务并导出 SQLite 一致性快照')
    parser.add_argument('--stop-and-export', action='store_true', required=True,
                        help='明确请求停止当前运行任务、排空后导出')
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT),
                        help='不存在的绝对 zip 路径；默认放在 home 目录')
    parser.add_argument('--timeout', type=int, default=2400, help='最大排空等待秒数')
    a = parser.parse_args()
    os.umask(0o077)
    output = Path(a.output)
    if not output.is_absolute() or output.suffix != '.zip' or not 60 <= a.timeout <= 7200:
        parser.error('输出需是绝对 .zip 路径，超时须为 60–7200 秒')
    if output.exists() or not output.parent.is_dir() or output.parent.is_symlink():
        raise ExportError('目标已存在或目标目录无效')
    source = WORK / 'working.sqlite'
    if not source.is_file() or source.is_symlink() or not WORK.is_dir() or WORK.is_symlink():
        raise ExportError('运行目录或数据库身份异常')
    if shutil.disk_usage(str(output.parent)).free < source.stat().st_size * 2 + 256 * 1024 * 1024:
        raise ExportError('目标目录空间不足，未停止任务')
    db_identity = (source.stat().st_dev, source.stat().st_ino)
    lock = drain_and_lock(WORK, a.timeout)
    try:
        if (source.stat().st_dev, source.stat().st_ino) != db_identity:
            raise ExportError('队列文件身份变化，未导出')
        export_locked(WORK, RUNTIME, CODE, output)
    finally:
        os.close(lock)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ExportError, OSError, sqlite3.Error, ValueError, KeyError, zipfile.BadZipFile) as exc:
        detail = str(exc) if isinstance(exc, ExportError) else type(exc).__name__
        print('停止或导出未完成：' + detail, flush=True)
        raise SystemExit(1)
