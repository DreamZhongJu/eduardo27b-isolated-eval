#!/usr/bin/env python3
"""BF16 A100 continuation: isolated runtime, durable queue and Agnes only."""
import argparse
import csv
import contextlib
import io
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'runtime'))
from stream_train import gpt_continuation as continuation
from stream_train import auto_stop_student as guard
from stream_train import gpt_scoped_pilot as pilot
from stream_train import __main__ as app
from stream_train import agnes_protocol_probe as api_probe
from stream_train import pipeline
from stream_train.store import encode

EXPECTED_NAMES = {'config.json', 'generation_config.json', 'model.safetensors.index.json',
                  'tokenizer.json', 'tokenizer_config.json'} | {
                      'model-%05d-of-00004.safetensors' % n for n in range(1, 5)}


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def verify_model(model, checksum):
    raw = checksum.read_bytes()
    if len(raw) > 10000:
        raise ValueError('模型校验清单过大')
    entries = {}
    for line in raw.decode('ascii').splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  \./([A-Za-z0-9_.-]+)', line)
        if not match or match.group(2) in entries:
            raise ValueError('模型校验清单无效')
        entries[match.group(2)] = match.group(1)
    if set(entries) != EXPECTED_NAMES:
        raise ValueError('模型校验清单文件不完整')
    for name, want in entries.items():
        path = model / name
        if not path.is_file() or hash_file(path) != want:
            raise ValueError('模型文件校验不通过: ' + name)
    return hashlib.sha256(raw).hexdigest(), entries


def gpu_info(index):
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu',
                                      '--format=csv,noheader,nounits'], text=True, timeout=20)
    rows = list(csv.reader(output.splitlines()))
    matches = [[x.strip() for x in row] for row in rows if row and row[0].strip() == str(index)]
    if len(matches) != 1 or len(matches[0]) != 5:
        raise ValueError('目标 GPU 不存在')
    idx, name, used, total, util = matches[0]
    if 'A100' not in name or int(total) < 75000:
        raise ValueError('需要 A100 80GB')
    return {'index': int(idx), 'name': name, 'used': int(used), 'total': int(total), 'util': int(util)}


def check_free(index):
    # Account for allocations from other users even when their PIDs are hidden by Docker.
    card = gpu_info(index)
    if card['used'] > 256 or card['util'] > 5:
        raise ValueError('所选 GPU 已被占用')
    return card


def check_bf16(index):
    env = os.environ.copy()
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['CUDA_VISIBLE_DEVICES'] = str(index)
    code = ("import json,torch; assert torch.cuda.device_count()==1; "
            "c=torch.cuda.get_device_capability(0); "
            "print(json.dumps({'capability':list(c),'bf16':bool(torch.cuda.is_bf16_supported())}))")
    raw = subprocess.check_output([sys.executable, '-c', code], env=env, timeout=120, text=True)
    data = json.loads(raw.splitlines()[-1])
    if not data['bf16'] or data['capability'][0] < 8:
        raise ValueError('目标 GPU 或 torch 不支持原生 BF16')
    return data


def write_backend(work, model, gpu, checksums):
    digest, hashes = checksums
    item = {'schema': 'bf16-student-v1', 'hostname': socket.gethostname(),
            'address': '127.0.0.1', 'model': 'student-8b', 'backend': 'vllm',
            'vllm_version': importlib.metadata.version('vllm'), 'precision': 'bfloat16',
            'model_path': str(model), 'config_sha256': hashes['config.json'],
            'tokenizer_sha256': hashes['tokenizer.json'],
            'tokenizer_config_sha256': hashes['tokenizer_config.json'],
            'weights_sha256_manifest': digest, 'gpu_indices': [gpu]}
    path = work / 'bf16-student-manifest.json'
    data = (json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode()
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise ValueError('BF16 后端身份与原运行不一致；不自动改绑')
    else:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
    return path


def port_free(port):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))


def stop_supervisor(process):
    if process is None or process.poll() is not None:
        return
    # Its producer drains submitted API calls before exiting; never resend them.
    process.terminate()
    while process.poll() is None:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            print('等待 Agnes 在途请求安全落盘。', flush=True)


def stop_worker(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=1900)
    except subprocess.TimeoutExpired:
        raise RuntimeError('学生消费者未能安全排空')


def stop_service(process):
    if process is None or process.poll() is not None:
        return
    # Wrapper is the direct child and pins its own process group while alive.
    process.terminate()
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        if os.getpgid(process.pid) != process.pid:
            raise RuntimeError('学生服务进程组身份变化')
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def cleanup_processes(supervisor, worker, service):
    """Attempt every owned child cleanup even if an earlier cleanup fails."""
    try:
        try:
            stop_supervisor(supervisor)
        finally:
            if worker is not None and worker.poll() is None:
                stop_worker(worker)
    finally:
        if service is not None:
            stop_service(service)


def runtime_environment():
    """Do not inherit an old project PYTHONPATH into any worker subprocess."""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'runtime')
    return env


def verify_child_runtime(env):
    code = "import pathlib,stream_train; print(pathlib.Path(stream_train.__file__).resolve())"
    output = subprocess.check_output([sys.executable, '-c', code], cwd=str(ROOT), env=env,
                                     text=True, timeout=30).strip()
    expected = str((ROOT/'runtime'/'stream_train'/'__init__.py').resolve())
    if output != expected:
        raise RuntimeError('子进程运行代码目录不匹配')


def synthetic_student(port):
    body = json.dumps({'model': 'student-8b', 'messages': [{'role':'user','content':'What is 2+3?'}],
                       'temperature': 0, 'max_tokens': 32}).encode()
    req = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % port,
                                 data=body, headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({}), guard.NoRedirect()).open(req, timeout=180) as r:
        value = json.load(r)
    if not value.get('choices') or not value['choices'][0].get('message', {}).get('content'):
        raise ValueError('虚构学生测试未通过')



class CapturedStore(continuation.SelfReviewFirstStore):
    """Claim at most one actual pending task through the normal durable store."""
    def __init__(self, path):
        super().__init__(path)
        self.claimed = None
    def claim(self, kinds):
        row = super().claim(kinds)
        self.claimed = row
        return row


class ExactGradeStore(continuation.SelfReviewFirstStore):
    """Claim only the grade created by the single BF16 test sample."""
    def __init__(self, path, target):
        super().__init__(path)
        self.target = target
    def claim(self, kinds):
        if list(kinds) != ['grade']:
            raise ValueError('unexpected scope')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT id,kind,payload FROM jobs WHERE id=? AND kind='grade' AND state='pending'",
                             (self.target,)).fetchone()
            if row:
                db.execute("UPDATE jobs SET state='started',updated=? WHERE id=?", (time.time(), row[0]))
            db.commit()
        return (row[0], row[1], json.loads(row[2])) if row else None


def state_and_result(db_path, job_id):
    with sqlite3.connect('file:' + str(db_path) + '?mode=ro', uri=True, timeout=10) as con:
        row = con.execute('SELECT state,result FROM jobs WHERE id=?', (job_id,)).fetchone()
    if not row:
        raise ValueError('试点任务记录缺失')
    return row[0], json.loads(row[1]) if row[1] else {}


def fallback_pilot(db, cfg, key):
    """No fresh review: test one existing pending student/grade/API, never a completed task."""
    continuation.install_gpt_adapter()
    store = CapturedStore(db)
    if app.run_one(store, cfg, None, ['student']):
        jid, _, payload = store.claimed
        state, _ = state_and_result(db, jid)
        if state != 'done':
            raise RuntimeError('单个学生试点未完成；已保留回执')
        grade_id = pipeline.job_id('grade', payload['sample_id'])
        grading = ExactGradeStore(db, grade_id)
        if not app.run_one(grading, cfg, key, ['grade']):
            raise RuntimeError('试点学生作答缺少待判分任务')
        state, result = state_and_result(db, grade_id)
        if state == 'done' or (state == 'unknown' and result.get('decision') == 'unknown'):
            print('已有学生任务的 BF16 单样本试点已落盘；判分状态：'+state, flush=True)
            return 'student_sample'
        raise RuntimeError('试点判分出现技术异常；已保留回执')
    store = CapturedStore(db)
    if app.run_one(store, cfg, key, ['grade','review','equivalence','generate']):
        jid = store.claimed[0]
        state, result = state_and_result(db, jid)
        if state in ('done', 'rejected') or (state == 'unknown' and result.get('decision') == 'unknown'):
            print('无待处理学生任务；已完成一个 API 任务试点。', flush=True)
            return 'api_task'
        raise RuntimeError('API 试点未完成；已保留回执')
    # There may only be delayed retry jobs or a fully drained queue. The
    # synthetic API and student tests have already passed; normal workers
    # preserve backoff and wait rather than generating any new source.
    print('当前没有可立即领取的试点任务；虚构链路通过，按原退避继续。', flush=True)
    return 'synthetic_only'


class RetryablePilot(Exception):
    pass


def preflight_agnes(cfg, key, stop, *, initial_delay=60):
    delay = initial_delay
    format_failures = 0
    while not stop.is_set():
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            passed = api_probe.probe(cfg, key, ('generate','review','equivalence','grade'), timeout=120)
        if passed:
            print('Agnes 虚构题探测通过。', flush=True)
            return True
        items = []
        for line in output.getvalue().splitlines():
            try:
                item=json.loads(line)
                if item.get('status') == 'failed': items.append(item)
            except (ValueError, TypeError, AttributeError):
                pass
        item = items[-1] if items else {}
        reason, category = item.get('reason'), item.get('category')
        temporary = (reason in continuation.TRANSIENT_ERRORS or
                     reason in ('http_401','http_402','http_403','http_408','http_429') or
                     (isinstance(reason,str) and len(reason)==8 and reason.startswith('http_5')) or
                     category in ('auth','congestion'))
        if not temporary:
            format_failures += 1
            if format_failures > continuation.FORMAT_RETRY_LIMIT:
                raise RuntimeError('Agnes 响应格式或配置持续异常，请检查后重启')
        print('Agnes 暂不可用（%s）；%d 秒后重试，当前不占学生 GPU。' %
              (category if category in ('auth','model','protocol','congestion','configuration','neutral') else '未知类别', delay),
              flush=True)
        if stop.wait(delay): return False
        delay = min(delay*2, 3600)
    return False

def run(args, stop=None):
    work = Path(args.work).resolve(strict=True)
    model = Path(args.model_dir).resolve(strict=True)
    key = Path(args.key_file).resolve(strict=True)
    if not (work/'IMPORT_READY').is_file():
        raise ValueError('导入未完成或缺少 IMPORT_READY')
    if not work.is_dir() or not model.is_dir() or not key.is_file() or not key.read_text().strip():
        raise ValueError('运行目录、模型或 Agnes 密钥不可用')
    if key.stat().st_mode & 0o077:
        raise ValueError('Agnes 密钥文件权限需为 600')
    # All children and their children must use the exact migration runtime.
    os.environ['PYTHONPATH'] = str(ROOT / 'runtime')
    verify_child_runtime(runtime_environment())
    db, config = work / 'working.sqlite', work / 'config.json'
    continuation.validate_working(['--db', str(db), '--config', str(config)])
    cfg = app.config(config)
    if (cfg['api_base'] != 'https://api.agnes-ai.cn/v1' or cfg['api_model'] != 'agnes-3.0-flash'
            or cfg['student_base'] != 'http://127.0.0.1:18761/v1' or cfg['student_model'] != 'student-8b'):
        raise ValueError('API 或学生配置不符合授权范围')
    pilot.assert_no_other_workers(db)
    lock_path = work / '.bf16-a100-supervisor.lock'
    lock = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | getattr(os,'O_NOFOLLOW',0), 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    children, logs = [], []
    stop = stop if stop is not None else threading.Event()
    def request_stop(*_): stop.set()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    logdir = work / 'bf16-logs'; logdir.mkdir(mode=0o700, exist_ok=True)
    def launch(command, name, env=None, new_session=False):
        f = (logdir/name).open('a', encoding='utf-8'); os.chmod(f.name, 0o600); logs.append(f)
        p = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT), start_new_session=new_session)
        children.append(p)
        return p
    service = worker = supervisor = None
    try:
        port_free(18761)
        # Test only invented problems before starting a GPU service. If quota,
        # credentials or response schema fail, release immediately and retain data.
        print('正在用虚构题检查 Agnes 额度、连接与响应格式。', flush=True)
        if not preflight_agnes(cfg, key.read_text().strip(), stop):
            return 0
        first = check_free(args.gpu)
        print('校验模型 9 个文件，可能需要数分钟。', flush=True)
        checksums = verify_model(model, work/'model-required-sha256.txt')
        check_bf16(args.gpu)
        second = check_free(args.gpu)
        if first['name'] != second['name'] or first['total'] != second['total']:
            raise ValueError('GPU 身份已变化')
        backend = write_backend(work, model, args.gpu, checksums)
        os.environ['BF16_STUDENT_MANIFEST'] = str(backend)
        # Bind once; legacy GPT and V100 metadata remain untouched.
        continuation.SelfReviewFirstStore(db)
        station = work/'bf16-model-station.json'
        station_value = {'environment': {'model': {'config_sha256': checksums[1]['config.json'],
                             'tokenizer_config_sha256': checksums[1]['tokenizer_config.json']}}}
        content = (json.dumps(station_value, sort_keys=True)+'\n').encode()
        if station.exists() and station.read_bytes() != content:
            raise ValueError('模型站点身份不一致')
        if not station.exists():
            fd = os.open(str(station), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'wb') as f: f.write(content)
        env = os.environ.copy(); env['CUDA_DEVICE_ORDER']='PCI_BUS_ID'; env['CUDA_VISIBLE_DEVICES']=str(args.gpu)
        env['OMP_NUM_THREADS']='1'; env['MKL_NUM_THREADS']='1'; env['OPENBLAS_NUM_THREADS']='1'
        statefile = logdir / ('service-' + uuid.uuid4().hex + '.json')
        service = launch([sys.executable, str(ROOT/'a100_service_child.py'), '--parent-pid', str(os.getpid()),
                          '--model', str(model), '--max-num-seqs', str(args.max_num_seqs),
                          '--state-file', str(statefile)], 'student-service.log', env, new_session=True)
        deadline = time.monotonic()+1200
        while not statefile.is_file():
            if stop.is_set() or service.poll() is not None: raise RuntimeError('学生服务未能启动')
            if time.monotonic() >= deadline: raise RuntimeError('学生服务启动超时')
            time.sleep(2)
        state=json.loads(statefile.read_text())
        if state.get('wrapper_pid') != service.pid or type(state.get('service_pid')) is not int:
            raise RuntimeError('学生服务身份无效')
        service_pid=state['service_pid']; service_stamp=state['service_start_ticks']
        while True:
            if stop.is_set() or service.poll() is not None: raise RuntimeError('学生服务未能启动')
            try:
                guard.validate_service(service_pid, model, 'student-8b', 18761, service_stamp)
                break
            except guard.GuardError:
                if time.monotonic() >= deadline: raise RuntimeError('学生服务就绪超时')
                time.sleep(3)
        synthetic_student(18761)
        print('BF16 学生虚构题通过，检查单来源试点。', flush=True)
        # This marker is distinct from the old V100 pilot; it prevents repeating
        # a completed BF16 pilot on later safe restarts.
        with sqlite3.connect(str(db), timeout=30) as con:
            row=con.execute("SELECT value FROM metadata WHERE key='bf16_agn_pilot_v1'").fetchone()
        if row is None:
            try:
                pilot_rc = pilot.pilot(db, config, key, station, model, service_pid, 5)
            except pilot.PilotError as exc:
                if str(exc) not in ('没有可试点的自生成审核任务', '试点候选均未通过；记录已保留'):
                    raise
                print('没有可用的完整新候选，检查已有待处理任务。', flush=True)
                pilot_kind = fallback_pilot(db, cfg, key.read_text().strip())
            else:
                if pilot_rc == 2:
                    raise RetryablePilot('transient')
                if pilot_rc == 3:
                    raise RetryablePilot('format')
                if pilot_rc != 0:
                    raise RuntimeError('单来源试点未通过，已有回执保留')
                pilot_kind = 'full_source'
            with sqlite3.connect(str(db), timeout=30) as con:
                con.execute("INSERT INTO metadata(key,value) VALUES('bf16_agn_pilot_v1',?)",
                            (encode({'backend_manifest_sha256':hash_file(backend), 'passed':True, 'kind':pilot_kind}),))
        else:
            prior=json.loads(row[0])
            if (prior.get('backend_manifest_sha256') != hash_file(backend) or prior.get('passed') is not True
                    or prior.get('kind') not in ('full_source','student_sample','api_task','synthetic_only')):
                raise ValueError('试点绑定不一致')
            pilot_kind = prior['kind']
        print('试点类型：%s；启动正式接续。' % pilot_kind, flush=True)
        worker = launch([sys.executable, '-m', 'stream_train.remote_student_worker', '--db', str(db),
                         '--config', str(config), '--workers', str(args.workers)], 'student-worker.log', os.environ.copy())
        time.sleep(2)
        if worker.poll() is not None: raise RuntimeError('学生消费者启动失败')
        supervisor = launch([sys.executable, '-m', 'stream_train.gpt_continuation', 'supervise', '--db', str(db),
                    '--config', str(config), '--key-file', str(key), '--adaptive-log', str(logdir/'api-window.log'),
                    '--max-concurrency', '5'], 'agnes-supervisor.log', os.environ.copy())
        time.sleep(2)
        if supervisor.poll() is not None: raise RuntimeError('Agnes 监督器启动失败')
        print('正式接续进行中，Agnes 并发上限 5。', flush=True)
        st = db.stat(); identity=(st.st_dev,st.st_ino); stable=None; fingerprint=None
        while not stop.wait(15):
            if service.poll() is not None or worker.poll() is not None or supervisor.poll() not in (None,0):
                raise RuntimeError('工作进程提前退出')
            counts, mark = guard.snapshot(db, identity, cfg['namespace'], cfg['student_model'], 18761)
            if counts['pending'] or counts['started'] or any(guard.metrics(18761)):
                stable=fingerprint=None
            elif stable is None or mark != fingerprint:
                stable, fingerprint = time.monotonic(), mark
            elif time.monotonic()-stable >= 120:
                print('待处理任务已完成，保留未决 %d，正在自动释放学生卡。' % counts['unknown'], flush=True)
                break
    finally:
        try:
            try:
                cleanup_processes(supervisor, worker, service)
            finally:
                if service is not None:
                    try:
                        remaining = gpu_info(args.gpu)['used']
                        if service.poll() is None:
                            print('学生服务进程尚未确认退出，请人工检查。', flush=True)
                        elif remaining > 256:
                            print('停止后目标卡仍有显存使用，请人工确认占用来源。', flush=True)
                        else:
                            print('学生服务已停止；目标卡显存已释放。', flush=True)
                    except (OSError, ValueError, subprocess.SubprocessError):
                        print('无法确认学生服务或 GPU 显存状态。', flush=True)
        finally:
            for f in logs: f.close()
            os.close(lock)
    return 0



SAFE_ERRORS = {
    '导入未完成或缺少 IMPORT_READY', '运行目录、模型或 Agnes 密钥不可用',
    'Agnes 密钥文件权限需为 600', 'API 或学生配置不符合授权范围',
    '模型校验清单过大', '模型校验清单无效', '模型校验清单文件不完整',
    '目标 GPU 不存在', '需要 A100 80GB', '所选 GPU 已被占用',
    '目标 GPU 或 torch 不支持原生 BF16', 'GPU 身份已变化',
    'BF16 后端身份与原运行不一致；不自动改绑', '模型站点身份不一致',
    '学生服务未能启动', '学生服务启动超时', '学生服务身份无效',
    '子进程运行代码目录不匹配',
    '学生服务就绪超时', '虚构学生测试未通过', '单来源试点未通过，已有回执保留',
    '试点绑定不一致', '学生消费者启动失败', 'Agnes 监督器启动失败',
    '工作进程提前退出', '学生消费者未能安全排空', '学生服务进程组身份变化',
    'Agnes 响应格式或配置持续异常，请检查后重启',
    '单个学生试点未完成；已保留回执', '试点学生作答缺少待判分任务',
    '试点判分出现技术异常；已保留回执', 'API 试点未完成；已保留回执',
}


def safe_error(exc):
    message = str(exc)
    if message in SAFE_ERRORS:
        return message
    prefix = '模型文件校验不通过: '
    if message.startswith(prefix) and message[len(prefix):] in EXPECTED_NAMES:
        return message
    if isinstance(exc, FileNotFoundError):
        return '所需文件或程序不存在，请检查队列、模型、密钥及 Python 环境'
    if isinstance(exc, PermissionError):
        return '文件访问被拒绝，请检查目录及密钥权限'
    if isinstance(exc, subprocess.SubprocessError):
        return 'GPU 或 Python 子进程检查失败，请核对环境和后台日志'
    return type(exc).__name__ + '（请查看相应后台日志）'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', required=True)
    p.add_argument('--work', required=True); p.add_argument('--model-dir', required=True)
    p.add_argument('--key-file', required=True); p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--workers', type=int, default=32); p.add_argument('--max-num-seqs', type=int, default=32)
    args=p.parse_args()
    if args.gpu < 0 or not 1 <= args.workers <= 64 or not 1 <= args.max_num_seqs <= 64:
        p.error('GPU 或并发参数无效')
    os.umask(0o077)
    delay=60
    format_failures=0
    stop=threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        try:
            return run(args, stop)
        except RetryablePilot as exc:
            if str(exc) == 'format':
                format_failures += 1
                if format_failures > continuation.FORMAT_RETRY_LIMIT:
                    print('试点格式异常超过重试上限，记录已保留。', file=sys.stderr, flush=True)
                    return 1
            print('试点遇临时故障，已释放学生服务；%d 秒后重试。' % delay, flush=True)
            if stop.wait(delay): return 0
            delay=min(delay*2,3600)
        except Exception as exc:
            print('启动或运行停止：%s；已写入结果和历史记录保留。' % safe_error(exc), file=sys.stderr, flush=True)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
