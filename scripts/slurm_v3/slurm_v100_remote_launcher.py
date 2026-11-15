#!/usr/bin/env python3
"""Run two task-owned V100 student services and release them on lost heartbeat."""
import argparse
import ctypes
import fcntl
import hashlib
import hmac
import http.server
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

ROOT = Path('/public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3')
MODEL = '/public/home/gdzhou/bzhang/math-transfer/models/Meta-Llama-3.1-8B-Instruct'
PYTHON = '/public/home/gdzhou/bzhang/math-transfer/envs/math-transfer-vllm066/bin/python'
LIB = '/public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3/empty-lib'
RESERVE = ROOT / 'reserve_v100.py'
CONTROL = ROOT / 'control.token'
MANIFEST = ROOT / 'model-required-sha256.txt'
EXPECTED_MANIFEST = '4c2cb6d149e1b315caeb72004e928dc7bd71862132bb3aa402c33ea2e2032b2a'
CHILD = ROOT / 'v100_remote_child.py'
SERVICES = ((1, 18861), (6, 18862))
RUN_NONCE = Path('/public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3/run-nonce.txt')


def slurm_run_identity(environ, nonce_path):
    job_id = environ.get('SLURM_JOB_ID', '')
    if not re.fullmatch(r'[0-9]+', job_id):
        raise RuntimeError('missing Slurm job identity')
    fd = os.open(nonce_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(fd, 'rb') as stream:
        st = os.fstat(stream.fileno())
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid()
                or stat.S_IMODE(st.st_mode) != 0o600):
            raise RuntimeError('unsafe run nonce file')
        nonce = stream.read(129).decode('ascii').strip()
    if not re.fullmatch(r'[0-9a-f]{64}', nonce):
        raise RuntimeError('invalid run nonce')
    return job_id, nonce


def proc_identity(pid):
    p = Path('/proc') / str(pid)
    raw = (p / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'uid': p.stat().st_uid, 'state': raw[0], 'start_ticks': int(raw[19]),
            'args': (p / 'cmdline').read_bytes().split(b'\0')}


def matches_child(identity, item):
    """Accept only our unreaped child; live children must retain model/port argv."""
    if identity['uid'] != item['uid'] or (item['start_ticks'] is not None
            and identity['start_ticks'] != item['start_ticks']):
        return False
    if identity['state'] == 'Z':
        # An unreaped direct child pins its PID, even though Linux clears argv.
        return True
    args = identity['args']
    pairs = ((b'--model', os.fsencode(item['model_path'])),
             (b'--port', str(item['port']).encode()))
    return all(any(args[i:i+2] == [flag, value] for i in range(len(args)-1))
               for flag, value in pairs)


def gpu_snapshot():
    def query(fields):
        return subprocess.check_output(['nvidia-smi', '--query-'+fields[0]+'='+fields[1],
                '--format=csv,noheader,nounits'], text=True, timeout=15)
    cards = {}
    for line in query(('gpu', 'index,uuid,memory.used')).splitlines():
        index, uuid, used = (x.strip() for x in line.split(','))
        cards[uuid] = {'index': int(index), 'used': int(used), 'apps': []}
    for line in query(('compute-apps', 'pid,gpu_uuid,used_gpu_memory')).splitlines():
        if not line.strip():
            continue
        pid, uuid, used = (x.strip() for x in line.split(','))
        if uuid not in cards or not pid.isdigit() or not used.isdigit():
            raise RuntimeError('GPU process accounting unavailable')
        cards[uuid]['apps'].append((int(pid), int(used)))
    return {v['index']: v for v in cards.values()}


def verify_cards(cards, allowed):
    for index, _ in SERVICES:
        card = cards[index]
        if card['used'] - sum(m for _, m in card['apps']) > 512:
            raise RuntimeError('GPU memory cannot be attributed')
        if any(pid not in allowed for pid, _ in card['apps']):
            raise RuntimeError('GPU used by another process')


def release_reservation():
    path = ROOT / 'reserve.pid'
    pid = int(path.read_text().strip())
    try:
        identity = proc_identity(pid)
    except FileNotFoundError:
        verify_cards(gpu_snapshot(), set())
        return
    if identity['uid'] != os.getuid() or os.fsencode(str(RESERVE)) not in identity['args']:
        raise RuntimeError('reservation identity mismatch')
    verify_cards(gpu_snapshot(), {pid})
    expected = identity['start_ticks']
    # Kernel 3.10 has no pidfd.  Attach first: while the tracee is stopped,
    # recheck its identity, then atomically detach while delivering SIGTERM.
    # A recycled PID can therefore never be signalled after the identity check.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.ptrace.restype = ctypes.c_long
    if libc.ptrace(16, pid, None, None) != 0:  # PTRACE_ATTACH
        raise RuntimeError('cannot safely attach to reservation')
    attached = True
    try:
        deadline = time.monotonic() + 10
        waited, status = 0, 0
        while time.monotonic() < deadline:
            waited, status = os.waitpid(pid, os.WNOHANG)
            if waited:
                break
            time.sleep(.05)
        if waited != pid or not os.WIFSTOPPED(status):
            raise RuntimeError('reservation did not stop under ptrace')
        current = proc_identity(pid)
        if (current['uid'] != os.getuid() or current['start_ticks'] != expected
                or os.fsencode(str(RESERVE)) not in current['args']):
            raise RuntimeError('reservation identity changed')
        verify_cards(gpu_snapshot(), {pid})
        if libc.ptrace(17, pid, None, signal.SIGTERM) != 0:  # PTRACE_DETACH
            raise RuntimeError('cannot safely release reservation')
        attached = False
    finally:
        if attached:
            libc.ptrace(17, pid, None, 0)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        cards = gpu_snapshot()
        try:
            verify_cards(cards, set())
            if all(cards[index]['used'] <= 256 for index, _ in SERVICES):
                return
        except RuntimeError:
            pass
        time.sleep(1)
    raise RuntimeError('reservation did not release GPU')


def backend_ready(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open('http://127.0.0.1:%d/v1/models' % port, timeout=2) as response:
            data = json.load(response)
        return any(x.get('id') == 'student-8b' for x in data.get('data', []))
    except (OSError, ValueError):
        return False


def own_gpu_pids(services):
    allowed = set()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            pid = int(p.name)
            if os.getsid(pid) in {x['wrapper_pid'] for x in services}:
                allowed.add(pid)
        except (OSError, ValueError):
            continue
    return allowed


def own_listener(port, session_id):
    """Check the loopback listener is held by a process in our session."""
    needle = '0100007F:%04X' % port
    inodes = set()
    for line in Path('/proc/net/tcp').read_text().splitlines()[1:]:
        fields = line.split()
        if len(fields) > 9 and fields[1] == needle and fields[3] == '0A':
            inodes.add(fields[9])
    if not inodes:
        return False
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            if os.getsid(int(p.name)) != session_id:
                continue
            for fd in (p / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if any(target == 'socket:[%s]' % inode for inode in inodes):
                    return True
        except (OSError, ValueError):
            continue
    return False


def start_owned(command, child_env, log, children, gpu, port):
    """Register a direct child before any further operation can fail."""
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, env=child_env, start_new_session=True)
    item = {'pid': child.pid, 'start_ticks': None, 'uid': os.getuid(),
            'model_path': MODEL, 'port': port, 'gpu_index': gpu}
    children.append((child, item))
    ident = proc_identity(child.pid)
    item['start_ticks'] = ident['start_ticks']
    if ident['uid'] != item['uid']:
        raise RuntimeError('child UID mismatch')
    return child


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true', required=True)
    args = parser.parse_args()
    slurm_job_id, run_nonce = slurm_run_identity(os.environ, RUN_NONCE)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (ROOT / 'launcher.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    st = CONTROL.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise RuntimeError('unsafe control token file')
    token = CONTROL.read_text().strip()
    if (len(token) < 32 or not Path(PYTHON).is_file() or not CHILD.is_file()
            or not Path(MODEL, 'config.json').is_file() or not MANIFEST.is_file()):
        raise RuntimeError('required configuration unavailable')
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if manifest_hash != EXPECTED_MANIFEST:
        raise RuntimeError('model checksum manifest mismatch')
    subprocess.run(['sha256sum', '-c', '--quiet', str(MANIFEST)], cwd=MODEL,
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600)
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = LIB + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    version = subprocess.check_output([PYTHON, '-c', 'import vllm;print(vllm.__version__)'],
                                      env=env, text=True, timeout=600).strip().splitlines()[-1]
    hashes = {}
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
        hashes[name] = hashlib.sha256(Path(MODEL, name).read_bytes()).hexdigest()
    shared = {'schema': 'remote-student-health-v1', 'ready': False,
              'slurm_job_id': slurm_job_id, 'run_nonce': run_nonce,
              'hostname': os.uname().nodename, 'services': [], 'vllm_version': version,
              'model_path': MODEL, 'model_config_sha256': hashes,
              'weights_sha256_manifest': manifest_hash,
              'sample_max_tokens': 4096, 'dtype': 'float16'}
    stop = threading.Event()
    state = {'first': False, 'last': time.monotonic()}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def allowed(self):
            return hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token)
        def do_GET(self):
            if not self.allowed() or self.path != '/health':
                self.send_error(403); return
            body = json.dumps(shared, ensure_ascii=True).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            if not self.allowed() or self.path not in ('/heartbeat', '/stop'):
                self.send_error(403); return
            if self.headers.get('Content-Length', '0') != '0':
                self.send_error(400); return
            if self.path == '/heartbeat':
                state['first'] = True; state['last'] = time.monotonic()
            else:
                stop.set()
            self.send_response(204); self.end_headers()

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True

    server = Server(('127.0.0.1', 18860), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    children = []
    logs = []
    leases = {}
    try:
        for _, port in SERVICES:
            lease = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            lease.bind(('127.0.0.1', port))
            leases[port] = lease
        release_reservation()
        for gpu, port in SERVICES:
            cards = gpu_snapshot()
            verify_cards(cards, own_gpu_pids(shared['services']))
            if cards[gpu]['used'] > 256:
                raise RuntimeError('target GPU no longer free')
            child_env = dict(env, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu),
                             PYTHONUNBUFFERED='1')
            log = (ROOT / ('student-%d.log' % gpu)).open('a', encoding='utf-8')
            os.chmod(log.name, 0o600); logs.append(log)
            state_file = ROOT / ('service-%s-%d.json' % (uuid.uuid4().hex, gpu))
            command = [sys.executable, str(CHILD), '--parent-pid', str(os.getpid()),
                       '--model', MODEL, '--port', str(port), '--gpu', str(gpu),
                       '--state-file', str(state_file)]
            leases.pop(port).close()
            child = start_owned(command, child_env, log, children, gpu, port)
            deadline = time.monotonic() + 30
            while not state_file.is_file() and time.monotonic() < deadline:
                if proc_identity(child.pid)['state'] == 'Z':
                    raise RuntimeError('student wrapper exited')
                time.sleep(.2)
            service = json.loads(state_file.read_text())
            actual = proc_identity(service['pid'])
            if (service['wrapper_pid'] != child.pid or service['uid'] != os.getuid()
                    or service['port'] != port or service['gpu_index'] != gpu
                    or service['model_path'] != MODEL or actual['state'] == 'Z'
                    or not matches_child(actual, service)
                    or os.getsid(service['pid']) != child.pid):
                raise RuntimeError('student service identity mismatch')
            shared['services'].append(service)
            print('student service starting gpu=%d port=%d pid=%d' % (gpu, port, child.pid), flush=True)
        started = time.monotonic()
        while not stop.wait(3):
            if time.monotonic() - (state['last'] if state['first'] else started) > (120 if state['first'] else 600):
                print('heartbeat expired; stopping task services', flush=True); break
            for child, item in children:
                ident = proc_identity(child.pid)
                if ident['state'] == 'Z' or ident['start_ticks'] != item['start_ticks']:
                    raise RuntimeError('student service exited')
            verify_cards(gpu_snapshot(), own_gpu_pids(shared['services']))
            ready = True
            for service in shared['services']:
                if backend_ready(service['port']):
                    if not own_listener(service['port'], service['wrapper_pid']):
                        raise RuntimeError('student listener is not ours')
                else:
                    ready = False
            shared['ready'] = ready and len(shared['services']) == len(SERVICES)
        shared['ready'] = False
    finally:
        for lease in leases.values():
            lease.close()
        for child, item in children:
            try:
                ident = proc_identity(child.pid)
                if matches_child(ident, item):
                    os.killpg(child.pid, signal.SIGTERM)
            except (OSError, ValueError):
                pass
        time.sleep(3)
        for child, item in children:
            try:
                ident = proc_identity(child.pid)
                if matches_child(ident, item):
                    os.killpg(child.pid, signal.SIGKILL)
            except (OSError, ValueError):
                pass
        for child, _ in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print('student process did not exit', flush=True)
        server.shutdown(); server.server_close()
        for log in logs:
            log.close()
        lock.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
