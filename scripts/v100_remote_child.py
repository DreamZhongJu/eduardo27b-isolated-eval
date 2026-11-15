#!/usr/bin/env python3
"""Own one vLLM process group; release it if its launcher disappears."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PYTHON = '/data/bzhang/envs/math-transfer-vllm066-cu04/venv/bin/python'
MODEL = '/data/bzhang/models/Meta-Llama-3.1-8B-Instruct'


def proc_start(pid):
    return int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[19])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parent-pid', type=int, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--state-file', required=True)
    args = p.parse_args()
    if args.model != MODEL or (args.gpu, args.port) not in ((1, 18861), (6, 18862)):
        raise RuntimeError('unexpected model or GPU')
    if os.getpgrp() != os.getpid() or os.getsid(0) != os.getpid():
        raise RuntimeError('child must lead its own session and process group')
    stopping = False
    def stop(*unused):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, int(signal.SIGTERM), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG')
    if os.getppid() != args.parent_pid:
        raise RuntimeError('launcher already exited')
    command = [PYTHON, '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL,
               '--served-model-name', 'student-8b', '--host', '127.0.0.1', '--port', str(args.port),
               '--dtype', 'float16', '--tensor-parallel-size', '1', '--max-model-len', '8192',
               '--gpu-memory-utilization', '0.90', '--max-num-seqs', '16', '--enforce-eager',
               '--disable-log-requests']
    child = None
    try:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        state = {'wrapper_pid': os.getpid(), 'pid': child.pid, 'start_ticks': proc_start(child.pid),
                 'uid': os.getuid(), 'model_path': MODEL, 'port': args.port, 'gpu_index': args.gpu}
        path = Path(args.state_file)
        temp = path.with_name(path.name + '.tmp')
        temp.write_text(json.dumps(state)); os.chmod(temp, 0o600); os.replace(temp, path)
        while not stopping:
            # Leave the direct child unreaped until its whole session is stopped.
            try:
                status = (Path('/proc') / str(child.pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
            except FileNotFoundError:
                break
            if status == 'Z' or os.getppid() != args.parent_pid:
                break
            time.sleep(1)
    finally:
        if child is not None:
            # We verified above that this wrapper alone leads its own session.
            os.killpg(os.getpgrp(), signal.SIGTERM)
            time.sleep(3)
            os.killpg(os.getpgrp(), signal.SIGKILL)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
