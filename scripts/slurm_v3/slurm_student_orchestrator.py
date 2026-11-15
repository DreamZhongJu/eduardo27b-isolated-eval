#!/usr/bin/env python3
"""Own the reverse SSH tunnel and the task-owned Slurm student launcher."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path('/public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3')
PYTHON='/public/home/gdzhou/bzhang/math-transfer/envs/math-transfer-vllm066/bin/python'


def stop_child(process):
    if process is None or process.poll() is not None:return
    # The child has not been reaped; its PID cannot be reused here.
    try:process.terminate()
    except ProcessLookupError:
        process.wait()
        return
    try:process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        if process.poll() is None:
            try:process.kill()
            except ProcessLookupError:pass
        process.wait(timeout=10)


def main():
    if sys.argv[1:]!=['--run'] or not os.environ.get('SLURM_JOB_ID','').isdigit():
        raise RuntimeError('explicit Slurm run required')
    root=ROOT/('job-'+os.environ['SLURM_JOB_ID'])
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    log=(root/'reverse-tunnel.log').open('a',encoding='utf-8');os.chmod(log.name,0o600)
    tunnel=service=None
    def interrupted(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        command=['ssh','-N','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
            '-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',
            '-R','127.0.0.1:28860:127.0.0.1:18860',
            '-R','127.0.0.1:28861:127.0.0.1:18861',
            '-R','127.0.0.1:28862:127.0.0.1:18862','admin']
        tunnel=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        service=subprocess.Popen([PYTHON,str(ROOT/'slurm_student_services.py'),'--run'],stdin=subprocess.DEVNULL)
        while True:
            if tunnel.poll() is not None or service.poll() is not None:
                print('Task-owned tunnel or student launcher exited; stopping both.',flush=True)
                return 1
            time.sleep(2)
    except KeyboardInterrupt:
        return 1
    finally:
        try:stop_child(service)
        finally:
            stop_child(tunnel);log.close()


if __name__=='__main__':
    raise SystemExit(main())
