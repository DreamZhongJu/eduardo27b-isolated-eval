#!/usr/bin/env python3
"""Own exactly one service session; stop it when its supervising parent dies."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent-pid', type=int, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--max-num-seqs', type=int, required=True)
    p.add_argument('--state-file', required=True)
    a=p.parse_args()
    if (a.parent_pid <= 1 or not Path(a.model).is_absolute() or not 1 <= a.max_num_seqs <= 64
            or os.getpgrp() != os.getpid() or os.getsid(0) != os.getpid()):
        raise ValueError('invalid owned session')
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,int(signal.SIGTERM),0,0,0)!=0 or os.getppid()!=a.parent_pid:
        raise RuntimeError('parent death signal unavailable')
    cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',a.model,
         '--served-model-name','student-8b','--host','127.0.0.1','--port','18761',
         '--dtype','bfloat16','--tensor-parallel-size','1','--max-model-len','8192',
         '--gpu-memory-utilization','0.85','--max-num-seqs',str(a.max_num_seqs),
         '--enforce-eager','--disable-log-requests']
    child=None
    try:
        child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL)
        stamp=int((Path('/proc')/str(child.pid)/'stat').read_text().rsplit(')',1)[1].split()[19])
        state={'wrapper_pid':os.getpid(),'service_pid':child.pid,'service_start_ticks':stamp}
        dest=Path(a.state_file); tmp=dest.with_name(dest.name+'.tmp')
        fd=os.open(str(tmp),os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
        with os.fdopen(fd,'w') as f: json.dump(state,f); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,dest)
        while not stopping:
            try:
                state=(Path('/proc')/str(child.pid)/'stat').read_text().rsplit(')',1)[1].split()[0]
            except FileNotFoundError:
                break
            if state=='Z' or os.getppid()!=a.parent_pid:break
            time.sleep(1)
    finally:
        if child is not None:
            # This process itself pins and leads this private process group.
            os.killpg(os.getpgrp(),signal.SIGTERM)
            time.sleep(3)
            os.killpg(os.getpgrp(),signal.SIGKILL)
    return 0


if __name__=='__main__':raise SystemExit(main())
