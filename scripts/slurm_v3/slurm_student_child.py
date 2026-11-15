#!/usr/bin/env python3
"""Own one Slurm-allocated student service and stop with its launcher."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import time

PYTHON='/public/home/gdzhou/bzhang/math-transfer/envs/math-transfer-vllm066/bin/python'
MODEL='/public/home/gdzhou/bzhang/math-transfer/models/Meta-Llama-3.1-8B-Instruct'


def start_ticks(pid):
    return int((Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent-pid',required=True,type=int);p.add_argument('--model',required=True)
    p.add_argument('--port',required=True,type=int);p.add_argument('--gpu',required=True,type=int)
    p.add_argument('--state-file',required=True)
    a=p.parse_args()
    pairs=os.environ.get('TASK_SLURM_GPU_PAIRS','').split(',')
    if (not os.environ.get('SLURM_JOB_ID','').isdigit() or a.model!=MODEL
            or '%d:%d'%(a.gpu,a.port) not in pairs or len(pairs)!=2
            or os.getpgrp()!=os.getpid() or os.getsid(0)!=os.getpid()):
        raise RuntimeError('invalid Slurm service identity')
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,int(signal.SIGTERM),0,0,0)!=0:
        raise OSError(ctypes.get_errno(),'PR_SET_PDEATHSIG')
    if os.getppid()!=a.parent_pid:
        raise RuntimeError('launcher exited')
    command=[PYTHON,'-m','vllm.entrypoints.openai.api_server','--model',MODEL,
             '--served-model-name','student-8b','--host','127.0.0.1','--port',str(a.port),
             '--dtype','float16','--tensor-parallel-size','1','--max-model-len','8192',
             '--gpu-memory-utilization','0.90','--max-num-seqs','16','--enforce-eager',
             '--disable-log-requests']
    child=None
    try:
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL)
        state={'wrapper_pid':os.getpid(),'pid':child.pid,'start_ticks':start_ticks(child.pid),
               'uid':os.getuid(),'model_path':MODEL,'port':a.port,'gpu_index':a.gpu}
        path=Path(a.state_file);tmp=path.with_name(path.name+'.tmp')
        tmp.write_text(json.dumps(state));os.chmod(tmp,0o600);os.replace(tmp,path)
        while not stopping:
            try:status=(Path('/proc')/str(child.pid)/'stat').read_text().rsplit(')',1)[1].split()[0]
            except FileNotFoundError:break
            if status=='Z' or os.getppid()!=a.parent_pid:break
            time.sleep(1)
    finally:
        if child is not None:
            # The wrapper is the verified session leader, and only its own
            # vLLM descendants share this process group.
            os.killpg(os.getpgrp(),signal.SIGTERM)
            time.sleep(3)
            os.killpg(os.getpgrp(),signal.SIGKILL)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
