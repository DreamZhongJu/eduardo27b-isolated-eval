#!/usr/bin/env python3
"""Adapt the existing task-owned V100 launcher to exactly two Slurm GPUs.

The launcher, child helper, control token and checked weight manifest must be
present under ROOT. No model or GPU work occurs on import.
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import urllib.error
import urllib.request

BASE = Path('/public/home/gdzhou/bzhang/cu04-v100-student-20261115-v3')
PYTHON = '/public/home/gdzhou/bzhang/math-transfer/envs/math-transfer-vllm066/bin/python'
MODEL = '/public/home/gdzhou/bzhang/math-transfer/models/Meta-Llama-3.1-8B-Instruct'


def allocated(environ):
    job=environ.get('SLURM_JOB_ID','')
    if not re.fullmatch(r'[0-9]+',job):
        raise RuntimeError('an allocated Slurm job is required')
    visible=environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if (len(visible)!=2 or any(not re.fullmatch(r'[0-9]+',x) for x in visible)
            or len(set(visible))!=2):
        raise RuntimeError('two unambiguous Slurm GPU identities are required')
    # These indices are explicitly scoped to the Slurm job's device namespace;
    # do not claim that they are host-global physical GPU indices.
    return job,sorted((int(token),token) for token in visible)


def verify_device_namespace(devices, output):
    cards={}
    for line in output.splitlines():
        fields=[x.strip() for x in line.split(',')]
        if len(fields)!=2 or not fields[0].isdigit() or not fields[1].startswith('GPU-'):
            raise RuntimeError('unrecognised Slurm device listing')
        index=int(fields[0])
        if index in cards:raise RuntimeError('duplicate GPU index')
        cards[index]=fields[1]
    if set(cards)!={gpu for gpu,_ in devices} or len(set(cards.values()))!=2:
        raise RuntimeError('nvidia-smi must expose exactly the two allocated devices')
    return cards


def read_control_token(path):
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077:
        raise RuntimeError('unsafe task control token')
    token=path.read_text().strip()
    if len(token)<32 or '\n' in token or '\r' in token:
        raise RuntimeError('invalid task control token')
    return token


def backend_ready(port,token):
    request=urllib.request.Request('http://127.0.0.1:%d/v1/models'%port,
        headers={'Authorization':'Bearer '+token})
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request,timeout=2) as response:
            value=json.load(response)
        return any(x.get('id')=='student-8b' for x in value.get('data',[]))
    except (OSError,ValueError,TypeError,urllib.error.URLError):
        return False


def main():
    if sys.argv[1:] != ['--run']:
        raise RuntimeError('explicit --run required')
    job,devices=allocated(os.environ)
    launcher_path=BASE/'slurm_v100_remote_launcher.py'
    spec=importlib.util.spec_from_file_location('v100_remote_launcher',launcher_path)
    if spec is None or spec.loader is None:
        raise RuntimeError('task-owned launcher unavailable')
    launcher=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    out=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid',
        '--format=csv,noheader,nounits'],text=True,timeout=15)
    identifiers=verify_device_namespace(devices,out)
    launcher.ROOT=BASE/('job-'+job)
    launcher.ROOT.mkdir(mode=0o700,parents=True,exist_ok=True)
    receipt=launcher.ROOT/'slurm-allocation.json'
    if receipt.exists():raise RuntimeError('Slurm allocation receipt already exists')
    receipt.write_text(json.dumps({'job_id':job,'hostname':socket.gethostname(),
        'indices_scope':'slurm-visible','devices':[{'index':i,'uuid':identifiers[i]}
                                                    for i,_ in devices]})+'\n')
    os.chmod(receipt,0o600)
    launcher.MODEL=MODEL
    launcher.PYTHON=PYTHON
    # The Python wrapper supplies its private loader; do not replace system libs.
    launcher.LIB=str(BASE/'empty-lib')
    launcher.CONTROL=BASE/'control.token'
    launcher.MANIFEST=BASE/'model-required-sha256.txt'
    launcher.CHILD=BASE/'slurm_student_child.py'
    token=read_control_token(launcher.CONTROL)
    launcher.backend_ready=lambda port:backend_ready(port,token)
    launcher.SERVICES=tuple((gpu,port) for (gpu,_),port in zip(devices,(18861,18862)))
    tokens=dict(devices)
    original_start=launcher.start_owned
    def start_owned(command, child_env, log, children, gpu, port):
        # Preserve Slurm's exact device token; never assume a physical ordinal
        # is the CUDA-visible ordinal inside an allocated device cgroup.
        env=dict(child_env,CUDA_VISIBLE_DEVICES=tokens[gpu],VLLM_API_KEY=token)
        command=list(command);command[0]=PYTHON
        return original_start(command,env,log,children,gpu,port)
    launcher.start_owned=start_owned
    def no_reservation():
        cards=launcher.gpu_snapshot()
        launcher.verify_cards(cards,set())
        if any(cards[gpu]['used']>256 for gpu,_ in launcher.SERVICES):
            raise RuntimeError('allocated GPUs are not empty')
    launcher.release_reservation=no_reservation
    # Inform the child helper of the allowed physical-to-port mapping.
    os.environ['TASK_SLURM_GPU_PAIRS']=','.join('%d:%d'%x for x in launcher.SERVICES)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    sys.argv=[str(launcher_path),'--run']
    return launcher.main()


if __name__=='__main__':
    raise SystemExit(main())
