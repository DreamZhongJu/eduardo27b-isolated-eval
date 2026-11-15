"""Wait for one unoccupied GPU, run one scoped pilot, then resume the queue.

No subprocess is started by importing this module. Launch only with --run.
"""
import argparse
import csv
import fcntl
import io
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from stream_train import __main__ as app
from stream_train import auto_stop_student as guard
from stream_train import gpt_auto_stop_student as auto
from stream_train import gpt_continuation as continuation
from stream_train import gpt_scoped_pilot as pilot
from stream_train import api_retry_supervisor as retry

MODEL='/data/m20265227048/models/Meta-Llama-3.1-8B-Instruct'
LOCK_DIR=Path('/data/m20265227048/artifacts/three-change-gpu-locks')


class TransientPilotFailure(Exception):
    """The pilot hit a temporary API error; release the GPU before waiting."""
    pass


class FormatPilotFailure(Exception):
    """A synthetic probe or scoped candidate received an unusable response."""
    pass


def gpu_snapshot():
    def query(*args):
        return subprocess.run(['nvidia-smi',*args,'--format=csv,noheader,nounits'],
                              check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=20).stdout
    cards={}
    for row in csv.reader(io.StringIO(query('--query-gpu=index,uuid,memory.used,utilization.gpu'))):
        if len(row)!=4: raise ValueError('invalid GPU snapshot')
        index,uuid,used,util=(x.strip() for x in row)
        if not index.isdigit() or not uuid.startswith('GPU-'): raise ValueError('invalid GPU identity')
        cards[uuid]={'index':int(index),'used':int(used),'util':int(util),'pids':set(),'accounted':0}
    for row in csv.reader(io.StringIO(query('--query-compute-apps=pid,gpu_uuid,used_gpu_memory'))):
        if not row: continue
        if len(row)!=3: raise ValueError('invalid process snapshot')
        pid,uuid,mem=(x.strip() for x in row)
        if uuid not in cards or not pid.isdigit() or not mem.isdigit(): raise ValueError('unmapped process')
        cards[uuid]['pids'].add(int(pid))
        cards[uuid]['accounted']+=int(mem)
    if not cards: raise ValueError('no GPUs visible')
    return cards


def free(card):
    # Utilisation alone does not establish ownership or available memory.
    return card['used'] <= 256 and card['util'] <= 5 and not card['pids']


def acquire_gpu(interval):
    LOCK_DIR.mkdir(mode=0o700,parents=True,exist_ok=True)
    while True:
        try:
            first=gpu_snapshot()
            for uuid,card in sorted(first.items(),key=lambda x:x[1]['index']):
                if not free(card): continue
                lock=(LOCK_DIR/(uuid+'.lock')).open('a+')
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close(); continue
                try:
                    time.sleep(5)
                    second=gpu_snapshot().get(uuid)
                    if second and second['index']==card['index'] and free(second):
                        return uuid,second['index'],lock
                except BaseException:
                    lock.close();raise
                lock.close()
        except (OSError,ValueError,subprocess.SubprocessError):
            print('显卡状态暂不可安全核验，继续等待。',flush=True)
        time.sleep(interval)


def port_free(port):
    with socket.socket() as s:
        s.bind(('127.0.0.1',port))


def start(args,log,env=None):
    return subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env)


def terminate(proc):
    if proc is None or proc.poll() is not None:return
    proc.terminate()
    try: proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        # Target only our directly spawned child, never unrelated processes.
        proc.kill();proc.wait(timeout=10)


def process_tree(pid):
    # A vLLM child can hold the CUDA context; treat only descendants as ours.
    parents={}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit(): continue
        try:
            tail=(path/'stat').read_text().rsplit(')',1)[1].split()
            parents[int(path.name)]=int(tail[1])
        except (OSError,ValueError,IndexError):
            continue
    ours={pid}
    changed=True
    while changed:
        changed=False
        for child,parent in parents.items():
            if parent in ours and child not in ours:
                ours.add(child);changed=True
    return ours


def ensure_owned_gpu(proc,uuid):
    cards=gpu_snapshot()
    card=cards.get(uuid)
    own=process_tree(proc.pid)
    if (card is None or card['pids']-own or card['used']-card['accounted'] > 512
            or any(other['pids'] & own for key,other in cards.items() if key!=uuid)):
        raise RuntimeError('GPU ownership or device mapping mismatch')


def stop_supervisor(proc):
    if proc is None or proc.poll() is not None:
        return
    # The supervisor drains its producer on SIGTERM. Do not kill an in-flight
    # request; a slow provider may require an extended wait.
    proc.terminate()
    while proc.poll() is None:
        try: proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            print('等待 API 在途请求安全落盘。',flush=True)


def hold_quiescent_api_lock():
    # If the supervisor died unexpectedly its detached producer can continue.
    # Keep the student service available until all account API work has left
    # the original lock; holding the lock prevents a new producer during cleanup.
    while True:
        try:
            return retry.acquire_lock(retry.api_lock_path())
        except (BlockingIOError,OSError,ValueError):
            print('等待 API 生产者退出并释放锁。',flush=True)
            time.sleep(30)


def run_pilot(command,log):
    proc=start(command,log)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        # Do not strand a claimed candidate on user-requested shutdown. Wait
        # for this single scoped attempt to finish and write its receipts.
        oldterm=signal.signal(signal.SIGTERM,signal.SIG_IGN)
        oldint=signal.signal(signal.SIGINT,signal.SIG_IGN)
        try:
            print('等待单题试点完成并落盘后退出。',flush=True)
            proc.wait()
        finally:
            signal.signal(signal.SIGTERM,oldterm)
            signal.signal(signal.SIGINT,oldint)
        raise


def service_ready(proc,port,model,uuid,timeout=300):
    deadline=time.monotonic()+timeout
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic()<deadline:
        if proc.poll() is not None: raise RuntimeError('student service exited')
        ensure_owned_gpu(proc,uuid)
        try:
            with opener.open('http://127.0.0.1:%d/v1/models'%port,timeout=3) as r:
                import json
                if any(x.get('id')==model for x in json.load(r).get('data',[])):return
        except (OSError,ValueError): pass
        time.sleep(2)
    raise RuntimeError('student service startup timeout')


def _run(args):
    db=Path(args.work,'working.sqlite').resolve();cfgpath=Path(args.work,'config.json').resolve()
    continuation.validate_working(['--db',str(db),'--config',str(cfgpath)])
    cfg=app.config(cfgpath)
    pilot.verify_manifest(args.station_manifest,args.model_dir)
    pilot.assert_no_other_workers(db)
    if cfg['student_base']!='http://127.0.0.1:18761/v1' or cfg['student_model']!='student-8b':
        raise RuntimeError('student endpoint mismatch')
    # Fail before taking a GPU if safe process handles are unavailable.
    fd=auto.open_pidfd(os.getpid());os.close(fd)
    port_free(18761)
    uuid,index,lock=acquire_gpu(args.poll_seconds)
    service=student=supervisor=stopper=None
    logdir=Path(args.work,'background-logs');logdir.mkdir(mode=0o700,exist_ok=True)
    logs=[]
    def log(name):
        f=(logdir/name).open('a',encoding='utf-8');os.chmod(logdir/name,0o600);logs.append(f);return f
    env=os.environ.copy();env['CUDA_DEVICE_ORDER']='PCI_BUS_ID';env['CUDA_VISIBLE_DEVICES']=str(index)
    py=sys.executable;model=str(Path(args.model_dir).resolve())
    try:
        # Recheck after taking the shared lock, immediately before service launch.
        card=gpu_snapshot().get(uuid)
        if not card or card['index']!=index or not free(card):raise RuntimeError('GPU no longer free')
        port_free(18761)
        print('获取空闲 GPU %d，启动学生服务。'%index,flush=True)
        service=start([py,'-m','vllm.entrypoints.openai.api_server','--model',model,
            '--served-model-name','student-8b','--host','127.0.0.1','--port','18761',
            '--dtype','float16','--tensor-parallel-size','1','--max-model-len','8192',
            '--gpu-memory-utilization','0.85','--max-num-seqs','4','--enforce-eager','--disable-log-requests'],log('student-service.log'),env)
        service_ready(service,18761,'student-8b',uuid)
        guard.validate_service(service.pid,Path(model),'student-8b',18761)
        ensure_owned_gpu(service,uuid)
        print('学生服务就绪，执行单题试点。',flush=True)
        command=[py,'-m','stream_train.gpt_scoped_pilot','--db',str(db),'--config',str(cfgpath),
            '--key-file',args.key_file,'--station-manifest',args.station_manifest,
            '--student-model-dir',model,'--student-service-pid',str(service.pid)]
        pilot_status=run_pilot(command,log('pilot.log'))
        if pilot_status==2:raise TransientPilotFailure()
        if pilot_status==3:raise FormatPilotFailure()
        if pilot_status:raise RuntimeError('单题试点未通过')
        ensure_owned_gpu(service,uuid)
        print('单题试点通过，启动正式任务和自动停卡。',flush=True)
        student=start([py,'-m','stream_train.gpt_continuation','_student_worker','--db',str(db),
                       '--config',str(cfgpath),'student','--workers','4'],log('student-worker.log'))
        time.sleep(3)
        if student.poll() is not None:raise RuntimeError('student consumer exited')
        stopper=start([py,'-m','stream_train.gpt_auto_stop_student','--db',str(db),'--namespace',cfg['namespace'],
            '--model-path',model,'--student-model','student-8b','--port','18761',
            '--service-pid',str(service.pid),'--consumer-pid',str(student.pid),
            '--confirm-initialized','--confirm-dedicated'],log('auto-stop.log'))
        time.sleep(3)
        if stopper.poll() is not None:raise RuntimeError('auto-stop guard exited')
        supervisor=start([py,'-m','stream_train.gpt_continuation','supervise','--db',str(db),
            '--config',str(cfgpath),'--key-file',args.key_file,'--adaptive-log',str(logdir/'api-window.log'),
            '--max-concurrency','8'],log('api-supervisor.log'))
        time.sleep(3)
        if supervisor.poll() is not None:raise RuntimeError('API supervisor exited')
        print('正式任务运行中；学生卡自动停卡已接管。',flush=True)
        while stopper.poll() is None:
            ensure_owned_gpu(service,uuid)
            if service.poll() is not None or student.poll() is not None:
                # The guard terminates consumer and service before it exits.
                # Allow that successful hand-off instead of interrupting it.
                try:
                    if stopper.wait(timeout=45)==0:
                        break
                except subprocess.TimeoutExpired:
                    pass
                raise RuntimeError('工作进程提前退出')
            if supervisor.poll() not in (None,0):
                raise RuntimeError('API 监督器异常退出')
            time.sleep(15)
        if stopper.returncode:raise RuntimeError('自动停卡未完成')
        print('自动停卡完成；请检查队列未决及运行日志。',flush=True)
    finally:
        stop_supervisor(supervisor)
        api_lock=hold_quiescent_api_lock() if supervisor is not None else None
        try:
            for proc in (stopper,student,service):terminate(proc)
        finally:
            if api_lock is not None:os.close(api_lock)
            for f in logs:f.close()
            lock.close()


def run(args):
    work=Path(args.work)
    if not work.is_absolute() or work.is_symlink() or not work.is_dir():
        raise ValueError('工作库目录无效')
    # The lock persists from GPU waiting through final process cleanup. Never
    # delete the lock file: unlinking it breaks inode-based mutual exclusion.
    fd=retry.acquire_lock(work/'.gpt-background.lock')
    try:
        delay=60
        format_failures=0
        while True:
            try:
                return _run(args)
            except TransientPilotFailure:
                print('临时 API 故障，已释放学生卡；%d 秒后重试试点。'%delay,flush=True)
                time.sleep(delay)
                delay=min(3600,delay*2)
            except FormatPilotFailure:
                format_failures+=1
                if format_failures>continuation.FORMAT_RETRY_LIMIT:
                    raise RuntimeError('试点响应格式重试耗尽')
                print('试点响应格式异常，已释放学生卡；%d 秒后重试。'%delay,flush=True)
                time.sleep(delay)
                delay=min(3600,delay*2)
    finally:
        os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true',required=True)
    p.add_argument('--work',required=True);p.add_argument('--station-manifest',required=True)
    p.add_argument('--key-file',required=True);p.add_argument('--model-dir',default=MODEL)
    p.add_argument('--poll-seconds',type=int,default=60)
    args=p.parse_args()
    if args.poll_seconds<10: p.error('poll interval must be at least 10 seconds')
    def interrupted(signum,frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted)
    try:run(args)
    except (KeyboardInterrupt,OSError,ValueError,RuntimeError,guard.GuardError,continuation.ContinuationError,pilot.PilotError,subprocess.SubprocessError) as exc:
        print('后台流程未完成：%s；已保留记录。'%type(exc).__name__,file=sys.stderr,flush=True)
        return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
