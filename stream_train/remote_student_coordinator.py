"""Resume GPT queue with two authenticated, SSH-forwarded V100 students.

Only a task-owned remote launcher may stop its direct GPU child processes.
The coordinator never sends a PID signal to the remote host.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from stream_train import __main__ as app
from stream_train import api_retry_supervisor as retry
from stream_train import auto_stop_student as guard
from stream_train import gpt_background as bg
from stream_train import gpt_continuation as continuation
from stream_train import gpt_scoped_pilot as pilot
from stream_train import remote_student_proxy as proxy

REMOTE='bzhang@10.10.80.63'
SSH_KEY='/home/m20265227048/.ssh/id_ed25519_v100_student_task'
HOST_PROXY='setsid nc -X connect -x 127.0.0.1:17891 %h %p'


class RemoteError(RuntimeError):pass
class NotReady(RemoteError):pass
class RemoteUnavailable(RemoteError):pass


class Control:
    def __init__(self,token,manifest):
        self.token=token;self.manifest=manifest;self.pinned=None;self.pin_lock=threading.Lock()
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),proxy.NoRedirect())
    def request(self,path,method='GET'):
        data=b'' if method=='POST' else None
        req=urllib.request.Request('http://127.0.0.1:18860'+path,data=data,
            headers={'Authorization':'Bearer '+self.token},method=method)
        try:
            with self.opener.open(req,timeout=8) as response:
                raw=response.read(65537)
                if len(raw)>65536:raise RemoteError('control response too large')
                return response.status,raw
        except (OSError,ValueError,urllib.error.URLError):
            raise RemoteUnavailable('remote control unavailable') from None
    def heartbeat(self):
        status,_=self.request('/heartbeat','POST')
        if status!=204:raise RemoteError('heartbeat rejected')
    def stop(self):
        status,_=self.request('/stop','POST')
        if status!=204:raise RemoteError('remote stop rejected')
    def health(self,ready=False):
        status,raw=self.request('/health')
        if status!=200:raise RemoteError('health rejected')
        try:data=json.loads(raw)
        except (ValueError,UnicodeDecodeError):raise RemoteError('invalid health') from None
        m=self.manifest
        if (not isinstance(data,dict) or data.get('schema')!='remote-student-health-v1'
                or data.get('hostname')!=m['hostname'] or data.get('model_path')!=m['model_path']
                or data.get('dtype')!='float16' or data.get('vllm_version')!=m['vllm_version']):
            raise RemoteError('remote host or model mismatch')
        hashes=data.get('model_config_sha256')
        if (not isinstance(hashes,dict) or hashes.get('config.json')!=m['config_sha256']
                or hashes.get('tokenizer.json')!=m['tokenizer_sha256']
                or hashes.get('tokenizer_config.json')!=m['tokenizer_config_sha256']
                or data.get('weights_sha256_manifest')!=m['weights_sha256_manifest']):
            raise RemoteError('remote model configuration mismatch')
        if not ready:return data
        if data.get('ready') is not True:raise NotReady('remote models not ready')
        services=data.get('services')
        if not isinstance(services,list) or len(services)!=2:raise RemoteError('remote service count mismatch')
        identities=[]
        for entry in services:
            if not isinstance(entry,dict):raise RemoteError('invalid remote service')
            values=tuple(entry.get(k) for k in ('gpu_index','port','pid','start_ticks','uid','model_path'))
            if any(type(x) is not int or x<=0 for x in values[1:5]) or type(values[0]) is not int or values[5]!=m['model_path']:
                raise RemoteError('invalid remote process identity')
            identities.append(values)
        identities=tuple(sorted(identities))
        if [(v[0],v[1]) for v in identities]!=list(zip(sorted(m['gpu_indices']),[18861,18862])):
            raise RemoteError('remote GPU or port mismatch')
        with self.pin_lock:
            if self.pinned is not None and identities!=self.pinned:raise RemoteError('remote process identity changed')
            self.pinned=identities
        return data


class Heartbeat:
    def __init__(self,control,interval=30):
        self.control=control;self.interval=interval;self.stop=threading.Event();self.failed=threading.Event();self.thread=None
    def start(self):
        self.control.heartbeat()
        def loop():
            while not self.stop.wait(self.interval):
                for attempt in range(3):
                    try:
                        self.control.heartbeat();self.control.health(ready=self.control.pinned is not None)
                        break
                    except RemoteUnavailable:
                        if attempt==2:self.failed.set();return
                        if self.stop.wait(2):return
                    except RemoteError:self.failed.set();return
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()
    def close(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=10)


def ssh_command():
    out=['ssh','-N','-T','-i',SSH_KEY,'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
         '-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','-o','ExitOnForwardFailure=yes',
         '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','ProxyCommand='+HOST_PROXY]
    for port in (18860,18861,18862):out+=['-L','127.0.0.1:%d:127.0.0.1:%d'%(port,port)]
    return out+[REMOTE]


def wait_ready(control,tunnel,heartbeat,timeout=600):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if tunnel.poll() is not None or heartbeat.failed.is_set():raise RemoteError('tunnel or heartbeat stopped')
        try:
            control.health(ready=True)
            with urllib.request.build_opener(urllib.request.ProxyHandler({}),proxy.NoRedirect()).open('http://127.0.0.1:18761/v1/models',timeout=8) as r:
                value=json.load(r)
            if any(x.get('id')=='student-8b' for x in value.get('data',[])):return
        except (NotReady,RemoteUnavailable,OSError,ValueError,urllib.error.URLError):pass
        time.sleep(3)
    raise RemoteError('remote model startup timeout')


def read_token(path):
    p=Path(path)
    if not p.is_absolute() or p.is_symlink() or not p.is_file():raise RemoteError('invalid token file')
    st=p.stat()
    if st.st_uid!=os.geteuid() or st.st_mode&0o077:raise RemoteError('unsafe token permissions')
    value=p.read_text().strip()
    if len(value)<32 or '\n' in value:raise RemoteError('invalid token')
    return value


def worker_stop(process,timeout=1900):
    if process is None or process.poll() is not None:return
    process.terminate()
    try:process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Preserve uncertain in-flight records rather than claiming success.
        raise RemoteError('student worker did not drain')


def run(a):
    work=Path(a.work)
    if not work.is_absolute() or work.is_symlink() or not work.is_dir():raise RemoteError('invalid work directory')
    manifest_path=Path(a.remote_manifest)
    if not manifest_path.is_absolute() or manifest_path.is_symlink() or not manifest_path.is_file():raise RemoteError('invalid remote manifest path')
    os.environ['GPT_REMOTE_STUDENT_MANIFEST']=str(manifest_path)
    db=work/'working.sqlite';config=work/'config.json'
    continuation.validate_working(['--db',str(db),'--config',str(config)])
    db=db.resolve();config=config.resolve()
    manifest=continuation.remote_student_manifest()
    if manifest is None:raise RemoteError('remote manifest required')
    cfg=app.config(config)
    if cfg['student_base']!='http://127.0.0.1:18761/v1' or cfg['student_model']!='student-8b':raise RemoteError('student protocol mismatch')
    control=Control(read_token(a.token_file),manifest['manifest'])
    lock=retry.acquire_lock(work/'.gpt-background.lock')
    logs=[];tunnel=student=supervisor=None;server=None;server_thread=None;heartbeat=None;remote_owned=False
    logdir=work/'remote-logs';logdir.mkdir(mode=0o700,exist_ok=True)
    def logfile(name):
        f=(logdir/name).open('a',encoding='utf-8');os.chmod(f.name,0o600);logs.append(f);return f
    try:
        pilot.assert_no_other_workers(db)
        for port in (18761,18860,18861,18862):bg.port_free(port)
        tunnel=bg.start(ssh_command(),logfile('tunnel.log'))
        end=time.monotonic()+600
        while True:
            if tunnel.poll() is not None:raise RemoteError('SSH tunnel exited')
            try:
                control.heartbeat();control.health();remote_owned=True;break
            except RemoteError:
                if time.monotonic()>end:raise
                time.sleep(1)
        heartbeat=Heartbeat(control);heartbeat.start()
        def control_verified():
            if heartbeat.failed.is_set() or tunnel.poll() is not None:return False
            try:
                if continuation.remote_student_manifest()!=manifest:return False
                control.health(ready=True)
                return True
            except (RemoteError,continuation.ContinuationError,OSError,ValueError):return False
        server=proxy.Dispatcher(('127.0.0.1',18761),[18861,18862],validator=control_verified)
        server_thread=threading.Thread(target=server.serve_forever,daemon=True);server_thread.start()
        print('远端隧道和心跳已启动，等待双卡学生服务。',flush=True)
        wait_ready(control,tunnel,heartbeat)
        continuation.SelfReviewFirstStore(db)
        def verified():
            if heartbeat.failed.is_set() or tunnel.poll() is not None:return False
            try:
                if continuation.remote_student_manifest()!=manifest:return False
                control.health(ready=True)
                with urllib.request.build_opener(urllib.request.ProxyHandler({}),proxy.NoRedirect()).open('http://127.0.0.1:18761/v1/models',timeout=8) as response:
                    return any(x.get('id')=='student-8b' for x in json.load(response).get('data',[]))
            except (RemoteError,OSError,ValueError,urllib.error.URLError):return False
        print('远端双卡学生就绪，开始单来源试点。',flush=True)
        delay=60;format_failures=0
        while True:
            status=pilot.pilot(db,config,Path(a.key_file),Path(a.station_manifest),Path(a.local_model_dir),None,5,remote_verifier=verified)
            if status==0:break
            if status==3:
                format_failures+=1
                if format_failures>continuation.FORMAT_RETRY_LIMIT:raise RemoteError('pilot format retries exhausted')
            elif status!=2:raise RemoteError('pilot failed')
            if heartbeat.stop.wait(delay) or heartbeat.failed.is_set():raise RemoteError('heartbeat failed during pilot retry')
            delay=min(delay*2,3600)
        py=sys.executable
        student=bg.start([py,'-m','stream_train.remote_student_worker','--db',str(db),'--config',str(config),'--workers',str(a.workers)],logfile('student-worker.log'))
        time.sleep(2)
        if student.poll() is not None:raise RemoteError('student worker exited')
        supervisor=bg.start([py,'-m','stream_train.gpt_continuation','supervise','--db',str(db),'--config',str(config),'--key-file',a.key_file,'--adaptive-log',str(logdir/'api-window.log'),'--max-concurrency','8'],logfile('api-supervisor.log'))
        time.sleep(2)
        if supervisor.poll() is not None:raise RemoteError('API supervisor exited')
        print('单来源试点通过，GPT 和双卡学生正式接续。',flush=True)
        identity=(db.stat().st_dev,db.stat().st_ino);stable=None;fingerprint=None
        while True:
            if heartbeat.failed.is_set() or tunnel.poll() is not None:raise RemoteError('remote link interrupted')
            if student.poll() is not None:raise RemoteError('student worker exited')
            if supervisor.poll() not in (None,0):raise RemoteError('API supervisor exited')
            counts,mark=guard.snapshot(db,identity,cfg['namespace'],cfg['student_model'],18761)
            busy=counts['pending'] or counts['started'] or any(guard.metrics(18761))
            if busy:stable=fingerprint=None
            elif stable is None or mark!=fingerprint:stable,fingerprint=time.monotonic(),mark
            elif time.monotonic()-stable>=a.settle:break
            time.sleep(15)
        bg.stop_supervisor(supervisor)
        student_stop_ok=False
        worker_stop(student);student_stop_ok=True
        counts,mark=guard.snapshot(db,identity,cfg['namespace'],cfg['student_model'],18761)
        if mark!=fingerprint or counts['pending'] or counts['started'] or any(guard.metrics(18761)):
            raise RemoteError('queue changed while stopping')
        print('队列已耗尽；保留未决 %d，正在释放两张学生卡。'%counts['unknown'],flush=True)
    finally:
        bg.stop_supervisor(supervisor)
        api_lock=bg.hold_quiescent_api_lock() if supervisor is not None else None
        try:
            worker_stop(student)
            if remote_owned and tunnel is not None and tunnel.poll() is None:
                try:control.stop()
                except RemoteError:print('远端控制不可达，将由心跳超时释放。',flush=True)
        finally:
            if heartbeat:heartbeat.close()
            if server:server.shutdown();server.server_close()
            if tunnel:bg.terminate(tunnel)
            if api_lock is not None:os.close(api_lock)
            for f in logs:f.close()
            os.close(lock)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,action='store_true');p.add_argument('--work',required=True)
    p.add_argument('--remote-manifest',required=True);p.add_argument('--token-file',required=True)
    p.add_argument('--station-manifest',required=True);p.add_argument('--key-file',required=True)
    p.add_argument('--local-model-dir',default='/data/m20265227048/models/Meta-Llama-3.1-8B-Instruct')
    p.add_argument('--workers',type=int,default=16);p.add_argument('--settle',type=int,default=120)
    a=p.parse_args()
    if not 1<=a.workers<=64 or a.settle<30:p.error('invalid workers or settle')
    os.umask(0o077)
    def interrupted(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:run(a)
    except (RemoteError,guard.GuardError,continuation.ContinuationError,pilot.PilotError,OSError,ValueError,subprocess.SubprocessError,KeyboardInterrupt) as exc:
        print('远端接续停止：%s；已有记录保留。'%type(exc).__name__,file=sys.stderr,flush=True)
        return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
