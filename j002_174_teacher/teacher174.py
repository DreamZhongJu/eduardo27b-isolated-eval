"""Restricted T-093 teacher only. Explicit local deadline release via pidfd.
Offline review draft. These two modes belong exclusively to the formal connector.
No general commands, arbitrary targets, new time limits or adoption of old PIDs.
"""
import csv, http.client, json, os, pwd, re, select, signal, socket, stat
import subprocess as sp
import sys, time
from pathlib import Path as P

H, LAST, STOP, END = 1798704420, 1798714140, 1798714320, 1798715220
BASE = P('/data/users/zhujie/bzhang/a_group_pro5000')
ROOT = P('/dev/shm/zhujie_a_group')
RUN = ROOT / 'j002_teacher174_1798704420_v1'
ENV = BASE / 'envs/pro5000-fast'
MODEL = ROOT / 'Qwen3.6-27B'
PORT = 19101
START = 'teacher_start_with_deadline_release'
EARLY = 'teacher_request_early_release'
ARGV = [str(ENV/'bin/python'), '-m', 'vllm.entrypoints.openai.api_server',
        '--model', str(MODEL), '--served-model-name', 'Qwen3.6-27B',
        '--host', '127.0.0.1', '--port', '19101', '--tensor-parallel-size', '4',
        '--dtype', 'bfloat16', '--max-model-len', '32768',
        '--gpu-memory-utilization', '0.75', '--max-num-seqs', '64']
OVERRIDES = dict(CUDA_VISIBLE_DEVICES='0,1,2,3', LD_LIBRARY_PATH=str(ENV/'lib'),
                 NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def boot():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def clock():
    anchor = time.time() - boot()
    return lambda: max(time.time(), anchor + boot())


def record(name, **data):
    fd = os.open(RUN/name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(dict(epoch=time.time(), **data), f)
        f.flush()
        os.fsync(fd)


def official_job():
    out = P(os.readlink('/proc/self/fd/1'))
    check(out.parent == BASE/'.its_jobs' and out.suffix == '.log'
          and re.fullmatch(r't093-20261231-\d{6}', out.stem)
          and out.is_file() and not out.is_symlink()
          and out.stat().st_uid == os.getuid() and out.stat().st_nlink == 1
          and os.path.samestat(out.stat(), os.fstat(1))
          and H <= out.stat().st_ctime <= time.time() + 1, 'job')
    import calendar
    stamp = calendar.timegm(time.strptime(out.stem[5:], '%Y%m%d-%H%M%S'))-8*3600
    check(H <= stamp < LAST and abs(time.time()-stamp)<60, 'stale_job')
    return out.stem


def trusted(path):
    st = path.lstat()
    check(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
          and stat.S_IMODE(st.st_mode) == 0o700 and path.resolve() == path, 'directory')


def guard():
    check(os.getuid() == os.geteuid() == pwd.getpwnam('zhujie').pw_uid != 0, 'uid')
    check(sys.executable == '/usr/bin/python3.12' and __debug__
          and callable(getattr(signal, 'pidfd_send_signal', None)), 'system_python')
    own = os.pidfd_open(os.getpid())
    check(alive(own),'pidfd')
    os.close(own)
    trusted(ROOT)
    return official_job()


def cards():
    def query(q):
        text = sp.check_output(['nvidia-smi', '--query-'+q, '--format=csv,noheader,nounits'],
                               text=True, timeout=6)
        return list(csv.reader(text.splitlines(), skipinitialspace=True))
    devices = query('gpu=index,uuid,memory.used')
    ids = {k:int(i) for i,k,_ in devices}
    check(len(devices) == len(ids) == 8 and set(ids.values()) == set(range(8)), 'gpu_table')
    mem = {int(i):int(m) for i,k,m in devices}
    apps = [(ids[k],int(p)) for k,p in query('compute-apps=gpu_uuid,pid') if ids[k]<4]
    check(min(mem.values()) >= 0, 'gpu_memory')
    return mem, apps


def empty(gpu):
    mem, apps = gpu
    return not apps and all(mem[i] < 500 for i in range(4))


def tcp(state):
    return [r[9] for name in ('tcp','tcp6')
            for line in P('/proc/net', name).read_text().splitlines()[1:]
            for r in [line.split()] if r[3] == state and int(r[1].split(':')[1],16)==PORT]


def preflight():
    check(MODEL.is_dir() and (MODEL/'config.json').is_file() and os.access(ARGV[0], os.X_OK), 'model')
    fs = os.statvfs(ROOT)
    check(fs.f_bavail * fs.f_frsize >= 15 * 2**30, 'shm')
    lib = ENV/'lib/libstdc++.so.6'
    sp.run([ARGV[0], '-B', '-c',
            "import ctypes,pathlib,sys;p=pathlib.Path(sys.argv[1]);ctypes.CDLL(str(p));"
            "sys.exit(0 if b'CXXABI_1.3.15' in p.read_bytes() else 2)", str(lib)],
           env={**os.environ, **OVERRIDES}, timeout=10, check=True)
    check(empty(cards()) and not tcp('0A') and not tcp('01') and not members(2538062),
          'busy_or_old_teacher_group')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', PORT))


def identity(pid, leader):
    path = P('/proc', str(pid))
    v = (path/'stat').read_text().rsplit(')',1)[1].split()
    ids = (path/'status').read_text().split('\nUid:')[1].splitlines()[0].split()
    check(len(ids)==4 and all(int(x)==os.getuid() for x in ids)
          and int(v[2]) == int(v[3]) == leader, 'owner_group_session')
    argv = (path/'cmdline').read_text().removesuffix('\0').split('\0')
    if pid == leader:
        check(int(v[1])==os.getpid() and argv == ARGV, 'not_direct_teacher')
        check(all(os.path.samefile(path/'fd'/s, RUN/'srv_teacher.log') for s in ('1','2')), 'log')
        env = (path/'environ').read_text().split('\0')
        check(all(k+'='+s in env for k,s in OVERRIDES.items()), 'environment')
    return int(v[19]), argv


def members(pid):
    out = set()
    for n in os.listdir('/proc'):
        if n.isdigit():
            try:
                if os.getpgid(int(n)) == pid or os.getsid(int(n)) == pid:
                    out.add(int(n))
            except ProcessLookupError:
                pass
    return out


def listening(pid):
    sockets = tcp('0A')
    if not sockets:
        return False
    check(len(sockets)==1 and any(os.readlink(f)=='socket:['+sockets[0]+']'
          for f in P('/proc',str(pid),'fd').iterdir()), 'foreign_listener')
    return True


def get(path):
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=2)
    try:
        c.request('GET', path)
        resp = c.getresponse()
        check(resp.status==200, 'http')
        return resp.read().decode()
    finally:
        c.close()


def idle():
    rows = [(l.split()[0].split('{')[0],float(l.split()[1]))
            for l in get('/metrics').splitlines()
            if l.startswith(('vllm:num_requests_running','vllm:num_requests_waiting'))]
    check({'vllm:num_requests_running','vllm:num_requests_waiting'} <= {k for k,v in rows}, 'metrics')
    return all(v==0 for k,v in rows) and not tcp('01')


def alive(fd):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return not poll.poll(0)


def launch():
    with (RUN/'srv_teacher.log').open('xb') as log:
        return sp.Popen(ARGV, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT,
                        env={**os.environ, **OVERRIDES}, start_new_session=True)


def bound(child, fd, original):
    check(alive(fd) and identity(child.pid, child.pid)==original, 'teacher_changed')


def reclaim(job, child, fd, original, now, reason, was_ready):
    # The only release path. No caller PID, no process-name targeting or group signals.
    pid = child.pid
    record('release.once', job=job, reason=reason, pid=pid)
    bound(child, fd, original)
    pins = {pid:(fd,original)}
    for p in sorted(members(pid)-{pid}):
        f = os.pidfd_open(p)
        pins[p] = f,identity(p,pid)
    check(set(pins)==members(pid), 'group_changed')
    if listening(pid):
        wait_until = min(now()+120, END-180)
        while not idle():
            check(now()<wait_until,'active')
            time.sleep(2)
            bound(child, fd, original)
            check(listening(pid),'lost_listener')
    else:
        check(not was_ready and not tcp('01'), 'lost_listener')
    before = cards()
    check(all(p in pins for _,p in before[1]), 'foreign_gpu')
    for p,(f,old) in pins.items():
        check(alive(f) and identity(p,pid)==old, 'changed_before_release')
    check(set(pins)==members(pid) and not tcp('01') and now()<END-120, 'late_or_changed')
    record('verified.json', job=job, members={p:v[1][0] for p,v in pins.items()}, gpu=before)

    def send(p, sig):
        f,old = pins[p]
        if alive(f):
            check(identity(p,pid)==old and now()<END-60, 'changed_or_late')
            signal.pidfd_send_signal(f,sig)

    def grace(seconds):
        until = boot()+seconds
        while boot()<until and any(alive(f) for f,_ in pins.values()):
            time.sleep(.2)

    send(pid,signal.SIGTERM)
    grace(30)
    for p in pins:
        if p!=pid:
            send(p,signal.SIGTERM)
    grace(10)
    for p in pins:
        send(p,signal.SIGKILL)
    grace(5)
    rc = child.poll()
    residual = sorted(members(pid))
    live = sorted(p for p,(f,_) in pins.items() if alive(f))
    record('exit.json',job=job,rc=rc,rem_group=residual,live=live)
    gpu = cards()
    listeners = len(tcp('0A'))
    ok = (rc is not None and not residual and not live and not P('/proc',str(pid)).exists()
          and empty(gpu) and not listeners and not tcp('01') and now()<=END)
    record('post.json',job=job,gpu=gpu,listeners=listeners,confirmed=ok)
    check(ok, 'release_unconfirmed')
    print('TEACHER_RELEASE_VERIFIED',job,pid,rc,int(now()),gpu,flush=True)


def watch(job, child, fd, original, now):
    pid = child.pid
    ticks = original[0]
    epoch = (time.time_ns()-time.clock_gettime_ns(time.CLOCK_BOOTTIME)
             + ticks*10**9//os.sysconf('SC_CLK_TCK'))//10**9
    check(H<=epoch<=now()+1, 'start_clock')
    record('birth.json',job=job,user='zhujie',pid=pid,ppid=os.getpid(),pgid=pid,sid=pid,
           start=epoch,ticks=ticks,argv=ARGV,port=PORT,log=str(RUN/'srv_teacher.log'),gpus=[0,1,2,3])
    ready = False
    until = min(now()+600,LAST)
    while now()<until:
        bound(child,fd,original)
        if listening(pid):
            try:
                get('/health')
            except (OSError,http.client.HTTPException):
                time.sleep(2)
                continue
            group = members(pid)
            for p in group:
                identity(p,pid)
            _,apps = cards()
            check({g for g,p in apps}==set(range(4)) and all(p in group for g,p in apps), 'gpu_layout')
            check(idle() and now()<LAST, 'not_idle')
            record('ready.json',job=job,last=LAST,stop=STOP,end=END)
            ready = True
            print('TEACHER_READY',job,pid,ticks,LAST,STOP,END,flush=True)
            break
        time.sleep(2)
    if not ready:
        return 'startup_timeout',False
    while now()<LAST:
        check(alive(fd), 'unexpected_exit')
        if (RUN/'early.ready').exists():
            check(json.loads((RUN/'early.json').read_text())['job']==job,'early_target')
            break
        time.sleep(1)
    early = (RUN/'early.ready').exists() and now()<LAST
    record('closed.json',job=job,early=early)
    # Consumer must already have stopped submitting and closed all writes on early release.
    while not early and now()<STOP:
        time.sleep(1)
    return ('early' if early else 'deadline'),True


def supervise(job):
    now = clock()
    check(H<=now()<LAST-600 and END-H==10800, 'time')
    RUN.mkdir(mode=0o700)
    trusted(RUN)
    record('armed.json',job=job,handover=H,last=LAST,stop=STOP,end=END,supervisor=os.getpid())
    preflight()
    check(now()<LAST-600, 'too_late')
    child = launch()
    fd = os.pidfd_open(child.pid)
    original = identity(child.pid,child.pid)
    reason, ready = 'startup_error',False
    try:
        reason,ready = watch(job,child,fd,original,now)
    finally:
        # Never import or adopt an existing process. No recovery implementation in the client.
        reclaim(job,child,fd,original,now,reason,ready or (RUN/'ready.json').exists())
    check(ready, 'startup_failed')


def main(args):
    os.umask(0o077)
    job = guard()
    if args == [START]:
        try:
            supervise(job)
        except Exception as e:
            if RUN.is_dir() and not RUN.is_symlink() and (RUN/'armed.json').is_file():
                data = json.loads((RUN/'armed.json').read_text())
                if data['job']==job and data['supervisor']==os.getpid():
                    record('error.json',job=job,error=type(e).__name__,
                           reason=str(e) if type(e) is RuntimeError else 'inspection')
            raise
    else:
        check(len(args)==2 and args[0]==EARLY and re.fullmatch(r't093-20261231-\d{6}',args[1]),'mode')
        trusted(RUN)
        check(job!=args[1] and time.time()<LAST and
              all(json.loads((RUN/f).read_text())['job']==args[1]
                  for f in ('armed.json','birth.json','ready.json')) and
              not any((RUN/f).exists() for f in ('closed.json','release.once','error.json')), 'not_active')
        record('early.json',job=args[1],request=job)
        record('early.ready',job=args[1])
        print('EARLY_REQUEST_ONLY',args[1],flush=True)


if __name__=='__main__':
    try:
        main(sys.argv[1:])
    except Exception as exc:
        print('TEACHER_UNCONFIRMED',type(exc).__name__,
              str(exc) if type(exc) is RuntimeError else 'inspection',flush=True)
        sys.exit(42)
