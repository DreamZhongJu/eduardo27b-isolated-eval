"""T-093 item 230. One new batch. Only for the reviewed restricted connector.
Explicit on-host deadline shutdown, using pinned descriptors of this launch only.
"""
import calendar, csv, fcntl, http.client, json, os, pwd, re, select, signal
import socket, stat, subprocess as sp, sys, time
from pathlib import Path as P

BASE = P('/data/users/zhujie/bzhang/a_group_pro5000')
ROOT = P('/dev/shm/zhujie_a_group')
RUN = ROOT/'j230'
CODE = ROOT/'j230c'/'main230.py'
JOBS = BASE/'.its_jobs'
PY = '/usr/bin/python3.12'
START = 'start_with_auto_release'
EARLY = 'request_early_release'
PROFILE = {
    'teacher': ('pro5000-fast','Qwen3.6-27B',19101,'0,1,2,3',4,32768,'0.75',64,15),
    'judge': ('vllm-qwen4','Qwen4-35B-A3B',19110,'4,5',2,32768,'0.90',128,33),
    'student': ('pro5000-fast','Meta-Llama-3.1-8B-Instruct',19121,'6,7',2,8192,'0.80',128,4),
}


def config(role):
    env, model, port, mask, tp, length, mem, seq, shards = PROFILE[role]
    home = BASE/'envs'/env
    args = [str(home/'bin/python'),'-m','vllm.entrypoints.openai.api_server',
            '--model',str(ROOT/model),'--served-model-name',model,'--host','127.0.0.1',
            '--port',str(port),'--tensor-parallel-size',str(tp),'--dtype','bfloat16',
            '--max-model-len',str(length),'--gpu-memory-utilization',mem,'--max-num-seqs',str(seq)]
    opts = dict(CUDA_VISIBLE_DEVICES=mask,LD_LIBRARY_PATH=str(home/'lib'),
                NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    if role == 'judge':
        opts.update(VLLM_USE_FLASHINFER_SAMPLER='0',PYTHONPATH='')
        args += ['--language-model-only','--default-chat-template-kwargs','{"enable_thinking":false}']
    return args, opts


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def boot():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def clock():
    anchor = time.time() - boot()
    return lambda: max(time.time(), anchor + boot())


def window(h):
    return dict(h=h,last=h+9720,stop=h+9900,end=h+10800)


def record(name, **data):
    fd = os.open(RUN/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as f:
        json.dump(dict(epoch=time.time(),**data),f)
        f.flush()
        os.fsync(fd)


def load(name,job):
    path = RUN/name
    st = path.lstat()
    check(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_uid==os.getuid()
          and stat.S_IMODE(st.st_mode)==0o600,'unsafe_record')
    row = json.loads(path.read_text())
    check(row['job']==job,'wrong_job')
    return row


def trusted(path):
    st = path.lstat()
    check(stat.S_ISDIR(st.st_mode) and st.st_uid==os.getuid()
          and stat.S_IMODE(st.st_mode)==0o700 and path.resolve()==path,'directory')


def alive(fd):
    p = select.poll()
    p.register(fd,select.POLLIN)
    return not p.poll(0)


def jobtime(job):
    check(re.fullmatch(r't093-\d{8}-\d{6}',job),'job')
    return calendar.timegm(time.strptime(job[5:],'%Y%m%d-%H%M%S'))-28800


def guard():
    check(os.getuid()==os.geteuid()==pwd.getpwnam('zhujie').pw_uid!=0,'uid')
    check(sys.executable==PY and __debug__ and callable(getattr(signal,'pidfd_send_signal',None)),
          'system_python')
    fd = os.pidfd_open(os.getpid())
    check(alive(fd),'pidfd')
    os.close(fd)
    trusted(ROOT)
    trusted(CODE.parent)
    check(P(__file__)==CODE and not CODE.is_symlink() and CODE.stat().st_uid==os.getuid()
          and CODE.stat().st_nlink==1 and stat.S_IMODE(CODE.stat().st_mode)==0o600,'entry')
    out = P(os.readlink('/proc/self/fd/1'))
    check(out.parent==JOBS and out.suffix=='.log' and out.is_file() and not out.is_symlink()
          and out.stat().st_uid==os.getuid() and out.stat().st_nlink==1
          and os.path.samestat(out.stat(),os.fstat(1))
          and abs(time.time()-jobtime(out.stem))<60,'official_log')
    return out.stem


def cards():
    def query(q):
        text = sp.check_output(['nvidia-smi','--query-'+q,'--format=csv,noheader,nounits'],
                               text=True,timeout=6)
        return list(csv.reader(text.splitlines(),skipinitialspace=True))
    devices = query('gpu=index,uuid,memory.used')
    ids = {k:int(i) for i,k,_ in devices}
    check(len(devices)==len(ids)==8 and set(ids.values())==set(range(8)),'gpu_table')
    mem = {int(i):int(m) for i,k,m in devices}
    apps = [(ids[k],int(p)) for k,p in query('compute-apps=gpu_uuid,pid')]
    check(min(mem.values())>=0,'gpu_memory')
    return mem,apps


def tcp(port,states):
    return [r for f in ('tcp','tcp6') for l in P('/proc/net',f).read_text().splitlines()[1:]
            for r in [l.split()] if r[3] in states and int(r[1].split(':')[1],16)==port]


def group(pid):
    members = set()
    for n in os.listdir('/proc'):
        if n.isdigit():
            try:
                if os.getpgid(int(n))==pid or os.getsid(int(n))==pid:
                    members.add(int(n))
            except ProcessLookupError:
                pass
    return members


def empty():
    mem,apps = cards()
    print('GPU_MIB',mem,'APPS',len(apps),flush=True)
    check(not apps and max(mem.values())<500,'busy_gpu')
    for row in PROFILE.values():
        check(not tcp(row[2],{'0A','01'}),'busy_port')
    return mem


def previous_clear(handoff):
    """Read the fixed predecessor's receipts only. Never adopt its processes."""
    prior = ROOT/'j220'
    job = 't093-20261231-205418'
    trusted(prior)
    check(RUN==ROOT/'j230' and CODE==ROOT/'j230c'/'main230.py','batch_paths')

    def read(path, *, log=False):
        with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'r') as f:
            st = os.fstat(f.fileno())
            check(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_uid==os.getuid(),
                  'prior_file')
            if log:
                return f.read().splitlines()
            check(stat.S_IMODE(st.st_mode)==0o600,'prior_mode')
            data = json.load(f)
            check(data['job']==job,'prior_job')
            return data

    armed = read(prior/'armed')
    once = read(prior/'release.once')
    result = read(prior/'post')
    w = window(1798721446)
    reason = once['reason']
    check(armed['window']==w==read(prior/'ready')['window'] and
          reason=='early' and read(prior/'closed')['reason']==reason and
          once['roles']==list(PROFILE) and
          w['h']<=armed['epoch']<=once['epoch']<=result['epoch']<=w['end'] and
          result['epoch']<=(time.time() if handoff is None else handoff),'prior_window')
    check(read(prior/'early')['request']=='t093-20261231-213225'
          and result['epoch']==1798723966.5996332,'prior_receipt')
    check(result['clear'] is True and result['failed']==[] and result['apps']==[] and
          set(result['mem'])==set(map(str,range(8))) and
          all(type(m) is int and m==0 for m in result['mem'].values()),'prior_cards')
    lines = read(JOBS/(job+'.log'),log=True)
    check(lines[-1]=='rc_shell: 0' and
          all(sum(l.startswith(k+' '+job+' ') for l in lines)==1
              for k in ('BATCH_READY','BATCH_CLEAR','J179_DONE')),'prior_log')
    parent = armed['pid']
    check(type(parent) is int and parent>1 and not P('/proc',str(parent)).exists(),'prior_parent')
    for role,pid,exited,count,first,gpu in (
            ('teacher',2810404,1798723955.8325813,7,0,(2812352,2812353,2812354,2812355)),
            ('judge',2810405,1798723962.445895,5,4,(2812804,2812805)),
            ('student',2810406,1798723966.4453156,5,6,(2811653,2811654))):
        ident = read(prior/(role+'.json'))['identity']
        verified = read(prior/(role+'.verified'))
        pins = verified['ticks']
        done = read(prior/(role+'.exit'))
        check(ident['user']=='zhujie' and ident['port']==PROFILE[role][2] and
              ident['mask']==PROFILE[role][3] and len(pins)==count and
              sorted(verified['apps'])==[[first+i,p] for i,p in enumerate(gpu)] and
              all(str(p) in pins for p in gpu) and done['epoch']==exited,'prior_evidence')
        check(ident['role']==role and ident['ppid']==parent and
              ident['pid']==ident['pgid']==ident['sid']==pid and
              ident['ticks']==pins[str(pid)]==365248588 and ident['start']==1798721659 and
              done['live']==done['residual']==[] and type(done['rc']) is int and done['rc']==0 and
              once['epoch']<=done['epoch']<=result['epoch'] and not group(pid) and
              all(re.fullmatch('[1-9][0-9]*',p) and not P('/proc',p).exists() for p in pins),
              'prior_residual')
    print('J230_PREVIOUS_CLEAR',job,result['epoch'],flush=True)


def preflight(bind=False, *, handoff=None):
    check(not os.path.lexists(RUN) and os.access(ROOT,os.W_OK|os.X_OK),'not_fresh')
    check(not any(group(p) for p in (2810404,2810405,2810406)),'previous_group')
    check(not bind or type(handoff) is int,'new_handoff')
    previous_clear(handoff)
    fs = os.statvfs(ROOT)
    free = fs.f_bavail*fs.f_frsize
    def read(*args):
        return sp.check_output(args,text=True,timeout=8,env=dict(os.environ,LC_ALL='C')).splitlines()
    dev = read('df','-Pk',str(BASE))[-1].split()
    rows = [l.split() for l in read('quota','-w') if l.split() and l.split()[0]==dev[0]]
    check(len(rows)==1 and int(rows[0][2])>0,'quota')
    left = min(int(v) for v in rows[0][2:4] if int(v)>0)-int(rows[0][1].rstrip('*'))
    print('SHM_BYTES QUOTA_KIB',free,left,flush=True)
    check(free>=15*2**30 and left>0 and int(dev[3])>0,'disk')
    checked = set()
    for role,(env,model,port,mask,tp,length,mem,seq,n) in PROFILE.items():
        d = ROOT/model
        files = set(json.loads((d/'model.safetensors.index.json').read_text())['weight_map'].values())
        check(len(files)==n and (d/'config.json').stat().st_size>0 and
              all(P(x).name==x and x.endswith('.safetensors') and (d/x).is_file()
                  and (d/x).stat().st_size>0 and os.access(d/x,os.R_OK) for x in files),'weights')
        args,opts = config(role)
        if role == 'judge':
            expected = BASE/'envs/pro5000-fast/lib/libstdc++.so.6'
            probe = """import ctypes, os, sys
from pathlib import Path
handle = ctypes.CDLL('libstdc++.so.6')
rows = (r.split(None,5) for r in Path('/proc/self/maps').read_text().splitlines())
(dev, ino, name), = {(r[3],r[4],r[5]) for r in rows
                     if len(r)==6 and '/libstdc++.so.6' in r[5]}
actual = Path(name)
if actual != Path(sys.argv[1]).resolve(strict=True) or not actual.is_file():
    sys.exit('judge_lib_path')
with actual.open('rb') as f:
    st = os.fstat(f.fileno())
    if (os.major(st.st_dev),os.minor(st.st_dev),st.st_ino) != (*[int(x,16) for x in dev.split(':')],int(ino)):
        sys.exit('judge_lib_identity')
    if b'CXXABI_1.3.15' not in f.read():
        sys.exit('judge_lib_abi')
print('J191_JUDGE_LIB_OK',actual.name)
"""
            sp.run([args[0],'-B','-c',probe,str(expected)],
                   env={**os.environ,**opts},timeout=10,check=True)
        elif env not in checked:
            lib = BASE/'envs'/env/'lib/libstdc++.so.6'
            sp.run([args[0],'-B','-c',
                    "import ctypes,pathlib,sys;p=pathlib.Path(sys.argv[1]);ctypes.CDLL(str(p));"
                    "sys.exit(0 if b'CXXABI_1.3.15' in p.read_bytes() else 2)",str(lib)],
                   env={**os.environ,**opts},timeout=10,check=True)
            checked.add(env)
        print('ENV',role,port,n,mask,flush=True)
        if bind:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',port))
    empty()


def stamp(p):
    path = P('/proc',str(p))
    info = (path/'stat').read_text().rsplit(')',1)[1].split()
    uids = (path/'status').read_text().split('\nUid:')[1].splitlines()[0].split()
    check(info[0] not in ('Z','X') and len(uids)==4 and all(int(x)==os.getuid() for x in uids),'owner')
    return (int(info[1]),int(info[2]),int(info[3]),int(info[19]),
            (path/'cmdline').read_text().removesuffix('\0').split('\0'))


def principal(role,pid,parent):
    pp,pg,sid,ticks,argv = stamp(pid)
    args,opts = config(role)
    p = P('/proc',str(pid))
    log = RUN/('srv_'+role+'.log')
    check(parent==pp and pg==sid==pid and args==argv,'direct_child')
    check(not log.is_symlink() and log.stat().st_uid==os.getuid() and log.stat().st_nlink==1
          and all(os.path.samefile(p/'fd'/n,log) for n in ('1','2')),'log')
    env = (p/'environ').read_text().split('\0')
    check(all(k+'='+v in env for k,v in opts.items()),'environment')
    start = (time.time_ns()-time.clock_gettime_ns(time.CLOCK_BOOTTIME)
             +ticks*10**9//os.sysconf('SC_CLK_TCK'))//10**9
    return dict(role=role,user='zhujie',pid=pid,ppid=parent,pgid=pg,sid=sid,ticks=ticks,
                start=start,argv=args,port=PROFILE[role][2],mask=PROFILE[role][3],
                log=str(log),inode=log.stat().st_ino)


def listener(pid,port):
    rows = tcp(port,{'0A'})
    if not rows:
        return False
    check(len(rows)==1 and rows[0][1]=='0100007F:%04X'%port,'other_listener')
    needle = 'socket:['+rows[0][9]+']'
    for f in P('/proc',str(pid),'fd').iterdir():
        try:
            if os.readlink(f)==needle:
                return True
        except FileNotFoundError:
            continue
    raise RuntimeError('socket_owner')


def get(port,path):
    c = http.client.HTTPConnection('127.0.0.1',port,timeout=2)
    try:
        c.request('GET',path)
        r = c.getresponse()
        check(r.status==200,'http')
        return r.read().decode()
    finally:
        c.close()


def idle(port):
    run,wait = 'vllm:num_requests_running','vllm:num_requests_waiting'
    rows = [(l.split()[0].split('{')[0],float(l.split()[1]))
            for l in get(port,'/metrics').splitlines() if l.startswith((run,wait))]
    check({run,wait}<={k for k,v in rows},'metrics')
    return all(v==0 for k,v in rows) and not tcp(port,{'01'})


def birth(role,children,job,h):
    args,opts = config(role)
    with (RUN/('srv_'+role+'.log')).open('xb') as log:
        proc = sp.Popen(args,stdin=sp.DEVNULL,stdout=log,stderr=sp.STDOUT,
                        env={**os.environ,**opts},start_new_session=True)
    entry = children[role] = dict(child=proc)
    entry['fd'] = os.pidfd_open(proc.pid)
    ident = principal(role,proc.pid,os.getpid())
    check(h<=ident['start']<=time.time()+1,'start_clock')
    entry['id'] = ident
    record(role+'.json',job=job,identity=ident)


def validate(ident):
    check(principal(ident['role'],ident['pid'],ident['ppid'])==ident,'identity_changed')


def scope(ident,strict):
    pid = ident['pid']
    validate(ident)
    members = group(pid)
    check(pid in members,'leader_gone')
    for p in members:
        pp,pg,sid,_,_ = stamp(p)
        check(pg==sid==pid and (p==pid or pp in members),'foreign_member')
    mem,apps = cards()
    mask = set(map(int,ident['mask'].split(',')))
    row = [(i,p) for i,p in apps if i in mask or p in members]
    check(all(i in mask and p in members for i,p in row),'foreign_gpu')
    if strict:
        check({i for i,p in row}==mask,'layout')
    return members,mem,row


def proof(ident):
    pid,port = ident['pid'],ident['port']
    check(listener(pid,port),'port')
    get(port,'/health')
    members,mem,row = scope(ident,True)
    check(idle(port),'not_idle')
    print('GROUP_READY',ident['role'],pid,ident['ticks'],ident['start'],port,
          len(members),row,flush=True)


def release_one(job,entry,now,end,ready):
    child,fd,ident = entry['child'],entry['fd'],entry['id']
    role,pid,port = ident['role'],ident['pid'],ident['port']
    check(alive(fd) and pid==child.pid and ident['ppid']==os.getpid(),'not_our_child')
    validate(ident)
    if listener(pid,port):
        until = min(now()+90,end-300)
        while not idle(port):
            check(now()<until,'still_active')
            time.sleep(2)
            validate(ident)
            check(listener(pid,port),'lost_listener')
    else:
        check(not ready and not tcp(port,{'01'}),'missing_port')
    members,mem,apps = scope(ident,ready)
    pins = {pid:(fd,stamp(pid)[1:])}
    for p in members-{pid}:
        handle = os.pidfd_open(p)
        pins[p] = handle,stamp(p)[1:]
    check(set(pins)==group(pid) and all(alive(f) and stamp(p)[1:]==old and
          old[0]==old[1]==pid for p,(f,old) in pins.items()),'pin_changed')
    validate(ident)
    check(not tcp(port,{'01'}) and now()<end-120,'late_or_connected')
    record(role+'.verified',job=job,ticks={p:v[1][2] for p,v in pins.items()},apps=apps)
    print('DRAIN_OK VERIFIED',role,pid,len(pins),flush=True)

    def send(p,sig):
        f,old = pins[p]
        if alive(f):
            if p==pid:
                validate(ident)
            check(stamp(p)[1:]==old and now()<end-60,'member_changed')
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
    rem = sorted(group(pid))
    live = sorted(p for p,(f,_) in pins.items() if alive(f))
    record(role+'.exit',job=job,rc=rc,residual=rem,live=live)
    check(rc is not None and not rem and not live and not P('/proc',str(pid)).exists()
          and not tcp(port,{'01','0A'}),'residual')
    print('CHECK_RELEASE',role,pid,rc,int(now()),flush=True)


def finish(job,children,now,w,reason):
    record('release.once',job=job,reason=reason,roles=list(children))
    failed = []
    ready = (RUN/'ready').exists()
    for role,entry in children.items():
        try:
            release_one(job,entry,now,w['end'],ready)
        except Exception as exc:
            failed.append(role)
            record(role+'.error',job=job,error=type(exc).__name__,
                   reason=str(exc) if type(exc) is RuntimeError else 'inspection')
            print('UNCONFIRMED',role,type(exc).__name__,flush=True)
    mem,apps = cards()
    clear = not failed and not apps and max(mem.values())<500 and now()<=w['end']
    record('post',job=job,failed=failed,mem=mem,apps=apps,clear=clear)
    check(clear,'incomplete_release')
    print('BATCH_CLEAR',job,int(now()),len(children),mem,flush=True)


def wait_ready(job,children,now,w):
    until = min(now()+600,w['last'])
    pending = set(children)
    while now()<until and pending:
        for role in tuple(pending):
            entry = children[role]
            check(alive(entry['fd']),'startup_exit')
            ident = entry['id']
            validate(ident)
            if listener(ident['pid'],ident['port']):
                try:
                    get(ident['port'],'/health')
                except (OSError,http.client.HTTPException):
                    continue
                pending.remove(role)
        if pending:
            time.sleep(2)
    check(not pending and set(children)==set(PROFILE),'startup_incomplete')
    for entry in children.values():
        proof(entry['id'])
    check(now()<w['last'],'startup_late')
    record('ready',job=job,window=w)
    print('BATCH_READY',job,w,flush=True)


def supervise(job,h):
    now = clock()
    w = window(h)
    check(h<=jobtime(job)<=now()+1 and h<=now()<w['last']-600,'handoff_time')
    preflight(bind=True,handoff=h)
    RUN.mkdir(mode=0o700)
    trusted(RUN)
    with os.fdopen(os.open(RUN/'owner',os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record('armed',job=job,window=w,pid=os.getpid(),ticks=stamp(os.getpid())[3])
        children = {}
        reason = 'startup_failure'
        try:
            for role in PROFILE:
                check(now()<w['last']-600,'too_late')
                birth(role,children,job,h)
            wait_ready(job,children,now,w)
            reason = 'monitor_failure'
            while now()<w['last']:
                check(all(alive(e['fd']) for e in children.values()),'unexpected_exit')
                if (RUN/'early.ready').exists():
                    load('early',job)
                    break
                time.sleep(1)
            early = now()<w['last'] and (RUN/'early.ready').exists()
            reason = 'early' if early else 'deadline'
            record('closed',job=job,reason=reason)
            print('DISPATCH_CLOSED',job,reason,int(now()),flush=True)
            while not early and now()<w['stop']:
                time.sleep(1)
        finally:
            finish(job,children,now,w,reason)
        print('J179_DONE',job,int(now()),flush=True)


def active(job):
    trusted(RUN)
    a = load('armed',job)
    w = a['window']
    parent = a['pid']
    pp,pg,sid,ticks,argv = stamp(parent)
    check(ticks==a['ticks'] and argv==[PY,'-I','-B','-S','-u',str(CODE),START,str(w['h'])]
          and os.readlink('/proc/%d/fd/1'%parent)==str(JOBS/(job+'.log')),'supervisor')
    with (RUN/'owner').open('r') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise RuntimeError('unlocked')
    check(load('ready',job)['window']==w==window(w['h']) and w['h']<=jobtime(job)
          and time.time()<w['last'],'closed')
    check(not any((RUN/x).exists() for x in ('closed','release.once','early','post')),'already_closed')
    for role in PROFILE:
        ident = load(role+'.json',job)['identity']
        check(ident['role']==role and ident['ppid']==parent,'parent')
        proof(ident)
    check(time.time()<w['last'] and not (RUN/'release.once').exists(),'closed_during_probe')
    print('J179_READY_OK',job,w,flush=True)


def post(job):
    trusted(RUN)
    w = load('armed',job)['window']
    once = load('release.once',job)
    result = load('post',job)
    log = (JOBS/(job+'.log')).read_text().splitlines()
    roles = once['roles']
    normal = once['reason'] in ('deadline','early')
    check(w==window(w['h']) and roles==list(PROFILE)[:len(roles)]
          and result['clear'] is True and not result['failed'] and not result['apps']
          and once['epoch']<=result['epoch']<=w['end'],'receipt')
    if normal:
        check(load('ready',job)['window']==w and roles==list(PROFILE)
              and load('closed',job)['reason']==once['reason'] and log[-1]=='rc_shell: 0'
              and sum(l.startswith('J179_DONE '+job+' ') for l in log)==1,'incomplete')
        if once['reason']=='early':
            load('early',job)
        else:
            check(once['epoch']>=w['stop'],'early_clock')
    else:
        check(once['reason'] in ('startup_failure','monitor_failure') and log[-1]=='rc_shell: 42'
              and any(l.startswith('J179_UNCONFIRMED ') for l in log),'failure_log')
    for role in roles:
        ident = load(role+'.json',job)['identity']
        pins = load(role+'.verified',job)['ticks']
        x = load(role+'.exit',job)
        pid = ident['pid']
        check(pins[str(pid)]==ident['ticks'] and not x['live'] and not x['residual']
              and type(x['rc']) is int and not group(pid)
              and not any(P('/proc',p).exists() for p in pins),'residual')
        print('GROUP_EXIT',role,pid,x['rc'],x['epoch'],flush=True)
    empty()
    print('J179_POST_OK' if normal else 'J179_ABORT_CLEAR_ONLY',job,result['epoch'],flush=True)


def main(args):
    os.umask(0o077)
    current = guard()
    if args==['check_before']:
        preflight()
        print('J179_BEFORE_OK',current,int(time.time()),flush=True)
        return
    check(len(args)==2,'args')
    action,value = args
    if action==START:
        check(re.fullmatch('[1-9][0-9]{9}',value),'handoff')
        supervise(current,int(value))
        return
    check(current!=value and jobtime(value)<=time.time(),'not_start_job')
    if action=='check_after':
        post(value)
    elif action in ('check_ready',EARLY):
        active(value)
        if action==EARLY:
            record('early',job=value,request=current)
            record('early.ready',job=value)
            print('EARLY_REQUEST_ONLY',value,flush=True)
    else:
        raise RuntimeError('mode')


if __name__=='__main__':
    try:
        main(sys.argv[1:])
    except Exception as exc:
        print('J179_UNCONFIRMED',type(exc).__name__,
              str(exc) if type(exc) is RuntimeError else 'inspection',flush=True)
        sys.exit(42)
