(
M=${T076_PRETEST_MODE-}
R=${T076_SYNTH_ROOT-}
stop_probe() { printf 'status: %s\nrc: 2\n' "$1"; exit 2; }
case "$M" in third|all) ;; *) stop_probe BAD_MODE ;; esac
case "$R" in
  "") ;;
  *..*) stop_probe BAD_ROOT ;;
  /*/t076-cross-backbone-20261219/training/t076_cross_backbone/.probe-*) [[ ${R##*/} =~ ^\.probe-[a-zA-Z0-9._-]+$ ]] || stop_probe BAD_ROOT ;;
  *) stop_probe BAD_ROOT ;;
esac
unset LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH
B="$R/data/users/zhujie/bzhang/a_group_pro5000"
E="$B/envs/pro5000-fast"
[[ -x $E/bin/python ]] || E="$R/data/users/zhujie/miniconda3/envs/pro5000-fast"
P="$E/bin/python"
[[ -x $P ]] || P=/usr/bin/python3
probe='
import sys,os,re,json,math,stat
from pathlib import Path
from contextlib import contextmanager
mode,root,base,env=sys.argv[1],sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4])
pre=base/"runs/t051_cs_bsp_dev100_v1/pretest"
val=base/"data/routeA_t026/val.parquet"
COMMON=("source_id","variant_id","line","tier","k_samples","n_scored","n_correct",
        "n_correct_hybrid","p_pre","old_p_pre","b","w")
out=[]
checks={"base":[],"item1":[],"item2":[],"item3":[]}
unread=[]
class Bad(Exception): pass
def guard(event,args):
    if event=="open" and isinstance(args[2],int) and args[2] & (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND):
        raise PermissionError()
    if event in ("os.mkdir","os.remove","os.rmdir","os.rename","os.link","os.symlink","os.chmod","os.chown","os.utime","os.truncate",
                 "os.system","os.exec","os.posix_spawn","os.fork","subprocess.Popen","socket.connect","socket.bind"):
        raise PermissionError()
sys.addaudithook(guard)
def say(key,value):
    out.append("%s: %s"%(key,value))
def check(item,key,got,want):
    # Only numbers computed here are ever printed, never text read from data.
    say(key,"%s expect %s %s"%(got,want,"ok" if got==want else "MISMATCH"))
    checks[item].append(got==want)
@contextmanager
def directory(path):
    # O_PATH needs only execute permission on parents; symlinks are refused.
    flags=os.O_PATH|os.O_DIRECTORY|os.O_NOFOLLOW
    fd=os.open("/",flags)
    try:
        for part in path.parts[1:]:
            child=os.open(part,flags,dir_fd=fd)
            os.close(fd)
            fd=child
        yield fd
    finally: os.close(fd)
def read_at(fd,name,limit):
    f=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
    with os.fdopen(f,"rb") as stream:
        s=os.fstat(f)
        if not stat.S_ISREG(s.st_mode) or s.st_size>limit: raise Bad()
        data=stream.read(limit+1)
        if len(data)!=s.st_size: raise Bad()
        return data
def read(path,limit):
    with directory(path.parent) as fd: return read_at(fd,path.name,limit)
def pairs(items):
    d=dict(items)
    if len(d)!=len(items): raise Bad()
    return d
def nan(x): raise Bad()
def load(raw):
    x=json.loads(raw.decode("utf8"),object_pairs_hook=pairs,parse_constant=nan)
    if not isinstance(x,dict): raise Bad()
    return x
def key_of(x):
    k=(x["source_id"],x["variant_id"])
    if not all(isinstance(a,str) and a and a.strip()==a for a in k): raise Bad()
    if x["line"] not in ("selfbuilt","author"): raise Bad()
    if (x["line"]=="author")!=(k[1]=="author_transfer"): raise Bad()
    return k
def integer(x,k,a,b):
    if type(x[k]) is not int or not a<=x[k]<=b: raise Bad()
def real(x,k):
    if type(x[k]) not in (int,float) or not math.isfinite(x[k]): raise Bad()
def common_ok(x):
    integer(x,"k_samples",16,16)
    integer(x,"n_scored",16,16)
    integer(x,"n_correct",0,16)
    integer(x,"n_correct_hybrid",0,16)
    for k in ("p_pre","old_p_pre","b","w"): real(x,k)
    if not isinstance(x["tier"],str) or not x["tier"].strip(): raise Bad()
BROKEN=(Bad,ValueError,KeyError,TypeError,AttributeError,RecursionError)
def checkpoint():
    raw=read(pre/"pretest_ckpt.jsonl",2000000)
    rows=bad=dup=0
    recs={}
    for line in raw.splitlines():
        if not line.strip(): continue
        rows+=1
        try:
            x=load(line)
            k=key_of(x)
            common_ok(x)
            integer(x,"student_calls",16,16)
            for f in ("student_failed","grader_tech_failed","grader_llm_calls","grader_llm_unknown"): integer(x,f,0,16)
            if x["n_correct"]!=x["n_correct_hybrid"] or x["p_pre"]!=x["n_correct"]/16: raise Bad()
        except BROKEN:
            bad+=1
            continue
        if k in recs: dup+=1
        else: recs[k]=x
    check("base","ckpt_bytes",len(raw),122151)
    check("base","ckpt_rows",rows,278)
    check("base","ckpt_unique_keys",len(recs),278)
    check("base","ckpt_selfbuilt",sum(k[1]!="author_transfer" for k in recs),178)
    check("base","ckpt_author",sum(k[1]=="author_transfer" for k in recs),100)
    check("base","ckpt_duplicate",dup,0)
    check("base","ckpt_bad_rows",bad,0)
    return recs
def third(recs):
    sb=[x for x in recs.values() if x["line"]=="selfbuilt"]
    au=[x for x in recs.values() if x["line"]=="author"]
    check("item3","t051_calls",sum(x["student_calls"]+x["grader_llm_calls"] for x in recs.values()),7384)
    check("item3","t051_failures",sum(x["student_failed"]+x["grader_tech_failed"] for x in recs.values()),0)
    def rate(x): return x["n_correct"]/x["n_scored"]
    for name,part,mean,same in (("selfbuilt",sb,"0.3929",48),("author",au,"0.2925",31)):
        check("item3","t051_new_mean_"+name,"%.4f"%(sum(map(rate,part))/len(part)) if part else "none",mean)
        check("item3","t051_same_as_old_"+name,sum(abs(rate(x)-x["old_p_pre"])<1e-9 for x in part),same)
    easy=sum(rate(x)>=0.625 for x in sb)
    hard=sum(rate(x)<0.25 for x in sb)
    check("item3","t051_easy",easy,53)
    check("item3","t051_moderate",len(sb)-easy-hard,50)
    check("item3","t051_hard",hard,75)
def frozen():
    site=env/("lib/python%d.%d/site-packages"%sys.version_info[:2])
    raw=read(val,4000000)
    sys.path.append(str(site))
    import pyarrow as pa
    import pyarrow.parquet as pq
    if re.fullmatch(r"[0-9]+(\.[0-9]+){1,3}",pa.__version__): say("pyarrow",pa.__version__)
    # Only the two ID-bearing leaves are decoded; other columns stay unread.
    table=pq.ParquetFile(pa.BufferReader(raw)).read(columns=["extra_info.source_id","extra_info.variants"],use_threads=False)
    keys=[]
    sids=[]
    for row in table.column("extra_info").to_pylist():
        sid=row["source_id"]
        variants=json.loads(row["variants"],object_pairs_hook=pairs)
        if not isinstance(sid,str) or not sid or not isinstance(variants,list): raise Bad()
        sids.append(sid)
        for v in variants:
            if not isinstance(v["variant_id"],str) or v["variant_id"] in ("","author_transfer"): raise Bad()
            keys.append((sid,v["variant_id"]))
    check("item1","frozen_bytes",len(raw),109104)
    check("item1","frozen_problems",len(set(sids)),100)
    check("item1","frozen_variants",len(set(keys)),178)
    check("item1","frozen_duplicate",len(sids)-len(set(sids))+len(keys)-len(set(keys)),0)
    # T-051 tested one author_transfer per problem (100 of 100).
    return set(keys)|{(s,"author_transfer") for s in sids}
def items():
    docs={}
    bad=dup=other=0
    with directory(pre/"items") as fd:
        leaf=os.open(".",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
        try: names=os.listdir(leaf)
        finally: os.close(leaf)
        if len(names)>5000: raise Bad()
        for name in names:
            if not re.fullmatch("[0-9a-f]{24}[.]json",name):
                other+=1
                continue
            try:
                x=load(read_at(fd,name,4000000))
                k=key_of(x)
                common_ok(x)
                if not isinstance(x["responses"],list): raise Bad()
            except BROKEN:
                bad+=1
                continue
            if k in docs: dup+=1
            else: docs[k]=x
    check("item1","items_valid",len(docs),278)
    check("item1","items_selfbuilt",sum(k[1]!="author_transfer" for k in docs),178)
    check("item1","items_author",sum(k[1]=="author_transfer" for k in docs),100)
    check("item1","items_duplicate",dup,0)
    check("item1","items_bad_files",bad,0)
    check("item1","items_other_entries",other,0)
    return docs
def answers(docs,recs):
    total=failed=broken=short=recount=diff=0
    for k,x in docs.items():
        right=scored=0
        seen=[]
        for r in x["responses"]:
            total+=1
            try:
                seen.append(r["idx"])
                state,ok,text=r["status"],r["correct"],r["text"]
                if state in ("student_failed","grader_failed"):
                    failed+=1
                    continue
                if (state,ok) not in (("correct",1),("incorrect",0)) or type(ok) is not int or not isinstance(text,str): raise Bad()
                scored+=1
                right+=ok
            except BROKEN: broken+=1
        if len(seen)!=16 or any(type(i) is not int for i in seen) or sorted(seen)!=list(range(16)): short+=1
        for y in (x,recs.get(k)):
            if y is None: continue
            recount+=(y["n_scored"]!=scored)+(y["n_correct"]!=right)+(y["p_pre"]!=(right/scored if scored else 0.0))
        if k in recs: diff+=sum(type(x[f]) is not type(recs[k][f]) or x[f]!=recs[k][f] for f in COMMON)
    check("item2","answers_total",total,4448)
    check("item2","answers_failed",failed,0)
    check("item2","answers_malformed",broken,0)
    check("item2","items_not_16",short,0)
    check("item2","items_compared",len(set(docs)&set(recs)),278)
    check("item2","recount_differences",recount,0)
    check("item2","common_field_differences",diff,0)
def step(item,name,fn,*args):
    try: return fn(*args)
    except BROKEN:
        say("problem",name+" malformed")
        checks[item].append(False)
    except BaseException as exc:
        say("problem","%s unread errno=%d"%(name,getattr(exc,"errno",0) or 0))
        unread.append(item)
say("mode",mode)
say("synthetic",int(bool(root)))
say("python","%d.%d.%d"%sys.version_info[:3])
recs=step("base","ckpt",checkpoint)
if recs is None: unread.append("item3")
else: step("item3","t051",third,recs)
if mode=="all":
    want=step("item1","frozen_list",frozen)
    docs=step("item1","items",items)
    for name,got in (("ckpt",recs),("items",docs)):
        if want is None or got is None: unread.append("item1")
        else:
            check("item1",name+"_missing_keys",len(want-set(got)),0)
            check("item1",name+"_extra_keys",len(set(got)-want),0)
    if docs is None or recs is None: unread.append("item2")
    else: step("item2","answers",answers,docs,recs)
names=["base","item3"] if mode=="third" else ["base","item1","item2","item3"]
for n in ("base","item1","item2","item3"):
    say(n,"NOT_RUN" if n not in names else "MISMATCH" if False in checks[n] else "INCOMPLETE" if n in unread else "ok")
wrong=sum(c is False for n in names for c in checks[n])
rc=2 if wrong else 3 if unread else 0
say("status",{0:"PASS",2:"MISMATCH",3:"INCOMPLETE"}[rc])
say("calls",0)
say("failures",wrong)
say("rc",rc)
os.write(3,("\n".join(out)+"\n").encode("ascii"))
os._exit(80+rc)
'
rc=0
CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH="$E/lib" "$P" -IBS -X utf8 -c "$probe" "$M" "$R" "$B" "$E" 3>&1 >/dev/null </dev/null || rc=$?
case $rc in 80|82|83) exit $((rc-80)) ;; esac
printf 'status: INCOMPLETE\nrc: 3\n'
exit 3
) 2>/dev/null || case $- in *i*) ;; *) (exit $?) ;; esac
