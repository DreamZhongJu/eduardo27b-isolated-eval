"""J-023 fixed half-split condition, CPU only. No services, no writes, no main-score evaluation."""
import json
import math
import os
import random
import stat
import sys
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path

ROOT = Path('/dev/shm/zhujie_a_group/j023_run')
VERSION = 'j023.v9'
HISTORY, FRESH = 'historical_teacher_only', 'fresh_8'
STUDENT = 'Meta-Llama-3.1-8B-Instruct'
STAGES = (('prepare', 800), ('base', 200), ('exam', 1600), ('leak', 1600))
LABELS = ('CLEAN','DIRECT','NEAR','ALL16','REJECT')
SIMULATED = False

class Invalid(Exception):
    """Only internal constant reason codes are safe to display."""

def need(ok, tag):
    if not ok:
        raise Invalid(tag)

def natural(v):
    return type(v) is int and v >= 0

def plain(v):
    return type(v) is str and bool(v.strip())

def same(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x, list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    return x==y

def maximum_set(scores):
    best = max(scores)
    return [j for j,x in enumerate(scores) if x==best]

def mean(values):
    return sum(values,F(0))/len(values)

def tally(half):
    return half.count(True),half.count(None)

@lru_cache(maxsize=2048)
def extrema(counts):
    # q is the completed number correct (0..2) in each ORIGINAL half.
    # The same q is used for both crossed evaluations. 12 is lcm(1,2,3,4).
    limits = [range(c,c+u+1) for c,u in counts]
    low,high,n = 49,-1,0
    for q in product(*limits):
        left,right = q[::2],q[1::2]
        a,b = maximum_set(left),maximum_set(right)
        score = (12//len(a))*sum(right[j] for j in a)+(12//len(b))*sum(left[j] for j in b)
        low,high,n = min(low,score),max(high,score),n+1
    need(0<=low<=high<=48 and 1<=n<=6561,'ENUM')
    return F(low,48),F(high,48),n

def direction(rows,base):
    """Each row is exactly four booleans or genuine nulls in original order."""
    need(len(base)==8 and len(rows)<=4 and all(len(a)==4 for a in rows),'COUNT')
    need(all(x is None or type(x) is bool for a in [*rows,base] for x in a),'GRADE')
    bc,bu = tally(base)
    need(bu<8,'BASE_NULL')
    summary = dict(clean=len(rows),base_null=bu,nulls=sum(a.count(None) for a in rows),
                   no_half=[0,0],winners=[None,None],cases=0,point=F(0),worst=F(0),best=F(0))
    if not rows:
        return summary
    counts = tuple(tally(a[j:j+2]) for a in rows for j in (0,2))
    rates=[]
    for h in range(2):
        cells=counts[h::2]
        summary['no_half'][h]=sum(u==2 for c,u in cells)
        rates.append([F(c,2-u) if u<2 else None for c,u in cells])
        if not summary['no_half'][h]:
            summary['winners'][h]=maximum_set(rates[h])
    if any(summary['no_half']):
        summary['point']=None
    else:
        cross=[mean([rates[1-h][j] for j in picks]) for h,picks in enumerate(summary['winners'])]
        summary['point']=mean(cross)-F(bc,8-bu)
    lo,hi,n=extrema(counts)
    summary.update(worst=lo-F(bc+bu,8),best=hi-F(bc,8),cases=n)
    need(summary['point'] is None or summary['worst']<=summary['point']<=summary['best'],'RANGE')
    return summary

def intervals(series):
    # One set of example draws shared by both directions and all three statistics.
    # Use integral common units for sums. Same percentile ranks and seed as v9.
    rng=random.Random(42)
    keys=[k for k,values in series.items() if values is not None]
    need(all(len(series[k])==100 for k in keys),'BOOTSTRAP_PAIRS')
    scale=math.lcm(*(x.denominator for k in keys for x in series[k]))
    cols=[[int(x*scale) for x in series[k]] for k in keys]
    draws=[[] for k in keys]
    for _ in range(10000):
        indices=[rng.randrange(100) for _ in range(100)]
        for col,acc in zip(cols,draws):
            acc.append(sum(col[i] for i in indices))
    result={k:None for k in series}
    for k,v in zip(keys,draws):
        v.sort()
        # 100 examples cancel the factor 100 for percentage points.
        result[k]=[round(float(F(v[i],scale)),4) for i in (249,9749)]
    return result

def aggregate(dirs,primary):
    need(len(dirs)==200 and type(primary) is bool,'DENOMINATOR')
    out,cols={},{}
    for name,sides in [('A',(0,)),('B',(1,)),('both',(0,1))]:
        pairs=[[dirs[2*i+d] for d in sides] for i in range(100)]
        seq=[a for z in pairs for a in z]
        valid=[a for a in seq if a['clean'] and a['point'] is not None]
        valid_pairs=sum(all(a['point'] is not None for a in z) for z in pairs)
        info=out[name]=dict(examples=100,directions=len(seq),clean=sum(a['clean'] for a in seq),
            no_clean=sum(not a['clean'] for a in seq),clean_slots_total=4*len(seq),
            point_examples=valid_pairs,undefined_directions=sum(a['point'] is None for a in seq),
            null_answers=sum(a['nulls'] for a in seq),null_base=sum(a['base_null'] for a in seq),
            missing_half=[sum(a['no_half'][h] for a in seq) for h in (0,1)],
            cases=sum(a['cases'] for a in seq),cross_denom=len(valid),
            ties=[sum(len(a['winners'][h])>1 for a in valid) for h in (0,1)],
            tied_directions=sum(any(len(w)>1 for w in a['winners']) for a in valid),
            tied_selections=sum(len(w)>1 for a in valid for w in a['winners']),
            selections=2*len(valid),changed=sum(a['winners'][0]!=a['winners'][1] for a in valid))
        for stat_name in ('point','worst','best'):
            values=None
            if stat_name!='point' or valid_pairs==100:
                values=[mean([a[stat_name] for a in z]) for z in pairs]
            cols[name,stat_name]=values
            val=mean(values)*100 if values is not None else None
            info[stat_name+'_pp']=float(val) if val is not None else None
            info[stat_name+'_exact_pp']=str(val) if val is not None else None
    ci=intervals(cols)
    for (name,k),v in ci.items():
        out[name][k+'_ci95_pp']=v
    p=cols['both','point']
    eligible=not primary and p is not None and mean(p)>0 and mean(cols['both','worst'])>0
    return dict(primary_pass=primary,defined=p is not None,small_training_condition=eligible,groups=out)

def unique(pairs):
    obj=dict(pairs)
    need(len(obj)==len(pairs),'DUPLICATE_KEY')
    return obj

def decode(s):
    z=json.loads(s,object_pairs_hook=unique,parse_constant=lambda x:need(False,'JSON_NUMBER'))
    need(type(z) is dict,'SCHEMA')
    return z

class Archive:
    """Read a single fixed directory. There is no CLI override, fixture switch or output path."""
    def __init__(self):
        need(ROOT.is_dir() and ROOT.resolve()==ROOT,'ROOT')
        self.names={p.name for p in ROOT.iterdir()}
    def read(self,name):
        p=ROOT/name
        need(name in self.names and p.parent==ROOT and stat.S_ISREG(p.lstat().st_mode),'FILE')
        with open(p,'r',encoding='utf-8',opener=lambda path,flags:os.open(path,flags|os.O_NOFOLLOW)) as f:
            if name.endswith('.jsonl'):
                return [decode(s) for s in f if s.strip()]
            return decode(f.read())

def gate(db):
    # Require the terminal COMPLETE receipt before inspecting any answers or primary flag.
    need('stop.json' not in db.names,'STOPPED')
    closes={x for x in db.names if x.startswith('closed') and x.endswith('.json')}
    n=len(closes)
    need(n and closes=={f'closed{b}.json' for b in range(1,n+1)},'CLOSE_CHAIN')
    last=db.read(f'closed{n}.json')
    need(last['status']=='COMPLETE' and same(last['waves'],525),'NOT_COMPLETE')
    need({x for x in db.names if x.startswith('started') and x.endswith('.json')}==
         {f'started{b}.json' for b in range(1,n+1)},'START_CHAIN')
    need({x for x in db.names if x.startswith('wave') and x.endswith('.jsonl')}==
         {f'wave{k}.jsonl' for k in range(1,526)},'INCOMPLETE_WAVES')
    timing=db.read('timing.jsonl')
    need(len(timing)==525,'TIMING')
    stages={}; idx=0; prev=0
    for stage,size in STAGES:
        stages[stage]=[]
        for offset in range(0,size,8):
            t=timing[idx]
            idx+=1
            b=t['batch']
            need(natural(b) and 1<=b<=n and b>=prev and t['stage']==stage
                 and same([t[k] for k in ('wave','offset','count','width','inflight','remaining_waves')],
                          [idx,offset,8,8,0,(size-offset-8)//8]),'WAVE_ORDER')
            stages[stage].append((idx,b))
            prev=b
    need(prev==n,'FINAL_BATCH')
    win={}; closed=0
    for b in range(1,n+1):
        start=db.read(f'started{b}.json')
        w=win[b]=db.read(f'window{b}.json')
        end=db.read(f'closed{b}.json')
        closed+=sum(t['batch']==b for t in timing)
        need(same(start,dict(batch=b,version=VERSION,authorization=w['authorization']))
             and w['version']==VERSION and same(w['batch'],b) and w['card']=='J-023'
             and w['synthetic'] is SIMULATED and same(w['width'],8) and w['dtype']=='bfloat16'
             and same(end['window'],w) and same(end['waves'],closed)
             and end['status']==('COMPLETE' if b==n else 'PAUSED'),'SEGMENT')
    decision=db.read('decision.json')
    need(same(decision,dict(version=VERSION,once=True,synthetic=SIMULATED)),'NO_DECISION')
    summary=db.read('summary.json')
    need(summary['version']==VERSION and summary['synthetic'] is SIMULATED
         and type(summary['primary_pass']) is bool and
         same([summary[k] for k in ('examples','homeworks','positions','bootstrap','seed')],
              [100,200,800,10000,42]) and same(summary['baseline']['actual'],1600),'SUMMARY')
    frozen=db.read('frozen.json')
    done=db.read('exam_complete.json')
    need(same(frozen['count'],800) and natural(frozen['rejected']) and frozen['rejected']<=400
         and natural(frozen['all16']) and frozen['all16']<=800-frozen['rejected'],'FREEZE')
    answered=2*(800-frozen['rejected']-frozen['all16'])
    need(same(done,dict(positions=1600,answered=answered,answers=4*answered))
         and same(summary['exam']['actual'],answered*4),'EXAM')
    sent={}; resolved=set()
    for r in db.read('inflight.jsonl'):
        k=r['call_key']; b=r['batch_id']
        need(plain(k) and natural(b) and b in win and r['unit_id']==k and r['stage']==k.split('.')[0],'CALL')
        if r['status']=='dispatched':
            need(k not in sent and natural(r['units']) and r['units']>=1,'REPEAT')
            sent[k]=(b,r['units'])
        else:
            need(r['status']=='resolved' and r['outcome']=='ok' and k in sent
                 and b==sent[k][0] and k not in resolved,'RESOLUTION')
            resolved.add(k)
    need(sent.keys()==resolved and not any(k.startswith('ex.') for k in sent),'INFLIGHT')
    return stages,win,summary,frozen,sent

def receipts(db,waves,stage,mirror=None):
    rows=[]
    for wave,b in waves[stage]:
        data=db.read(f'wave{wave}.jsonl')
        need(len(data)==8,'WAVE_COUNT')
        rows.extend(data)
    if mirror:
        need(same(rows,db.read(mirror)),'FROZEN_DRIFT')
    return rows

def check_sources(db,win):
    inp=db.read('inputs.json')
    need(inp['version']==VERSION and inp['sim'] is SIMULATED and inp['case']=='normal','VERSION')
    cfg=inp['settings']
    need(cfg['student_model']==STUDENT and cfg['dtype']=='bfloat16' and cfg['student_template_id']=='j002_locked_v1'
         and cfg['max_tokens']==2048 and cfg['temperature']==0.6 and cfg['top_p']==0.95
         and cfg['enable_thinking'] is False and all(same(w['settings'],cfg) for w in win.values()),'SETTINGS')
    pairs=db.read('joined.json')['pairs']
    decisions=db.read('decisions.jsonl')
    need(len(pairs)==len(inp['examples'])==100 and len(decisions)==300,'SOURCE_COUNT')
    seen=set(); old_ids=set()
    for i,(e,hs) in enumerate(pairs):
        sid=e['source_id']
        need(plain(sid) and sid not in seen and e['split']=='train' and len(hs)==2
             and len({h['homework_id'] for h in hs})==2 and all(plain(h['homework_id']) for h in hs),'SOURCE')
        seen.add(sid)
        project=[e,[dict(homework_id=h['homework_id'],problem=h['problem']) for h in hs]]
        need(same(project,inp['examples'][i]),'SOURCE_ORDER')
        for j,h in enumerate([None,*hs]):
            dec=decisions[3*i+j]
            key=dec['identity']
            need(dec['card']=='J-023' and dec['authority']=='ITS总览' and dec['version']==VERSION
                 and dec['synthetic'] is SIMULATED and dec['no_current_dispatch'] is True and same(dec['inflight'],0)
                 and dec['action']==(FRESH if j else HISTORY) and dec['example']==HISTORY and dec['base']==FRESH
                 and dec['receipt']==decisions[0]['receipt'] and plain(dec['receipt']),'ADMISSION')
            need(same(key['position'],i) and key['arm']==('example','hw1','hw2')[j]
                 and key['source_id']==sid and key['homework_id']==(h['homework_id'] if j else None),'ORDER')
            if j==0:
                need(plain(key['request_id']) and key['request_id'] not in old_ids,'REQUEST_ID')
                old_ids.add(key['request_id'])
    return pairs,cfg,old_ids

def messages(e,h,note=None):
    user=['Example Problem:\n'+e['example_problem'].strip(),
          'Complete Solution:\n'+e['ref_solution_visible'].strip()]
    if note is not None:
        user.append("Teacher's note on your mistakes\n"+note.strip())
    user.append('New Homework Problem:\n'+h['problem'].strip())
    system=('You are a careful math student. Read the example and its complete solution '
            '(and any teacher note if provided), then solve the NEW HOMEWORK PROBLEM '
            'step by step on your own. Put your final answer inside \\boxed{}.')
    return [dict(role='system',content=system),dict(role='user',content='\n\n'.join(user))]

def attempts(rows,choices,n,used,cfg):
    need(len(rows)==len(choices)==n,'ANSWER_COUNT')
    req=rows[0]['request_id']
    need(plain(req) and req not in used,'DUPLICATE_REQUEST')
    used.add(req)
    bits=[]
    for i,(a,c) in enumerate(zip(rows,choices)):
        need(same([a['attempt_idx'],a['choice_index'],c['choice_index']],[i,i,i])
             and req==a['request_id']==c['request_id'],'CHOICE_ORDER')
        need(a['model']==c['model']==STUDENT and same(a['settings'],cfg)
             and plain(c['content']) and c['content']==a['text']==a['response_text']
             and not a.get('technical_failure') and not a.get('_placeholder_not_actual')
             and type(a['truncated']) is bool and a['finish_reason']==c['finish_reason']==
             ('length' if a['truncated'] else 'stop'),'ACTUAL')
        grade=a['is_correct']
        reason=a['reason']
        need(plain(reason) and reason not in ('student_generation_failed','student_request_exception',
            'missing_choice','judge_unparseable_json','judge_unparseable_json_exhausted')
            and not reason.startswith('rule_exception:'),'TECH_FAILURE')
        need((a['status']=='ok' and type(grade) is bool and reason!='judge_returned_null') or
             (a['status']=='unknown' and grade is None and reason=='judge_returned_null'),'VERDICT')
        bits.append(grade)
    need(bits.count(None)<n,'ALL_NULL')
    return tuple(bits)

def validate_base(row,e,h,i,b,w,used,cfg):
    src=row['source']
    keys=dict(source_id=e['source_id'],example_problem=e['example_problem'],example_answer=e['example_answer'],
              homework_id=h['homework_id'],homework_problem=h['problem'],homework_answer=h['answer'])
    expected=dict(version=VERSION,origin='J-023',run_id='j023.'+str(b),split='train',completed=True,
                  rc=0,seed=10042+i,batch=b,H=w['H'],receipt=w['authorization'],settings=cfg,is_simulated=SIMULATED)
    msg=messages(e,h)
    request=dict(model=STUDENT,kwargs=dict(messages=msg,n=8,temperature=0.6,top_p=0.95,
                                         max_tokens=2048,enable_thinking=False,seed=10042+i))
    need(same(keys,row['keys']) and same(src,expected) and same(row['settings'],cfg)
         and same(row['request'],request) and same(row['student_messages'],msg),'FRESH_BASE')
    answers=attempts(row['grades'],row['choices'],8,used,cfg)
    need(row['request_id']==row['grades'][0]['request_id'],'BASE_REQUEST')
    for a,c in zip(row['grades'],row['choices']):
        need(all(a[k]==v for k,v in keys.items()) and a['run_id']==c['run_id']==src['run_id']
             and same(c['settings'],cfg) and a['student_messages']==c['student_messages']==msg,'BASE_OWNER')
    return answers

def checked_directions(db):
    stages,win,summary,frozen,ledger=gate(db)
    pairs,cfg,used=check_sources(db,win)
    slots=receipts(db,stages,'prepare','materials.jsonl')
    base=receipts(db,stages,'base','baseline.jsonl')
    exams=receipts(db,stages,'exam')
    labels=receipts(db,stages,'leak','labels.jsonl')
    expected=set()
    def call(stage,pos,n):
        key=f'{stage}.{pos}'
        b=stages[stage][pos//8][1]
        need(ledger.get(key)==(b,n),'CALL_EVIDENCE')
        expected.add(key)
        return b
    clean=[[] for _ in range(200)]
    byside=[Counter(),Counter()]
    answers=[]
    states=Counter()
    for ix,(e,hs) in enumerate(pairs):
        for d,h in enumerate(hs):
            i=2*ix+d
            b=call('base',i,8)
            answers.append(validate_base(base[i],e,h,i,b,win[b],used,cfg))
            for m in range(4):
                p=4*i+m
                s=slots[p]
                need(same([s[k] for k in ('position','direction','slot')],[p,d,m])
                     and s['source_id']==e['source_id'] and s['homework_id']==h['homework_id'],'SLOT_ORDER')
                state=s['state']
                states[state]+=1
                hist=s['history']
                need([r['key'] for r in hist]==[f'gen.{p}.{j}' for j in range(len(hist))],'HISTORY')
                if state=='OK':
                    need(1<=len(hist)<=3 and plain(s['note']),'MATERIAL')
                    g=hist[-1]
                    need(g['format']['passed'] is True and g['format']['student_visible']==s['note']
                         and g['independent']['passed'] is True and len(g['independent']['solves'])==2
                         and g['vote']['passed'] is True and g['vote']['final_label'] in ('C','D'),'MATERIAL_GATE')
                else:
                    need(s['note']=='' and ((state=='ALL16' and not hist) or
                         (state=='REJECT' and len(hist)==3)),'FALLBACK')
                for side,target in enumerate(hs):
                    j=2*p+side
                    exam,label=exams[j],labels[j]
                    for t in (exam,label):
                        need(same(t['position'],j) and t['source_id']==e['source_id']
                             and t['homework_id']==target['homework_id'],'TARGET_ORDER')
                    verdict=label['label']
                    if state=='OK':
                        need(verdict in LABELS[:3] and exam['student_messages']==messages(e,target,s['note']),'LEAK_OR_TARGET')
                        call('exam',j,4)
                        call('leak',j,1)
                        bits=attempts(exam['attempts'],exam['choices'],4,used,cfg)
                        if side==d and verdict=='CLEAN':
                            clean[i].append(bits)
                    else:
                        need(verdict==state and exam['attempts']==[] and not exam.get('choices'),'FALLBACK_ATTEMPTS')
                    if side==d:
                        byside[d][verdict]+=1
        need(sum(s['state']=='ALL16' for s in slots[8*ix:8*ix+8]) in (0,8),'ALL16_DRIFT')
    need(frozen['rejected']==states['REJECT'] and frozen['all16']==states['ALL16'],'STATES')
    need({k for k in ledger if k.count('.')==1 and k.split('.')[0] in ('base','exam','leak')}==expected,'ORPHAN')
    for d,name in enumerate(('A','B')):
        need(same(summary['groups'][name]['seen']['labels'],{k:byside[d][k] for k in LABELS}),'LABEL_COUNTS')
    return [direction(group,answers[i]) for i,group in enumerate(clean)],summary['primary_pass']

def main():
    try:
        need(len(sys.argv)==1,'ARGS')
        dirs,primary=checked_directions(Archive())
        out=aggregate(dirs,primary)
        final=out.pop('groups')
        logs=['J023_SPLIT '+k+' '+json.dumps(final[k],separators=(',',':'),allow_nan=False) for k in ('A','B','both')]
        logs.append('J023_CONDITION '+json.dumps(dict(out,version=VERSION,synthetic=SIMULATED,
                    waves=525,seed=42,bootstrap=10000),separators=(',',':')))
        need(all(x.isascii() and len(x)<=1800 for x in logs),'LOG_SIZE')
        ok=out['defined']
        print(*logs,sep='\n')
        print('status: '+('SPLIT_OK' if ok else 'SPLIT_UNDEFINED'))
        print('rc:',0 if ok else 4)
        print('calls: 0\nfailures:',0 if ok else 1)
        print('J023_SPLIT_END 3')
        return 0 if ok else 4
    except Exception as exc:
        reason=str(exc) if isinstance(exc,Invalid) else type(exc).__name__
        print('J023_SPLIT_STOP',reason)
        print('status: STOP\nrc: 4\ncalls: 0\nfailures: 1')
        return 4

if __name__=='__main__':
    sys.exit(main())
