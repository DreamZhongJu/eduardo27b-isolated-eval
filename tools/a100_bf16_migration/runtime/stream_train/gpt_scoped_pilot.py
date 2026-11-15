"""One real self-generated candidate in the actual continuation queue.

Only the chosen candidate's review/equivalence/student/grade tasks may be
claimed. Results stay in the same working database used by the full run.
"""
import argparse
import fcntl
import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
import urllib.request
import uuid
from urllib.parse import urlsplit

from stream_train import __main__ as app
from stream_train import gpt_continuation as c
from stream_train import pipeline
from stream_train import agnes_protocol_probe as probe
from stream_train import api_adaptive_external as adaptive
from stream_train import api_retry_supervisor as retry
from stream_train import auto_stop_student as guard


class PilotError(Exception):
    pass


def scope_parts(payload):
    source=payload.get('source') or {}; candidate=payload.get('candidate') or {}
    values=(source.get('source_id'),candidate.get('candidate_id'),candidate.get('question'))
    if any(not isinstance(x,str) or not x for x in values):
        raise PilotError('候选身份或题面缺失')
    if candidate.get('origin') != 'self_generated':
        raise PilotError('所选候选不是自生成题')
    return values


class ScopedStore(c.SelfReviewFirstStore):
    def __init__(self,path,scope,review_job=None,*,claim_guard=None):
        super().__init__(path)
        self.scope=scope
        self.review_job=review_job
        self.claim_guard=claim_guard

    def candidate_ids(self,db,kind):
        protocol=db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
        if not protocol:
            raise PilotError('缺少冻结配置')
        namespace=json.loads(protocol[0])['namespace']
        candidate={'candidate_id':self.scope[1], 'question':self.scope[2]}
        sample_ids=[pipeline.sample_id(namespace,candidate,i) for i in range(16)]
        if kind=='review':
            ids=[pipeline.job_id('review',self.scope[1])]
            if self.review_job: ids.append(self.review_job)
        elif kind=='equivalence': ids=[pipeline.job_id('equivalence',self.scope[1])]
        elif kind=='student': ids=['student:'+x for x in sample_ids]
        elif kind=='grade': ids=[pipeline.job_id('grade',x) for x in sample_ids]
        else: return []
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpt_continuation_lineage_v1'").fetchone():
            marks=','.join('?' for _ in ids)
            ids += [r[0] for r in db.execute('SELECT attempt_job_id FROM gpt_continuation_lineage_v1 '
                'WHERE original_job_id IN ('+marks+') AND attempt_job_id IS NOT NULL',ids)]
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpt_transient_retries_v1'").fetchone():
            marks=','.join('?' for _ in ids)
            roots=[r[0] for r in db.execute('SELECT root_job_id FROM gpt_transient_retries_v1 '
                'WHERE retry_job_id IN ('+marks+')',ids)]
            keys=sorted(set(ids+roots));marks=','.join('?' for _ in keys)
            ids += [r[0] for r in db.execute('SELECT retry_job_id FROM gpt_transient_retries_v1 '
                'WHERE root_job_id IN ('+marks+')',keys)]
        return sorted(set(ids))

    def scoped_rows_db(self,db,kind):
        ids=self.candidate_ids(db,kind)
        if not ids: return []
        marks=','.join('?' for _ in ids)
        rows=db.execute('SELECT id,state,payload,result FROM jobs WHERE id IN ('+marks+') AND kind=? ORDER BY id',(*ids,kind)).fetchall()
        for job,state,payload,result in rows:
            if scope_parts(json.loads(payload)) != self.scope:
                raise PilotError('任务身份冲突，已停止试点')
        return rows

    def claim(self,kinds):
        # A remote backend may change or disappear between samples.  Its
        # coordinator supplies a thread-safe, fail-closed binding verifier;
        # never claim the next task when that check fails.
        if self.claim_guard is not None:
            if self.remote_student is None or c.remote_student_manifest() != self.remote_student:
                raise PilotError('远端学生清单与固定绑定不一致')
            self.claim_guard()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if self.claim_guard is not None:
                bound=db.execute("SELECT value FROM metadata WHERE key='gpt_remote_student_v1'").fetchone()
                protocol=db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
                if (not bound or json.loads(bound[0]) != self.remote_student or not protocol
                        or json.loads(protocol[0]).get('student_model') != self.remote_student['manifest']['model']):
                    raise PilotError('远端学生清单或模型别名与队列绑定不一致')
            rows=[]
            for kind in kinds:
                for job,state,payload,result in self.scoped_rows_db(db,kind):
                    delayed=db.execute('SELECT not_before FROM gpt_transient_retries_v1 WHERE retry_job_id=?',(job,)).fetchone()
                    if state=='pending' and (not delayed or delayed[0]<=time.time()):
                        rows.append((job,kind,payload))
            row=rows[0] if rows else None
            if row:
                db.execute("UPDATE jobs SET state='started',updated=? WHERE id=?",(time.time(),row[0]))
            db.commit()
        return (row[0],row[1],json.loads(row[2])) if row else None


def scoped_rows(store,kind):
    with store.connect() as db:
        return store.scoped_rows_db(db,kind)


def pick_review(db_path,seen):
    """Pick next self-generated pending review without exposing its content."""
    db=c.ro(db_path)
    try:
        rows=db.execute("SELECT id,payload FROM jobs WHERE kind='review' AND state='pending' "
                        "AND json_extract(payload,'$.candidate.origin')='self_generated' "
                        "AND NOT EXISTS (SELECT 1 FROM gpt_transient_retries_v1 t "
                        "WHERE t.retry_job_id=jobs.id AND t.not_before>?) "
                        'ORDER BY created,id',(time.time(),))
        for job,payload in rows:
            if job not in seen:
                return job,json.loads(payload)
        return None,None
    finally:
        db.close()


def verify_manifest(manifest_path,model_dir):
    """Compare recorded model and tokenizer config hashes when present."""
    manifest=json.loads(Path(manifest_path).read_text())
    expected=((manifest.get('environment') or {}).get('model') or {})
    root=Path(model_dir)
    if not root.is_absolute() or not root.is_dir():
        raise PilotError('本机学生模型目录不可用')
    checked=0
    for name,key in (('config.json','config_sha256'),('tokenizer_config.json','tokenizer_config_sha256')):
        wanted=expected.get(key)
        if wanted:
            local=root/name
            if not local.is_file() or c.sha256(local) != wanted:
                raise PilotError('学生模型或 tokenizer 配置哈希不一致')
            checked+=1
    if not checked:
        raise PilotError('站点快照缺少可核验的学生配置哈希')
    return checked


def check_student_service(cfg,model_dir,service_pid):
    url=urlsplit(cfg['student_base'])
    if url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port:
        raise PilotError('学生服务必须绑定本机明确端口')
    guard.validate_service(service_pid,Path(model_dir).resolve(),cfg['student_model'],url.port)
    endpoint=cfg['student_base'].rstrip('/')+'/models'
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(endpoint,timeout=10) as response:
        value=json.load(response)
    if not any(isinstance(x,dict) and x.get('id') == cfg['student_model']
               for x in value.get('data',[])):
        raise PilotError('本机学生服务未提供冻结模型别名')


def assert_no_other_workers(db):
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():
            continue
        try:
            if p.stat().st_uid != os.geteuid():
                continue
            args=[v.decode('utf-8','surrogateescape') for v in
                  (p/'cmdline').read_bytes().split(b'\0') if v]
            matched=(guard.has_module(args,'stream_train.gpt_continuation') or
                     guard.has_module(args,'stream_train') or
                     guard.has_module(args,'stream_train.api_adaptive_external') or
                     guard.has_module(args,'stream_train.api_retry_supervisor') or
                     guard.has_module(args,'stream_train.gpt_scoped_pilot') or
                     guard.has_module(args,'stream_train.remote_student_worker'))
            if not matched:
                continue
            value=guard.one_option(args,'--db')
            if not os.path.isabs(value):
                raise PilotError('无法确认其他工作进程的队列身份')
            if os.path.realpath(value)==str(db):
                raise PilotError('续跑队列已有工作进程；试点未开始')
        except FileNotFoundError:
            continue
        except (OSError,guard.GuardError):
            raise PilotError('无法确认其他工作进程状态') from None


def verify_student_jobs(store,cfg,candidate):
    rows=scoped_rows(store,'student')
    expected={pipeline.sample_id(cfg['namespace'],candidate,i):i for i in range(16)}
    if len(expected)!=16 or len(rows)!=16:
        raise PilotError('学生任务不是16个唯一样本')
    for job,state,payload,result in rows:
        value=json.loads(payload); sid=value.get('sample_id'); index=value.get('sample_index')
        if (sid not in expected or expected[sid]!=index or job!='student:'+sid
                or value.get('seed')!=int(sid[:8],16)):
            raise PilotError('学生样本身份或随机种子不匹配')
    return expected


def outcome(store,expected):
    students=scoped_rows(store,'student'); grades=scoped_rows(store,'grade')
    seen_student={}; decisions={}; gpt_ids=set(); local_ids=set()
    for job,state,payload,result in students:
        value=json.loads(payload); sid=value.get('sample_id')
        if sid not in expected:
            raise PilotError('学生作答身份重复或不匹配')
        if state == 'done' and result:
            result=json.loads(result)
            if isinstance(result.get('text'),str) and result.get('finish_reason') in ('stop','length'):
                answer=(result['text'],result['finish_reason'])
                if sid in seen_student and seen_student[sid]!=answer:
                    raise PilotError('同一样本存在冲突的学生作答')
                seen_student[sid]=answer
    for job,state,payload,result in grades:
        value=json.loads(payload); sid=value.get('sample_id')
        if sid not in expected:
            raise PilotError('判分样本身份重复或不匹配')
        if state == 'done' and result:
            student=value.get('student') or {}
            answer=(student.get('text'),student.get('finish_reason'))
            if sid not in seen_student or seen_student[sid]!=answer:
                raise PilotError('判分绑定的学生作答不一致')
            value=json.loads(result); decision=value.get('decision')
            if decision in ('correct','incorrect'):
                if sid in decisions and decisions[sid]!=decision:
                    raise PilotError('同一样本存在冲突的判分')
                decisions[sid]=decision
                record=value.get('_continuation_execution') or {}
                if record.get('provider') == 'agnes_direct':gpt_ids.add(sid)
                if record.get('provider') == 'local_truncation_rule':local_ids.add(sid)
    gpt_count=len(gpt_ids);local_count=len(local_ids-gpt_ids)
    complete=(len(seen_student)==16 and len(decisions)==16 and gpt_count>0)
    return {'students':len(seen_student),'grades':len(decisions),
            'correct':sum(x=='correct' for x in decisions.values()),
            'gpt_grades':gpt_count,'local_truncated':local_count,'complete':complete}


def record(db_path,job,status,stats=None):
    db=sqlite3.connect(str(db_path),timeout=30)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS gpt_pilot_receipts_v1 '
                   '(pilot_id TEXT PRIMARY KEY, review_job_id TEXT, status TEXT, '
                   'recorded_unix REAL, summary TEXT, pilot_code_sha256 TEXT)')
        db.execute('INSERT INTO gpt_pilot_receipts_v1 VALUES(?,?,?,?,?,?)',
                   (uuid.uuid4().hex,job,status,time.time(),json.dumps(stats or {}),c.sha256(__file__)))
        db.commit()
    finally:
        db.close()


def run_candidate(store,cfg,key,review_job,candidate):
    """Advance only this candidate; never reclaim its completed work."""
    if scoped_rows(store,'student') or scoped_rows(store,'grade'):
        raise PilotError('候选已有作答或判分，未重复试点')
    window=adaptive.Window(8)
    # Review, possibly followed by an answer-equivalence check.
    for _ in range(3):
        app.run_one(store,cfg,key,['generate','review','equivalence','grade'],
                    observer=lambda outcome:window.report(window.epoch,outcome))
        with store.connect() as db:
            row=db.execute('SELECT state FROM jobs WHERE id=?',(review_job,)).fetchone()
        if not row or row[0] in ('unknown','rejected'):
            return {'review':row[0] if row else 'missing','complete':False}
        if scoped_rows(store,'student'):
            break
        eq=scoped_rows(store,'equivalence')
        if eq and all(x[1] in ('unknown','rejected') for x in eq):
            return {'review':'equivalence_unresolved','complete':False}
    expected=verify_student_jobs(store,cfg,candidate)
    app.loop(store,cfg,None,['student'],16,True)
    # A definite grade is needed for each sample; never resubmit unknown tasks.
    for _ in range(5):
        stats=outcome(store,expected)
        if stats['complete']:
            return stats
        if not any(row[1]=='pending' for row in scoped_rows(store,'grade')):
            return stats
        if not app.loop(store,cfg,key,['generate','review','equivalence','grade'],
                        5,True,api_window=window):
            return outcome(store,expected)
    return outcome(store,expected)


def scoped_retry_kind(store):
    """Classify pending retries by their parent receipt, not old errors."""
    has_transient=False
    with store.connect() as db:
        for kind in ('review','equivalence','student','grade'):
            for job,state,_,_ in store.scoped_rows_db(db,kind):
                if state!='pending':
                    continue
                row=db.execute('SELECT p.result FROM gpt_transient_retries_v1 t '
                               'LEFT JOIN jobs p ON p.id=t.parent_job_id '
                               'WHERE t.retry_job_id=?',(job,)).fetchone()
                if row is None:
                    continue
                if not row[0]:
                    raise PilotError('重试任务缺少父回执')
                try:
                    result=json.loads(row[0])
                except (TypeError,ValueError):
                    raise PilotError('重试任务父回执无效') from None
                if c.format_error(result):
                    return 'format'
                if c.transient_error(result):
                    has_transient=True
                else:
                    raise PilotError('重试任务父回执无法分类')
    return 'transient' if has_transient else None


def scoped_transient(store):
    """Keep the existing predicate for callers inspecting pending retries."""
    return scoped_retry_kind(store) is not None


def pilot(db_path,config_path,key_path,manifest_path,model_dir,service_pid,max_candidates,*,remote_verifier=None):
    db_path,config_path,key_path=Path(db_path),Path(config_path),Path(key_path)
    c.validate_working(['--db',str(db_path),'--config',str(config_path)])
    db_path=db_path.resolve()
    if not key_path.is_absolute() or not key_path.is_file() or not 1 <= max_candidates <= 20:
        raise PilotError('密钥路径或试点数量无效')
    cfg=app.config(config_path)
    verify_manifest(manifest_path,model_dir)
    claim_guard=None
    if remote_verifier is None:
        check_student_service(cfg,model_dir,service_pid)
    else:
        if not callable(remote_verifier) or service_pid is not None:
            raise PilotError('远端验证器无效或混用了本机进程身份')
        def claim_guard():
            # This callback must authenticate and compare the pinned remote
            # manifest, process identities and local forwarded model endpoint.
            # Only a literal True is accepted, not a truthy stale object.
            if remote_verifier() is not True:
                raise PilotError('远端学生服务或固定配置核验失败')
        claim_guard()
    assert_no_other_workers(db_path)
    key=key_path.read_text().strip()
    if not key:
        raise PilotError('API 密钥为空')
    # Lock the same account/producer mutex used by the normal pipeline.
    fd=retry.acquire_lock(retry.api_lock_path())
    try:
        assert_no_other_workers(db_path)
        c.install_gpt_adapter()
        probe_output=io.StringIO()
        with contextlib.redirect_stdout(probe_output):
            ok=probe.probe(cfg,key,('review','equivalence','grade'),timeout=120)
        if not ok:
            rows=[json.loads(line) for line in probe_output.getvalue().splitlines() if line.strip()]
            if any(row.get('status')=='failed' and
                   (row.get('category')=='congestion' or
                    row.get('reason') in ('http_401','http_402','http_403')) for row in rows):
                print('虚构题探测遭遇临时服务或账户异常，将退避重试。',flush=True)
                return 2
            if any(row.get('status')=='failed' and c.format_error(row) for row in rows):
                print('虚构题探测响应格式异常，将有限重试。',flush=True)
                return 3
            raise PilotError('虚构题协议探测未通过；未领取正式任务')
        seen=set()
        for _ in range(max_candidates):
            job,payload=pick_review(db_path,seen)
            if job is None:
                raise PilotError('没有可试点的自生成审核任务')
            seen.add(job)
            scope=scope_parts(payload)
            store=ScopedStore(db_path,scope,job,claim_guard=claim_guard)
            if scoped_rows(store,'student') or scoped_rows(store,'grade'):
                continue
            # Idempotence: a selected pending review must be the unique pending
            # review for this exact source/candidate/question scope.
            if [x[0] for x in scoped_rows(store,'review') if x[1]=='pending'] != [job]:
                continue
            record(db_path,job,'selected')
            stats=run_candidate(store,cfg,key,job,payload['candidate'])
            record(db_path,job,'passed' if stats.get('complete') else 'not_passed',stats)
            if stats.get('complete'):
                print('试点通过：学生作答=%d，明确判分=%d，正确=%d，Agnes判分=%d，截断本地判错=%d。' %
                      (stats['students'],stats['grades'],stats['correct'],stats['gpt_grades'],stats['local_truncated']))
                print('结果已保存在续跑库；已完成任务不会重算。')
                return 0
            retry_kind=scoped_retry_kind(store)
            if retry_kind=='format':
                print('试点遭遇响应格式异常，已保留回执并安排有限重试。',flush=True)
                return 3
            if retry_kind=='transient':
                print('试点遭遇临时 API 故障，已保留回执并安排退避重试。',flush=True)
                return 2
            if stats.get('review') in ('unknown','rejected','equivalence_unresolved'):
                print('候选审核未通过或未决，记录已保留，继续下一候选。',flush=True)
                continue
            print('试点未完整完成：作答=%d，明确判分=%d；记录已保留。' %
                  (stats.get('students',0),stats.get('grades',0)))
            return 1
        raise PilotError('试点候选均未通过；记录已保留')
    finally:
        os.close(fd)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',required=True);parser.add_argument('--config',required=True)
    parser.add_argument('--key-file',required=True);parser.add_argument('--station-manifest',required=True)
    parser.add_argument('--student-model-dir',required=True);parser.add_argument('--student-service-pid',required=True,type=int)
    parser.add_argument('--max-candidates',type=int,default=5)
    args=parser.parse_args()
    try:
        return pilot(args.db,args.config,args.key_file,args.station_manifest,args.student_model_dir,args.student_service_pid,args.max_candidates)
    except (PilotError,c.ContinuationError,guard.GuardError,OSError,sqlite3.Error,ValueError,KeyError,TypeError):
        print('试点未完成；已有记录保留，未重置或重发。',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
