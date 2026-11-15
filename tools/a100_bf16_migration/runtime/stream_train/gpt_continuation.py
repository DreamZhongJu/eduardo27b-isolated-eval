"""Minimal local GPT continuation of an immutable station snapshot.

The original protocol, task records and pipeline stay intact. A SQLite backup
is the working queue; ambiguous tasks get separate, traceable attempts. The
same Store, pipeline, AIMD producer and retry supervisor do the actual work.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import socket
import threading
from functools import lru_cache, wraps
from urllib.parse import quote

from stream_train import __main__ as app
from stream_train import pipeline as pipeline
from stream_train import api_adaptive_external as producer
from stream_train import api_retry_supervisor as retry
from stream_train import agnes_protocol_probe as synthetic_probe
from stream_train.store import Store, _API_CYCLE, _API_KINDS, encode


GPT_BASE = 'https://api.agnes-ai.cn/v1'
GPT_MODEL = 'agnes-3.0-flash'
CONTINUATION = 'bf16-agnes-migration-v1'
VALID_KINDS = frozenset(('generate', 'review', 'equivalence', 'student', 'grade'))
VALID_STATES = frozenset(('pending', 'started', 'done', 'rejected', 'unknown'))
TRANSIENT_ERRORS = frozenset(('URLError', 'TimeoutError', 'ConnectionError',
    'ConnectionResetError', 'ConnectionAbortedError', 'ConnectionRefusedError',
    'RemoteDisconnected', 'OSError', 'SSLError', 'BrokenPipeError',
    'InterruptedError', 'IncompleteRead', 'ProtocolError'))
# Valid HTTP responses can still be structurally unusable.  These are kept
# distinct from semantic uncertainty and the unbounded account/network retry.
FORMAT_ERRORS = frozenset(('invalid_json_response', 'response_schema',
    'incomplete_response', 'missing_content', 'unparseable_content',
    'nonobject_response', 'generation_schema', 'empty_candidate',
    'review_schema', 'review_enum', 'equivalence_schema', 'grade_schema'))
FORMAT_RETRY_LIMIT = 3
_receipt_context = threading.local()


class ContinuationError(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def adapter_sha256():
    return sha256(__file__)


def ro(path, immutable=False):
    options = '?mode=ro&immutable=1' if immutable else '?mode=ro'
    return sqlite3.connect('file:' + quote(str(path), safe='/') + options,
                           uri=True, timeout=10)


def job_retry_id(original):
    return 'gpt-continuation-v1:' + hashlib.sha256(original.encode('utf-8')).hexdigest()


def transient_error(result):
    """Retry recoverable service/account failures, never semantic uncertainty."""
    if not isinstance(result, dict):
        return False
    reason = result.get('reason')
    if reason in TRANSIENT_ERRORS:
        return True
    if isinstance(reason, str) and reason.startswith('http_') and reason[5:].isdigit():
        status = int(reason[5:])
        # Credentials, access and quota can change while a job is waiting.
        return status in (401, 402, 403, 408, 429) or 500 <= status < 600
    return reason is None and result.get('error_type') in TRANSIENT_ERRORS


def format_error(result):
    """A GPT response was unusable, not a semantic 'uncertain' judgment."""
    return isinstance(result, dict) and result.get('reason') in FORMAT_ERRORS


def transient_retry_id(root, number):
    key = json.dumps([root, number], ensure_ascii=False, separators=(',', ':'))
    return 'gpt-transient-v1:' + hashlib.sha256(key.encode('utf-8')).hexdigest()


def ensure_retry_schema(db):
    db.execute('CREATE TABLE IF NOT EXISTS gpt_transient_retries_v1 ('
               'retry_job_id TEXT PRIMARY KEY, root_job_id TEXT NOT NULL, '
               'parent_job_id TEXT NOT NULL UNIQUE, attempt_no INTEGER NOT NULL, '
               'not_before REAL NOT NULL, UNIQUE(root_job_id,attempt_no))')
    db.execute('CREATE INDEX IF NOT EXISTS gpt_transient_retry_root_v1 '
               'ON gpt_transient_retries_v1(root_job_id)')


def remote_student_manifest():
    """Load the explicitly selected remote backend; do not record secrets."""
    value = os.environ.get('BF16_STUDENT_MANIFEST')
    if not value:
        raise ContinuationError('缺少 BF16 学生后端清单')
    path = Path(value)
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ContinuationError('远端学生清单路径无效')
    raw = path.read_bytes()
    if len(raw) > 65536:
        raise ContinuationError('远端学生清单过大')
    try:
        item = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise ContinuationError('远端学生清单格式无效') from None
    names = ('schema', 'hostname', 'address', 'model', 'backend', 'vllm_version',
             'precision', 'model_path', 'config_sha256', 'tokenizer_sha256', 'tokenizer_config_sha256',
             'weights_sha256_manifest', 'gpu_indices')
    if not isinstance(item, dict) or set(item) != set(names):
        raise ContinuationError('远端学生清单字段不匹配')
    for name in names[:-1]:
        if not isinstance(item[name], str) or not item[name] or len(item[name]) > 512 or '\n' in item[name]:
            raise ContinuationError('远端学生清单字段无效')
    if (item['schema'] != 'bf16-student-v1' or item['backend'] != 'vllm'
            or item['precision'] != 'bfloat16' or item['model'] != 'student-8b'
            or not Path(item['model_path']).is_absolute()
            or not all(re.fullmatch(r'[0-9a-f]{64}', item[key]) for key in
                       ('config_sha256', 'tokenizer_sha256', 'tokenizer_config_sha256', 'weights_sha256_manifest'))
            or not isinstance(item['gpu_indices'], list) or len(item['gpu_indices']) != 1
            or any(type(index) is not int or index < 0 for index in item['gpu_indices'])
            or len(set(item['gpu_indices'])) != 1):
        raise ContinuationError('远端学生清单身份或配置无效')
    return {'sha256':hashlib.sha256(raw).hexdigest(), 'manifest':item}


def prepare(source, config_path, output):
    source, config_path, output = Path(source), Path(config_path), Path(output)
    if (not source.is_absolute() or not config_path.is_absolute() or not output.is_absolute()
            or not source.is_file() or source.is_symlink() or not config_path.is_file()
            or output.exists() or output.is_symlink() or not output.parent.is_dir()):
        raise ContinuationError('输入或新输出目录无效；未覆盖已有数据')
    source, config_path = source.resolve(), config_path.resolve()
    wal = Path(str(source) + '-wal')
    if wal.exists() and wal.stat().st_size:
        raise ContinuationError('源数据库有活动 WAL，请先使用一致性快照')
    cfg = app.config(config_path)
    src = ro(source, immutable=True)
    try:
        row = src.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
        if row is None or json.loads(row[0]) != cfg:
            raise ContinuationError('快照、冻结配置或原代码绑定不一致')
    finally:
        src.close()
    st = source.stat()
    needed = st.st_size + 128 * 1024 * 1024
    if shutil.disk_usage(str(output.parent)).free < needed:
        raise ContinuationError('空间不足，未创建续跑库')
    src_hash = sha256(source)
    # Reserve the directory atomically; never replace someone else's directory.
    os.mkdir(str(output), 0o700)
    temp = Path(tempfile.mkdtemp(prefix='.staging-', dir=str(output)))
    os.chmod(temp, 0o700)
    target = temp / 'working.sqlite'
    try:
        src = ro(source, immutable=True)
        dest = sqlite3.connect(str(target), timeout=30)
        try:
            src.backup(dest, pages=4096, sleep=.05)
        finally:
            dest.close(); src.close()
        os.chmod(target, 0o600)
        if ((wal.exists() and wal.stat().st_size) or source.stat().st_size != st.st_size
                or sha256(source) != src_hash):
            raise ContinuationError('源快照在复制期间发生变化')
        if producer.read_protocol(target) != cfg:
            raise ContinuationError('复制后的协议绑定不匹配')
        db = sqlite3.connect(str(target), timeout=30, isolation_level=None)
        try:
            if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                raise ContinuationError('复制后的数据库完整性检查失败')
            db.execute('BEGIN IMMEDIATE')
            groups = db.execute('SELECT kind,state,COUNT(*) FROM jobs GROUP BY kind,state').fetchall()
            if not groups or any(k not in VALID_KINDS or s not in VALID_STATES for k,s,n in groups):
                raise ContinuationError('快照包含无法识别的队列状态')
            if db.execute("SELECT COUNT(*) FROM jobs WHERE kind='review' AND NOT json_valid(payload)").fetchone()[0]:
                raise ContinuationError('审核任务 JSON 无效')
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 ('
                       'original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, '
                       'original_state TEXT NOT NULL, kind TEXT NOT NULL, '
                       'disposition TEXT NOT NULL, model TEXT NOT NULL)')
            ensure_retry_schema(db)
            stats = Counter()
            cursor = db.execute("SELECT id,kind,state,payload,created FROM jobs "
                                "WHERE state IN ('unknown','started') ORDER BY id")
            while True:
                rows = cursor.fetchmany(128)
                if not rows:
                    break
                for old_id, kind, state, payload_text, created in rows:
                    payload = json.loads(payload_text)
                    if not isinstance(payload, dict):
                        raise ContinuationError('任务内容结构无效')
                    attempt = job_retry_id(old_id)
                    disposition = 'new_attempt'
                    # If a later grade already exists, a new student response
                    # would collide with its deterministic sample identity.
                    if kind == 'student':
                        sid = payload.get('sample_id')
                        if not isinstance(sid, str) or not sid:
                            raise ContinuationError('学生样本身份无效')
                        if db.execute('SELECT 1 FROM jobs WHERE id=?',
                                      (pipeline.job_id('grade', sid),)).fetchone():
                            disposition = 'existing_grade_preserved'
                    model = cfg['student_model'] if kind == 'student' else GPT_MODEL
                    if disposition == 'new_attempt':
                        db.execute('INSERT INTO jobs(id,kind,payload,state,result,created,updated) '
                                   'VALUES(?,?,?,?,?,?,?)',
                                   (attempt, kind, payload_text, 'pending', None, created, time.time()))
                    else:
                        attempt = None
                    db.execute('INSERT INTO gpt_continuation_lineage_v1 VALUES(?,?,?,?,?,?)',
                               (old_id, attempt, state, kind, disposition, model))
                    stats[(kind, disposition)] += 1
            run = {'version': CONTINUATION, 'source_sha256': src_hash,
                   'api_model': GPT_MODEL, 'api_base': GPT_BASE,
                   'requested_reasoning_effort': {'generate_review_equivalence':'medium', 'grade':'low'},
                   'student_model': cfg['student_model'],
                   'policy': 'new jobs for ambiguous outcomes; original records retained',
                   'prioritize': 'self_generated reviews',
                   'adapter_sha256': adapter_sha256()}
            db.execute('INSERT INTO metadata(key,value) VALUES(?,?)',
                       ('gpt_continuation_v1', encode(run)))
            # The original queue has thousands of older author reviews. An
            # expression index prevents repeatedly scanning all of them when
            # selecting an own-generated review first.
            db.execute("CREATE INDEX gpt_self_review_priority_v1 ON jobs("
                       "state,json_extract(payload,'$.candidate.origin'),created,id) "
                       "WHERE kind='review'")
            db.commit()
            checkpoint = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
            if checkpoint and checkpoint[0] != 0:
                raise ContinuationError('续跑副本 WAL 未能完整检查点')
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
        finally:
            db.close()
        target_wal = Path(str(target) + '-wal')
        if target_wal.exists() and target_wal.stat().st_size:
            raise ContinuationError('续跑副本 WAL 未清空，未发布')
        (temp / 'config.json').write_bytes(config_path.read_bytes())
        os.chmod(temp / 'config.json', 0o600)
        (temp / 'manifest.json').write_text(json.dumps(run, ensure_ascii=False, indent=2)+'\n')
        os.chmod(temp / 'manifest.json', 0o600)
        for name in ('working.sqlite', 'config.json', 'manifest.json'):
            os.link(str(temp / name), str(output / name))
        shutil.rmtree(str(temp))
        print('续跑副本已准备；原快照和原未决记录保留。', flush=True)
        for (kind, disposition), number in sorted(stats.items()):
            print('%s | %s | %d' % (kind, disposition, number), flush=True)
    except BaseException:
        if temp.exists():
            shutil.rmtree(str(temp))
        try:
            os.rmdir(str(output))
        except OSError:
            pass  # Preserve anything already published or created by others.
        raise


class SelfReviewFirstStore(Store):
    """Reuse original fairness while prioritizing self-generated reviews."""
    def __init__(self, path):
        super().__init__(path)
        self.remote_student = remote_student_manifest()
        with self.connect() as db:
            ensure_retry_schema(db)
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT value FROM metadata WHERE key='bf16_student_backend_v1'").fetchone()
            if self.remote_student is not None:
                encoded = encode(self.remote_student)
                if row is not None and row[0] != encoded:
                    raise ContinuationError('远端学生清单绑定已变化')
                if row is None:
                    db.execute("INSERT INTO metadata(key,value) VALUES('bf16_student_backend_v1',?)", (encoded,))
            elif row is not None:
                raise ContinuationError('此工作库已绑定远端学生清单')
            db.commit()

    def claim(self, kinds):
        if self.remote_student is not None and remote_student_manifest() != self.remote_student:
            raise ContinuationError('远端学生清单在运行中发生变化')
        if frozenset(kinds) == frozenset(('student',)):
            with self.connect() as db:
                db.execute('BEGIN IMMEDIATE')
                if self.remote_student is not None:
                    protocol = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
                    if not protocol or json.loads(protocol[0]).get('student_model') != self.remote_student['manifest']['model']:
                        raise ContinuationError('远端模型别名与队列协议不符')
                now = time.time()
                row = db.execute("SELECT id,kind,payload FROM jobs WHERE kind='student' AND state='pending' "
                    "AND NOT EXISTS (SELECT 1 FROM gpt_transient_retries_v1 t WHERE t.retry_job_id=jobs.id "
                    "AND t.not_before>?) ORDER BY created,id LIMIT 1", (now,)).fetchone()
                if row:
                    db.execute("UPDATE jobs SET state='started',updated=? WHERE id=?", (now, row[0]))
                db.commit()
            return (row[0],row[1],json.loads(row[2])) if row else None
        if frozenset(kinds) != _API_KINDS:
            return super().claim(kinds)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            now = time.time()
            db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)',
                       ('__api_fair_cursor_v1__', '0'))
            cursor = int(db.execute('SELECT value FROM metadata WHERE key=?',
                                    ('__api_fair_cursor_v1__',)).fetchone()[0])
            if not 0 <= cursor < len(_API_CYCLE):
                raise ValueError('invalid API scheduler cursor')
            row = None
            tried = set()
            for offset in range(len(_API_CYCLE)):
                index = (cursor + offset) % len(_API_CYCLE)
                kind = _API_CYCLE[index]
                if kind in tried:
                    continue
                tried.add(kind)
                if kind == 'review':
                    row = db.execute("SELECT id,kind,payload FROM jobs WHERE kind='review' AND state=? "
                        "AND json_extract(payload,'$.candidate.origin')='self_generated' "
                        "AND NOT EXISTS (SELECT 1 FROM gpt_transient_retries_v1 t "
                        "WHERE t.retry_job_id=jobs.id AND t.not_before>?) "
                        "ORDER BY created,id LIMIT 1", ('pending',now)).fetchone()
                if row is None:
                    row = db.execute('SELECT id,kind,payload FROM jobs WHERE kind=? AND state=? '
                                     'AND NOT EXISTS (SELECT 1 FROM gpt_transient_retries_v1 t '
                                     'WHERE t.retry_job_id=jobs.id AND t.not_before>?) '
                                     'ORDER BY created,id LIMIT 1', (kind,'pending',now)).fetchone()
                if row is not None:
                    db.execute('UPDATE metadata SET value=? WHERE key=?',
                               (str((index + 1) % len(_API_CYCLE)), '__api_fair_cursor_v1__'))
                    break
            if row:
                db.execute("UPDATE jobs SET state='started',updated=? WHERE id=?", (now,row[0]))
            db.commit()
        return (row[0],row[1],json.loads(row[2])) if row else None

    def finish(self, job_id, result, children=(), state='done'):
        """Record provenance even when a local request ended as unknown."""
        if state not in ('done','unknown','rejected'):
            raise ValueError('invalid terminal state')
        if not isinstance(result,dict):
            raise ValueError('result must be an object')
        changed = False
        if self.remote_student is not None:
            try:
                changed = remote_student_manifest() != self.remote_student
            except (ContinuationError, OSError):
                changed = True
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT kind,state,payload FROM jobs WHERE id=?',(job_id,)).fetchone()
            if not row or row[1] != 'started':
                raise ValueError('job is not started')
            kind = row[0]
            if changed and kind == 'student':
                # A service identity change during an in-flight request must
                # not discard its response or create a grade for ambiguous work.
                result = {'error_type':'BackendManifestChanged', 'reason':'backend_manifest_changed',
                          'uncommitted_result':result}
                state, children = 'unknown', ()
            result = dict(result)
            record = {'stage':kind, 'worker_python':sys.version.split()[0],
                      'worker_hostname':socket.gethostname(),
                      'adapter_sha256':adapter_sha256(), 'recorded_unix':time.time()}
            if kind == 'student':
                protocol = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
                frozen = json.loads(protocol[0])
                record.update({'provider':'local_vllm', 'requested_model':frozen['student_model'],
                               'endpoint':frozen['student_base'],
                               'requested_sampling':pipeline.PARAMS,
                               'service_revision':'not_independently_verified'})
                if self.remote_student is not None:
                    remote = self.remote_student['manifest']
                    if frozen['student_model'] != remote['model']:
                        raise ContinuationError('远端模型别名与队列协议不符')
                    record.update({'provider':'local_vllm_bf16', 'student_hostname':remote['hostname'],
                                   'student_address':remote['address'], 'backend_manifest_sha256':self.remote_student['sha256'],
                                   'vllm_version':remote['vllm_version'], 'precision':remote['precision'],
                                   'gpu_indices':remote['gpu_indices'], 'model_path':remote['model_path'],
                                   'config_sha256':remote['config_sha256'], 'tokenizer_sha256':remote['tokenizer_sha256'],
                                   'tokenizer_config_sha256':remote['tokenizer_config_sha256'],
                                   'weights_sha256_manifest':remote['weights_sha256_manifest']})
            elif kind == 'grade' and result.get('basis') == 'truncated_output':
                record.update({'provider':'local_truncation_rule', 'requested_model':None,
                               'requested_reasoning_effort':None})
            elif kind in _API_KINDS:
                meta = result.get('meta')
                record.update({'provider':'agnes_direct', 'endpoint':GPT_BASE,
                               'requested_model':GPT_MODEL,
                               'requested_reasoning_effort':None,
                               'actual_model':meta.get('model') if isinstance(meta,dict) else None})
            else:
                raise ValueError('unknown execution kind')
            result['_continuation_execution'] = record
            for child in children:
                self.enqueue_in(db,*child)
            now = time.time()
            db.execute('UPDATE jobs SET state=?,result=?,updated=? WHERE id=?',
                       (state,encode(result),now,job_id))
            is_student_transient = kind == 'student' and transient_error(result)
            if (state == 'unknown' and ((kind in _API_KINDS
                    and (transient_error(result) or format_error(result))) or is_student_transient)):
                previous = db.execute('SELECT root_job_id,attempt_no FROM gpt_transient_retries_v1 '
                                      'WHERE retry_job_id=?',(job_id,)).fetchone()
                if previous:
                    root, attempt = previous[0], previous[1] + 1
                else:
                    old = db.execute('SELECT original_job_id FROM gpt_continuation_lineage_v1 '
                                     'WHERE attempt_job_id=?',(job_id,)).fetchone()
                    bf16 = db.execute('SELECT root_job_id FROM bf16_agnes_retry_v1 '
                                      'WHERE attempt_job_id=?',(job_id,)).fetchone()
                    root = bf16[0] if bf16 else (old[0] if old else job_id)
                    previous_attempt = db.execute('SELECT MAX(attempt_no) FROM gpt_transient_retries_v1 '
                                                  'WHERE root_job_id=?',(root,)).fetchone()[0]
                    attempt = (previous_attempt or 0) + 1
                # Do not launch another attempt if the same logical task has
                # already resolved or another attempt is active.
                related = db.execute('SELECT id,state FROM jobs WHERE id=? OR id IN '
                    '(SELECT attempt_job_id FROM gpt_continuation_lineage_v1 WHERE original_job_id=?) '
                    'OR id IN (SELECT retry_job_id FROM gpt_transient_retries_v1 WHERE root_job_id=?) '
                    'OR id IN (SELECT attempt_job_id FROM bf16_agnes_retry_v1 WHERE root_job_id=?)',
                    (root,root,root,root)).fetchall()
                # Count only this continuation's GPT format failures, not an
                # unknown inherited from the original Agnes snapshot.  The
                # current failed attempt is already persisted in this same
                # transaction; three retries means at most four failures.
                format_failures = 0
                if format_error(result):
                    for related_id, related_state in related:
                        if related_state != 'unknown':
                            continue
                        raw = db.execute('SELECT result FROM jobs WHERE id=?', (related_id,)).fetchone()
                        if not raw or not raw[0]:
                            continue
                        try:
                            prior = json.loads(raw[0])
                        except (TypeError, ValueError):
                            continue
                        provider = prior.get('_continuation_execution') if isinstance(prior,dict) else None
                        if isinstance(provider,dict) and provider.get('provider') == 'agnes_direct' and format_error(prior):
                            format_failures += 1
                # Never create another answer when any grade already exists
                # for this frozen sample identity, even if that grade is unknown.
                student_grade_exists = False
                if kind == 'student':
                    payload = json.loads(row[2]); sid = payload.get('sample_id')
                    if not isinstance(sid, str) or not sid:
                        raise ValueError('student sample identity missing')
                    student_grade_exists = bool(db.execute('SELECT 1 FROM jobs WHERE id=?',
                        (pipeline.job_id('grade', sid),)).fetchone())
                if (not student_grade_exists and format_failures <= FORMAT_RETRY_LIMIT
                        and not any(jid != job_id and status in ('done','rejected','pending','started')
                                    for jid,status in related)):
                    new_id = transient_retry_id(root,attempt)
                    not_before = now + min(60 * (2 ** min(attempt - 1, 6)), 3600)
                    db.execute('INSERT INTO gpt_transient_retries_v1 VALUES (?,?,?,?,?)',
                               (new_id,root,job_id,attempt,not_before))
                    db.execute('INSERT INTO jobs(id,kind,payload,state,result,created,updated) '
                               'VALUES(?,?,?,?,?,?,?)',
                               (new_id,kind,row[2],'pending',None,now,now))
            db.commit()

def install_gpt_adapter():
    """Route only pipeline LLM calls; returned metadata reports GPT honestly."""
    original = pipeline.api_message
    original_request = pipeline.request_json
    def local_request(url, body, key, **kwargs):
        if url not in (GPT_BASE + '/chat/completions', 'http://127.0.0.1:18761/v1/chat/completions'):
            raise ContinuationError('外部 API 不在允许列表中')
        return original_request(url, body, key, **kwargs)
    def local_gpt(base, key, model, prompt, **kwargs):
        if base.rstrip('/') != GPT_BASE or model != GPT_MODEL:
            raise ContinuationError('Agnes API 地址或模型与协议不符')
        value, meta = original(base, key, model, prompt, **kwargs)
        meta['continuation_provider'] = CONTINUATION
        meta['requested_reasoning_effort'] = None
        if getattr(_receipt_context, 'active', False):
            # api_message already redacts the supplied key.  Store the receipt
            # only in this worker thread until this one pipeline stage ends.
            _receipt_context.receipt = meta
        return value, meta
    pipeline.request_json = local_request
    pipeline.api_message = local_gpt
    for name in ('generate', 'review', 'equivalence', 'grade'):
        stage = getattr(pipeline, name)
        if getattr(stage, '_gpt_receipt_wrapper', False):
            continue
        def wrap_stage(fn):
            @wraps(fn)
            def wrapped(*args, **kwargs):
                _receipt_context.active = True
                _receipt_context.receipt = None
                try:
                    return fn(*args, **kwargs)
                except pipeline.UnknownOutcome as exc:
                    receipt = getattr(_receipt_context, 'receipt', None)
                    if exc.receipt is None and receipt is not None:
                        exc.receipt = receipt
                    raise
                finally:
                    # Never let the next job inherit this job's response.
                    del _receipt_context.receipt
                    del _receipt_context.active
            wrapped._gpt_receipt_wrapper = True
            return wrapped
        setattr(pipeline, name, wrap_stage(stage))


class ModuleRouter:
    """Reuse the existing retry supervisor and replace only its two child entrypoints."""
    def __init__(self, subprocess_module):
        self.module = subprocess_module

    def __getattr__(self, name):
        return getattr(self.module, name)

    def Popen(self, args, *positional, **kwargs):
        command = list(args)
        for i in range(len(command)-1):
            if command[i] == '-m' and command[i+1] == 'stream_train.api_adaptive_external':
                command[i+1:i+2] = ['stream_train.gpt_continuation', '_api_worker']
                break
            if command[i] == '-m' and command[i+1] == 'stream_train.agnes_protocol_probe':
                command[i+1:i+2] = ['stream_train.gpt_continuation', '_probe']
                break
        return self.module.Popen(command, *positional, **kwargs)


def show_status(db_path, full=False):
    path = Path(db_path)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise ContinuationError('续跑数据库路径无效')
    db = ro(path.resolve())
    try:
        if not db.execute("SELECT 1 FROM metadata WHERE key='gpt_continuation_v1'").fetchone():
            raise ContinuationError('不是 GPT 续跑数据库')
        rows = db.execute('SELECT kind,state,COUNT(*) FROM jobs GROUP BY kind,state').fetchall()
        totals = {(kind,state): count for kind,state,count in rows}
        print('| 阶段 | 待处理 | 进行中 | 已完成 | 已拒绝 | 未决 |')
        print('|---|---:|---:|---:|---:|---:|')
        for kind, label in (('generate','出题'),('review','审核'),('equivalence','答案核对'),
                            ('student','学生作答'),('grade','判分')):
            values = [totals.get((kind,state),0) for state in
                      ('pending','started','done','rejected','unknown')]
            print('| %s | %s |' % (label,' | '.join(str(v) for v in values)))
        own = db.execute("SELECT state,COUNT(*) FROM jobs WHERE kind='review' "
                         "AND json_extract(payload,'$.candidate.origin')='self_generated' "
                         "GROUP BY state").fetchall()
        own = dict(own)
        print('自生成题审核：待处理=%d，进行中=%d，已完成=%d，拒绝=%d，未决=%d' %
              tuple(own.get(s,0) for s in ('pending','started','done','rejected','unknown')))
        rows = db.execute('SELECT j.state,COUNT(*) FROM gpt_continuation_lineage_v1 l '
                          'JOIN jobs j ON l.attempt_job_id=j.id GROUP BY j.state').fetchall()
        values = dict(rows)
        print('原未决/在途的独立新尝试：待处理=%d，进行中=%d，已完成=%d，拒绝=%d，未决=%d' %
              tuple(values.get(s,0) for s in ('pending','started','done','rejected','unknown')))
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpt_transient_retries_v1'").fetchone():
            delayed = db.execute("SELECT COUNT(*) FROM gpt_transient_retries_v1 t JOIN jobs j "
                                 "ON j.id=t.retry_job_id WHERE j.state='pending' AND t.not_before>?",
                                 (time.time(),)).fetchone()[0]
            print('临时故障退避中：%d（已计入待处理）。' % delayed)
        retained = db.execute("SELECT COUNT(*) FROM gpt_continuation_lineage_v1 "
                              "WHERE disposition='existing_grade_preserved'").fetchone()[0]
        if retained:
            print('后续判分已存在、保留核查的学生任务：%d' % retained)
        print('原未决记录保留在队列中，未决总数因此包含历史记录；单位是任务。')
        if full:
            # A candidate is complete only when all 16 distinct sample IDs
            # have a definite grade and none have contradictory definite grades.
            protocol = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
            namespace = json.loads(protocol[0]).get('namespace') if protocol else None
            if not isinstance(namespace, str) or not namespace:
                raise ContinuationError('缺少冻结样本命名空间')
            def valid_sample(candidate_id, question, index, sample_id):
                if (not isinstance(candidate_id, str) or not candidate_id or
                    not isinstance(question, str) or not question or
                    type(index) is not int or not 0 <= index < 16 or
                    not isinstance(sample_id, str)):
                    return 0
                expected = pipeline.sample_id(namespace,
                    {'candidate_id': candidate_id, 'question': question}, index)
                return int(sample_id == expected)
            db.create_function('gpt_valid_sample', 4, valid_sample, deterministic=True)
            db.create_function('gpt_question_sha256',1,
                lambda value: hashlib.sha256(value.encode('utf-8')).hexdigest()
                if isinstance(value,str) and value else None, deterministic=True)
            sql = '''WITH samples AS (
              SELECT json_extract(payload,'$.source.source_id') AS source_id,
                     json_extract(payload,'$.candidate.candidate_id') AS candidate_id,
                     json_extract(payload,'$.candidate.origin') AS origin,
                     gpt_question_sha256(json_extract(payload,'$.candidate.question')) AS question_hash,
                     json_extract(payload,'$.sample_id') AS sample_id,
                     MIN(CASE WHEN json_type(payload,'$.sample_index')='integer' THEN
                         gpt_valid_sample(json_extract(payload,'$.candidate.candidate_id'),
                         json_extract(payload,'$.candidate.question'),
                         json_extract(payload,'$.sample_index'),
                         json_extract(payload,'$.sample_id')) ELSE 0 END) AS identity_valid,
                     MAX(CASE WHEN state='done' AND json_type(payload,'$.student.text')='text'
                              AND json_extract(payload,'$.student.finish_reason') IN ('stop','length')
                              AND json_extract(result,'$.decision')='correct' THEN 1 ELSE 0 END) AS yes,
                     MAX(CASE WHEN state='done' AND json_type(payload,'$.student.text')='text'
                              AND json_extract(payload,'$.student.finish_reason') IN ('stop','length')
                              AND json_extract(result,'$.decision')='incorrect' THEN 1 ELSE 0 END) AS no
              FROM jobs WHERE kind='grade' AND json_valid(payload)
              GROUP BY source_id,candidate_id,origin,question_hash,sample_id
            ), candidates AS (
              SELECT source_id,candidate_id,origin,question_hash,COUNT(*) AS n,
                     SUM(CASE WHEN yes+no>0 THEN 1 ELSE 0 END) AS graded,
                     SUM(CASE WHEN identity_valid=0 THEN 1 ELSE 0 END) AS invalid,
                     SUM(CASE WHEN yes=1 AND no=1 THEN 1 ELSE 0 END) AS conflicts
              FROM samples WHERE source_id IS NOT NULL AND candidate_id IS NOT NULL
                 AND question_hash IS NOT NULL
              GROUP BY source_id,candidate_id,origin,question_hash
            ) SELECT origin,COUNT(*),COUNT(DISTINCT source_id) FROM candidates
              WHERE n=16 AND graded=16 AND conflicts=0 AND invalid=0 GROUP BY origin'''
            rows = db.execute(sql).fetchall()
            print('| 来源类型 | 完整候选题 | 有完整候选的来源 |')
            print('|---|---:|---:|')
            mapping = {'self_generated':'自生成','paper_transfer':'作者迁移题'}
            for origin, candidates, sources in rows:
                print('| %s | %d | %d |' % (mapping.get(origin,'其他'),candidates,sources))
            print('完整：16 个不同样本身份符合冻结命名空间与题面，均有明确且无冲突的判分；可能包含原模型与 GPT 判分，不等于题目质量已核验。')
    finally:
        db.close()


def command_option(args, name):
    values = []
    for index, item in enumerate(args):
        if item == name and index + 1 < len(args):
            values.append(args[index+1])
        elif item.startswith(name + '='):
            values.append(item[len(name)+1:])
    if len(values) != 1:
        raise ContinuationError('续跑命令缺少唯一数据库或配置路径')
    return Path(values[0])


def validate_working(args):
    db_path, config = command_option(args,'--db'), command_option(args,'--config')
    if (not db_path.is_absolute() or db_path.is_symlink() or not db_path.is_file()
            or not config.is_absolute() or not config.is_file()):
        raise ContinuationError('续跑数据库或配置路径无效')
    db_path = db_path.resolve()
    cfg = app.config(config)
    if producer.read_protocol(db_path) != cfg:
        raise ContinuationError('续跑数据库协议不匹配')
    db = ro(db_path)
    try:
        row = db.execute("SELECT value FROM metadata WHERE key='bf16_agnes_migration_v1'").fetchone()
        run = json.loads(row[0]) if row else {}
        if (run.get('version') != CONTINUATION or run.get('api_model') != GPT_MODEL
                or run.get('api_base') != GPT_BASE or run.get('adapter_sha256') != sha256(__file__)):
            raise ContinuationError('续跑适配器或模型绑定不匹配')
    finally:
        db.close()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--source-db', required=True)
    prep.add_argument('--config', required=True)
    prep.add_argument('--output-dir', required=True)
    status = commands.add_parser('status')
    status.add_argument('--db', required=True)
    status.add_argument('--full', action='store_true', help='扫描全部判分并统计完整候选')
    commands.add_parser('_api_worker', add_help=False)
    commands.add_parser('_probe', add_help=False)
    commands.add_parser('_student_worker', add_help=False)
    commands.add_parser('supervise', add_help=False)
    args, rest = parser.parse_known_args()
    try:
        if args.command == 'prepare':
            if rest:
                raise ContinuationError('参数无法识别')
            raise ContinuationError('请先通过专用迁移工具从快照创建独立副本')
        if args.command == 'status':
            if rest:
                raise ContinuationError('参数无法识别')
            show_status(args.db,args.full)
            return 0
        if args.command in ('_api_worker','_probe'):
            if args.command == '_api_worker':
                validate_working(rest)
            install_gpt_adapter()
            sys.argv = [sys.argv[0]] + rest
            if args.command == '_api_worker':
                producer.Store = SelfReviewFirstStore
                return producer.main()
            return synthetic_probe.main()
        if args.command == '_student_worker':
            validate_working(rest)
            app.Store = SelfReviewFirstStore
            sys.argv = [sys.argv[0]] + rest
            return app.main()
        if args.command == 'supervise':
            validate_working(rest)
            sys.argv = [sys.argv[0]] + rest
            retry.subprocess = ModuleRouter(retry.subprocess)
            return retry.main()
    except (ContinuationError, OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        print('续跑准备或启动失败；源数据保持不变。', file=sys.stderr)
        return 1
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
