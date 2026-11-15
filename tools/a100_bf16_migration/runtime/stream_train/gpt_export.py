"""Read-only, provenance-preserving JSONL export for GPT continuation queues.

Each candidate record contains every student and grade attempt. Other pipeline
jobs are exported separately, so pending and unknown upstream receipts remain
available. No selection is made when answer or grading attempts conflict.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from urllib.parse import quote

from stream_train import pipeline


class ExportError(Exception):
    pass


# Sixteen samples normally yield 32 jobs, plus a small number of retries.
# Stop safely on a corrupt or unexpectedly huge candidate rather than hold an
# unbounded amount of raw response data in the exporter process.
MAX_JOBS_PER_CANDIDATE = 1024


def _json(value):
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return {'invalid_json_raw': value}


def _fingerprint(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def _retry_model(kind, student_model, attempt_result, fallback=None):
    """Attribute each retry from its own receipt, never from its parent."""
    if kind == 'student':
        return student_model, 'student_protocol'
    parsed = _json(attempt_result)
    record = parsed.get('_continuation_execution') if isinstance(parsed, dict) else None
    if isinstance(record, dict):
        for name in ('requested_model', 'actual_model'):
            model = record.get(name)
            if isinstance(model, str) and model:
                return model, 'attempt_execution'
    if isinstance(fallback, str) and fallback:
        return fallback, 'migration_protocol'
    return None, 'unknown'


def _lineages(db):
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpt_continuation_lineage_v1'").fetchone()
    if not exists:
        raise ExportError('missing continuation lineage')
    index = {}
    for row in db.execute('SELECT original_job_id,attempt_job_id,original_state,kind,disposition,model FROM gpt_continuation_lineage_v1'):
        item = dict(zip(('original_job_id','attempt_job_id','original_state','kind','disposition','model'), row))
        index.setdefault(row[0], []).append(item)
        if row[1]:
            index.setdefault(row[1], []).append(item)
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpt_transient_retries_v1'").fetchone():
        protocol_row = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
        protocol = _json(protocol_row[0]) if protocol_row else {}
        student_model = protocol.get('student_model') if isinstance(protocol,dict) else None
        for root, parent, attempt, number, due, kind, parent_result, attempt_result, parent_id in db.execute(
                'SELECT t.root_job_id,t.parent_job_id,t.retry_job_id,t.attempt_no,t.not_before,j.kind,p.result,j.result,p.id '
                'FROM gpt_transient_retries_v1 t LEFT JOIN jobs j ON j.id=t.retry_job_id '
                'LEFT JOIN jobs p ON p.id=t.parent_job_id'):
            if kind is None or parent_id is None:
                raise ExportError('missing technical retry or parent job')
            parsed = _json(parent_result)
            model, model_source = _retry_model(kind, student_model, attempt_result)
            item = {'original_job_id':root,'attempt_job_id':attempt,'parent_job_id':parent,
                    'attempt_no':number,'not_before':due,'kind':kind,
                    'disposition':'technical_retry','retry_reason':parsed.get('reason') if isinstance(parsed,dict) else None,
                    'model':model, 'model_source':model_source}
            index.setdefault(root,[]).append(item)
            index.setdefault(attempt,[]).append(item)
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bf16_agnes_retry_v1'").fetchone():
        protocol_row = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
        migration_row = db.execute("SELECT value FROM metadata WHERE key='bf16_agnes_migration_v1'").fetchone()
        protocol = _json(protocol_row[0]) if protocol_row else {}
        migration = _json(migration_row[0]) if migration_row else {}
        student_model = protocol.get('student_model') if isinstance(protocol,dict) else None
        agnes_model = migration.get('api_model') if isinstance(migration,dict) else None
        if not isinstance(agnes_model, str) or not agnes_model:
            raise ExportError('BF16 migration model binding missing')
        for root, parent, attempt, kind, created, attempt_kind, attempt_result, parent_id, root_id in db.execute(
                'SELECT t.root_job_id,t.parent_job_id,t.attempt_job_id,t.kind,t.created_unix,j.kind,j.result,p.id,r.id '
                'FROM bf16_agnes_retry_v1 t LEFT JOIN jobs j ON j.id=t.attempt_job_id '
                'LEFT JOIN jobs p ON p.id=t.parent_job_id LEFT JOIN jobs r ON r.id=t.root_job_id'):
            if attempt_kind != kind or parent_id is None or root_id is None:
                raise ExportError('missing or mismatched BF16 retry job')
            # A not-yet-run migration attempt's requested model is fixed by
            # the imported Agnes protocol; keep that distinct from a receipt.
            model, model_source = _retry_model(kind, student_model, attempt_result, agnes_model)
            item = {'original_job_id':root, 'attempt_job_id':attempt, 'parent_job_id':parent,
                    'kind':kind, 'created_unix':created, 'disposition':'bf16_agnes_unresolved_retry',
                    'model':model, 'model_source':model_source}
            index.setdefault(root,[]).append(item)
            index.setdefault(attempt,[]).append(item)
    return index


def _canonical(job, sample_id):
    expected = ('student:' + sample_id if job['kind'] == 'student'
                else pipeline.job_id('grade', sample_id))
    if job['id'] == expected:
        return True
    return any(item.get('original_job_id') == expected and item.get('attempt_job_id') == job['id']
               and item.get('kind') == job['kind'] for item in job['lineage'])


def _response(value):
    if not isinstance(value, dict):
        return None
    text, finish = value.get('text'), value.get('finish_reason')
    if not isinstance(text, str) or finish not in ('stop', 'length'):
        return None
    return (text, finish)


def resolve_sample(namespace, candidate, sample_index, sample_id, attempts):
    """Resolve only a valid sample with one unambiguous answer and verdict."""
    flags = set()
    expected = (isinstance(sample_index, int) and not isinstance(sample_index, bool)
                and 0 <= sample_index < 16 and isinstance(sample_id, str)
                and sample_id == pipeline.sample_id(namespace, candidate, sample_index))
    if not expected:
        flags.add('invalid_sample_identity')
    if expected and any(job['payload'].get('seed') != int(sample_id[:8], 16) for job in attempts):
        flags.add('invalid_sample_seed')
    if expected and any(not _canonical(job, sample_id) for job in attempts):
        flags.add('unlinked_job_identity')
    if any(job['state'] in ('pending', 'started') for job in attempts):
        flags.add('attempt_in_progress')
    students, grades = set(), set()
    malformed = False
    for job in attempts:
        if job['kind'] != 'student' or job['state'] != 'done':
            continue
        answer = _response(job['result'])
        if answer is None:
            malformed = True
        else:
            students.add(answer)
    if len(students) > 1:
        flags.add('different_student_answers')
    chosen_answer = next(iter(students)) if len(students) == 1 else None
    for job in attempts:
        if job['kind'] != 'grade' or job['state'] != 'done':
            continue
        value = job['result']
        decision = value.get('decision') if isinstance(value, dict) else None
        graded_answer = _response(job['payload'].get('student'))
        if decision not in ('correct', 'incorrect') or graded_answer is None:
            malformed = True
            continue
        if chosen_answer is None:
            flags.add('orphan_grade')
        elif graded_answer != chosen_answer:
            flags.add('grade_answer_mismatch')
        grades.add(decision)
    if len(grades) > 1:
        flags.add('conflicting_decisions')
    if chosen_answer is not None and chosen_answer[1] == 'length' and 'correct' in grades:
        flags.add('truncated_marked_correct')
    if malformed:
        flags.add('invalid_done_record')
    if flags:
        state = 'conflict' if flags & {'different_student_answers','conflicting_decisions','grade_answer_mismatch','unlinked_job_identity','truncated_marked_correct'} else 'unresolved'
        decision = None
    elif chosen_answer is not None and len(grades) == 1:
        state, decision = 'resolved', next(iter(grades))
    else:
        state, decision = 'unresolved', None
    return {'sample_index':sample_index, 'sample_id':sample_id, 'status':state,
            'decision':decision, 'issues':sorted(flags), 'attempts':attempts}


def resolve_candidate(namespace, jobs):
    first = jobs[0]['payload']
    source, candidate = first['source'], first['candidate']
    sources = {_fingerprint(j['payload']['source']) for j in jobs}
    candidates = {_fingerprint(j['payload']['candidate']) for j in jobs}
    issues = []
    if len(sources) > 1:
        issues.append('source_metadata_conflict')
    if len(candidates) > 1:
        issues.append('candidate_metadata_conflict')
    groups = {}
    for job in jobs:
        p = job['payload']
        # The query orders these rows, but insertion order is enough here.
        index, sample_id = p.get('sample_index'), p.get('sample_id')
        key = (_fingerprint(index), _fingerprint(sample_id))
        groups.setdefault(key, [index, sample_id, []])[2].append(job)
    samples = [resolve_sample(namespace, candidate, *item) for item in groups.values()]
    valid_indexes = {s['sample_index'] for s in samples
                     if isinstance(s['sample_index'], int) and not isinstance(s['sample_index'], bool)}
    complete = (not issues and len(samples) == 16 and valid_indexes == set(range(16))
                and all(s['status'] == 'resolved' for s in samples))
    counts = {k:sum(s['status'] == k for s in samples) for k in ('resolved','unresolved','conflict')}
    return {'type':'candidate', 'namespace':namespace, 'source':source, 'candidate':candidate,
            'question_sha256':hashlib.sha256(candidate['question'].encode()).hexdigest(),
            'complete':complete, 'known_n':counts['resolved'],
            'correct':sum(s['decision'] == 'correct' for s in samples),
            'pass_rate':sum(s['decision'] == 'correct' for s in samples) / 16 if complete else None,
            'issues':issues, 'sample_counts':counts, 'samples':samples}


def export(db_path, output_path):
    db_path, output_path = Path(db_path), Path(output_path)
    if (not db_path.is_absolute() or not output_path.is_absolute() or db_path.is_symlink()
            or not db_path.is_file() or output_path.exists() or output_path.is_symlink()
            or not output_path.parent.is_dir()):
        raise ExportError('input or output path invalid')
    db = sqlite3.connect('file:' + quote(str(db_path), safe='/') + '?mode=ro', uri=True, timeout=30)
    db.execute('PRAGMA query_only=ON')
    staging = None
    try:
        db.execute('BEGIN')
        protocol = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
        continuation = db.execute("SELECT value FROM metadata WHERE key='gpt_continuation_v1'").fetchone()
        cfg = json.loads(protocol[0]) if protocol else {}
        namespace = cfg.get('namespace')
        if not continuation or not isinstance(namespace, str) or not namespace:
            raise ExportError('continuation protocol missing')
        lineage = _lineages(db)
        fd, tmp = tempfile.mkstemp(prefix='.gpt-export-', suffix='.partial', dir=str(output_path.parent))
        staging = Path(tmp)
        os.fchmod(fd, 0o600)
        counts = {'candidates':0, 'complete':0, 'malformed_jobs':0, 'upstream_jobs':0}
        def write(out, value):
            out.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')
        def job(row):
            jid, kind, state, payload, result, created, updated = row
            return {'id':jid, 'kind':kind, 'state':state, 'payload':_json(payload),
                    'result':_json(result), 'created_unix':created, 'updated_unix':updated,
                    'lineage':lineage.get(jid, [])}
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            for row in db.execute("SELECT id,kind,state,payload,result,created,updated FROM jobs WHERE kind NOT IN ('student','grade') ORDER BY id"):
                write(out, {'type':'upstream_job', 'job':job(row)})
                counts['upstream_jobs'] += 1
            # Sort keys and IDs only. Fetch the full payload by primary key to
            # avoid placing multi-gigabyte raw receipts in SQLite's sorter.
            rows = db.execute('''SELECT id FROM jobs WHERE kind IN ('student','grade')
                ORDER BY CASE WHEN json_valid(payload) THEN json_extract(payload,'$.source.source_id') END,
                  CASE WHEN json_valid(payload) THEN json_extract(payload,'$.candidate.candidate_id') END,
                  CASE WHEN json_valid(payload) THEN json_extract(payload,'$.candidate.origin') END,
                  CASE WHEN json_valid(payload) THEN json_extract(payload,'$.candidate.question') END,
                  id''')
            current_key, candidate_jobs = None, []
            def flush():
                if candidate_jobs:
                    record = resolve_candidate(namespace, candidate_jobs)
                    write(out,record)
                    counts['candidates'] += 1
                    counts['complete'] += int(record['complete'])
            lookup = db.cursor()
            for (jid,) in rows:
                item = job(lookup.execute('SELECT id,kind,state,payload,result,created,updated FROM jobs WHERE id=?', (jid,)).fetchone())
                p = item['payload']
                src = p.get('source') if isinstance(p,dict) else None
                cand = p.get('candidate') if isinstance(p,dict) else None
                keys = (src.get('source_id') if isinstance(src,dict) else None,
                        cand.get('candidate_id') if isinstance(cand,dict) else None,
                        cand.get('origin') if isinstance(cand,dict) else None,
                        cand.get('question') if isinstance(cand,dict) else None)
                if any(not isinstance(x,str) or not x for x in keys):
                    flush(); candidate_jobs=[]; current_key=None
                    write(out, {'type':'malformed_job', 'job':item})
                    counts['malformed_jobs'] += 1
                    continue
                if current_key is not None and keys != current_key:
                    flush(); candidate_jobs=[]
                current_key=keys
                if len(candidate_jobs) >= MAX_JOBS_PER_CANDIDATE:
                    raise ExportError('candidate exceeds safe in-memory job limit')
                candidate_jobs.append(item)
            flush()
            out.flush()
            os.fsync(out.fileno())
        db.commit()
        # Hard-link creation is atomic and refuses an existing destination.
        os.link(str(staging), str(output_path))
        staging.unlink()
        staging = None
        return counts
    finally:
        db.close()
        if staging is not None:
            staging.unlink(missing_ok=True)


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    try:
        result=export(args.db,args.output)
        print('导出完成：候选=%d，完整=%d，上游任务=%d，异常记录=%d。' %
              (result['candidates'],result['complete'],result['upstream_jobs'],result['malformed_jobs']))
        return 0
    except (ExportError, OSError, sqlite3.Error, ValueError, TypeError, KeyError):
        print('导出未完成，数据库未修改；请检查路径和队列结构。',file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
