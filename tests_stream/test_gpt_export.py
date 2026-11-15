import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from stream_train import gpt_continuation as continuation
from stream_train import gpt_export as export
from stream_train import pipeline
from stream_train.store import Store


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.db=self.root/'work.sqlite'
        self.store=Store(self.db)
        self.store.bind('protocol',{'namespace':'synthetic'})
        self.store.bind('gpt_continuation_v1',{'version':'local-gpt-continuation-v1'})
        with self.store.connect() as db:
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')
        self.source={'source_id':'source-1', 'problem':'synthetic source'}
        self.candidate={'candidate_id':'candidate-1','origin':'self_generated','question':'synthetic question','answer':'5'}

    def payload(self,index,student=None,candidate=None,source=None):
        candidate=candidate or self.candidate
        sample_id=pipeline.sample_id('synthetic',candidate,index)
        p={'source':source or self.source,'candidate':candidate,'sample_index':index,
           'sample_id':sample_id,'seed':int(sample_id[:8],16)}
        if student is not None:p['student']=student
        return p

    def insert(self,jid,kind,state,payload,result=None):
        self.store.enqueue(jid,kind,payload)
        with self.store.connect() as db:
            db.execute('UPDATE jobs SET state=?,result=? WHERE id=?',
                       (state,json.dumps(result) if result is not None else None,jid))

    def attempt(self,original,kind,payload,state,result):
        jid=continuation.job_retry_id(original)
        self.insert(jid,kind,state,payload,result)
        with self.store.connect() as db:
            db.execute('INSERT INTO gpt_continuation_lineage_v1 VALUES (?,?,?,?,?,?)',
                       (original,jid,'unknown',kind,'new_attempt','gpt'))
        return jid

    def add_sample(self,index, decision='correct', candidate=None, source=None):
        p=self.payload(index,candidate=candidate,source=source)
        response={'text':'answer 5','finish_reason':'stop'}
        self.insert('student:'+p['sample_id'],'student','done',p,response)
        g=dict(p,student=response)
        self.insert(pipeline.job_id('grade',p['sample_id']),'grade','done',g,{'decision':decision})
        return p,response,g

    def run_export(self):
        path=self.root/'export.jsonl'
        stats=export.export(self.db,path)
        return stats,[json.loads(line) for line in path.read_text().splitlines()]

    def test_unknown_old_grade_new_done_is_not_overwritten_and_old_receipt_retained(self):
        p=self.payload(0);student={'text':'answer 5','finish_reason':'stop'}
        self.insert('student:'+p['sample_id'],'student','done',p,student)
        g=dict(p,student=student);old=pipeline.job_id('grade',p['sample_id'])
        self.insert(old,'grade','unknown',g,{'reason':'http_429'})
        self.attempt(old,'grade',g,'done',{'decision':'correct','model':'gpt'})
        _,rows=self.run_export(); sample=rows[0]['samples'][0]
        self.assertEqual((sample['status'],sample['decision']),('resolved','correct'))
        self.assertEqual(len(sample['attempts']),3)
        self.assertTrue(any(a['state']=='unknown' and a['result']['reason']=='http_429' for a in sample['attempts']))
        self.assertTrue(any(a['lineage'] for a in sample['attempts']))

    def test_multiple_transient_attempts_resolve_with_all_receipts(self):
        p=self.payload(0);student={'text':'answer 5','finish_reason':'stop'}
        self.insert('student:'+p['sample_id'],'student','done',p,student)
        g=dict(p,student=student);root=pipeline.job_id('grade',p['sample_id'])
        self.insert(root,'grade','unknown',g,{'reason':'http_429'})
        first=self.attempt(root,'grade',g,'unknown',{'reason':'http_503'})
        second=continuation.transient_retry_id(root,1)
        self.insert(second,'grade','done',g,{'decision':'correct'})
        with self.store.connect() as db:
            continuation.ensure_retry_schema(db)
            db.execute('INSERT INTO gpt_transient_retries_v1 VALUES (?,?,?,?,?)',
                       (second,root,first,1,1060))
        _,rows=self.run_export();sample=rows[0]['samples'][0]
        self.assertEqual((sample['status'],sample['decision']),('resolved','correct'))
        self.assertEqual(len(sample['attempts']),4)
        self.assertTrue(any(a['id']==second and a['lineage'][0]['parent_job_id']==first
                            for a in sample['attempts']))

    def test_format_retry_preserves_receipt_and_reason_in_export(self):
        p=self.payload(0);student={'text':'5','finish_reason':'stop'}
        self.insert('student:'+p['sample_id'],'student','done',p,student)
        g=dict(p,student=student);root=pipeline.job_id('grade',p['sample_id'])
        self.insert(root,'grade','unknown',g,{'reason':'grade_schema','receipt':{'raw_response':'synthetic'}})
        attempt=continuation.transient_retry_id(root,1)
        self.insert(attempt,'grade','done',g,{'decision':'correct'})
        with self.store.connect() as db:
            continuation.ensure_retry_schema(db)
            db.execute('INSERT INTO gpt_transient_retries_v1 VALUES (?,?,?,?,?)',(attempt,root,root,1,1060))
        _,rows=self.run_export();sample=rows[0]['samples'][0]
        self.assertEqual((sample['status'],sample['decision']),('resolved','correct'))
        old=next(a for a in sample['attempts'] if a['id']==root)
        new=next(a for a in sample['attempts'] if a['id']==attempt)
        self.assertEqual(old['result']['receipt']['raw_response'],'synthetic')
        self.assertEqual(new['lineage'][0]['retry_reason'],'grade_schema')

    def test_unknown_old_student_new_done_and_bound_grade(self):
        p=self.payload(0);orig='student:'+p['sample_id'];response={'text':'5','finish_reason':'stop'}
        self.insert(orig,'student','unknown',p,{'reason':'timeout'})
        self.attempt(orig,'student',p,'done',response)
        g=dict(p,student=response);self.insert(pipeline.job_id('grade',p['sample_id']),'grade','done',g,{'decision':'incorrect'})
        _,rows=self.run_export();self.assertEqual(rows[0]['samples'][0]['decision'],'incorrect')

    def test_transient_student_retry_uses_student_model_and_preserves_receipt(self):
        p=self.payload(0);root='student:'+p['sample_id'];answer={'text':'5','finish_reason':'stop'}
        self.insert(root,'student','unknown',p,{'reason':'URLError','receipt':{'stage':'synthetic'}})
        attempt=continuation.transient_retry_id(root,1)
        self.insert(attempt,'student','done',p,answer)
        self.insert(pipeline.job_id('grade',p['sample_id']),'grade','done',dict(p,student=answer),{'decision':'correct'})
        with self.store.connect() as db:
            db.execute("UPDATE metadata SET value=? WHERE key='protocol'",(json.dumps({'namespace':'synthetic','student_model':'student-8b'}),))
            continuation.ensure_retry_schema(db)
            db.execute('INSERT INTO gpt_transient_retries_v1 VALUES (?,?,?,?,?)',(attempt,root,root,1,1060))
        _,rows=self.run_export();sample=rows[0]['samples'][0]
        self.assertEqual((sample['status'],sample['decision']),('resolved','correct'))
        new=next(a for a in sample['attempts'] if a['id']==attempt)
        self.assertEqual(new['lineage'][0]['model'],'student-8b')
        old=next(a for a in sample['attempts'] if a['id']==root)
        self.assertEqual(old['result']['receipt'],{'stage':'synthetic'})

    def test_conflicting_grades_remain_conflict_and_same_grades_agree(self):
        p,response,g=self.add_sample(0)
        old=pipeline.job_id('grade',p['sample_id']);new=self.attempt(old,'grade',g,'done',{'decision':'incorrect'})
        _,rows=self.run_export();s=rows[0]['samples'][0]
        self.assertEqual(s['status'],'conflict');self.assertIsNone(s['decision']);self.assertIn('conflicting_decisions',s['issues'])
        with self.store.connect() as db:db.execute('UPDATE jobs SET result=? WHERE id=?',(json.dumps({'decision':'correct'}),new))
        (self.root/'export.jsonl').unlink();_,rows=self.run_export()
        self.assertEqual(rows[0]['samples'][0]['status'],'resolved')

    def test_different_student_answers_conflict(self):
        p,response,g=self.add_sample(0);old='student:'+p['sample_id']
        self.attempt(old,'student',p,'done',{'text':'different','finish_reason':'stop'})
        _,rows=self.run_export();self.assertIn('different_student_answers',rows[0]['samples'][0]['issues'])

    def test_orphan_and_mismatched_grade_do_not_resolve(self):
        p=self.payload(0);g=dict(p,student={'text':'5','finish_reason':'stop'})
        self.insert(pipeline.job_id('grade',p['sample_id']),'grade','done',g,{'decision':'correct'})
        _,rows=self.run_export();self.assertIn('orphan_grade',rows[0]['samples'][0]['issues'])
        self.insert('student:'+p['sample_id'],'student','done',p,{'text':'6','finish_reason':'stop'})
        (self.root/'export.jsonl').unlink();_,rows=self.run_export()
        self.assertIn('grade_answer_mismatch',rows[0]['samples'][0]['issues'])
        self.assertEqual(rows[0]['samples'][0]['status'],'conflict')

    def test_exactly_16_and_question_separation(self):
        for i in range(16):self.add_sample(i)
        different=dict(self.candidate,question='another question')
        self.add_sample(0,candidate=different)
        stats,rows=self.run_export();self.assertEqual(stats['candidates'],2)
        rows={r['candidate']['question']:r for r in rows}
        self.assertTrue(rows['synthetic question']['complete'])
        self.assertEqual(rows['synthetic question']['pass_rate'],1.0)
        self.assertFalse(rows['another question']['complete'])

    def test_identity_metadata_conflict_and_upstream_receipt(self):
        p,response,g=self.add_sample(0)
        self.store.enqueue('upstream','review',{'source':self.source,'candidate':self.candidate})
        bad=dict(p,source={'source_id':'source-1','problem':'different source'})
        other=continuation.job_retry_id('student:'+p['sample_id'])
        self.insert(other,'student','done',bad,response)
        with self.store.connect() as db:
            db.execute('INSERT INTO gpt_continuation_lineage_v1 VALUES (?,?,?,?,?,?)',('student:'+p['sample_id'],other,'unknown','student','new_attempt','gpt'))
        _,rows=self.run_export();self.assertEqual(rows[0]['type'],'upstream_job')
        self.assertIn('source_metadata_conflict',rows[1]['issues']);self.assertFalse(rows[1]['complete'])

    def test_read_only_and_existing_output_never_overwritten(self):
        self.add_sample(0)
        # Close WAL and compare the actual database bytes after each read.
        with sqlite3.connect(str(self.db)) as db:db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        before=hashlib.sha256(self.db.read_bytes()).hexdigest()
        _,rows=self.run_export();self.assertEqual(hashlib.sha256(self.db.read_bytes()).hexdigest(),before)
        self.assertEqual((self.root/'export.jsonl').stat().st_mode & 0o777,0o600)
        with self.assertRaises(export.ExportError):export.export(self.db,self.root/'export.jsonl')

    def test_bad_sample_id_and_unlinked_job_remain_unresolved_or_conflict(self):
        p=self.payload(0);p['sample_id']='wrong'
        self.insert('student:wrong','student','done',p,{'text':'5','finish_reason':'stop'})
        _,rows=self.run_export();self.assertIn('invalid_sample_identity',rows[0]['samples'][0]['issues'])

    def test_seed_mismatch_and_truncated_correct_never_resolve(self):
        p=self.payload(0);p['seed']+=1
        answer={'text':'5','finish_reason':'length'}
        self.insert('student:'+p['sample_id'],'student','done',p,answer)
        self.insert(pipeline.job_id('grade',p['sample_id']),'grade','done',dict(p,student=answer),{'decision':'correct'})
        _,rows=self.run_export();sample=rows[0]['samples'][0]
        self.assertIn('invalid_sample_seed',sample['issues'])
        self.assertIn('truncated_marked_correct',sample['issues'])
        self.assertEqual(sample['status'],'conflict')

    def test_unlinked_done_is_not_merged(self):
        p,response,g=self.add_sample(0)
        self.insert('unlinked-grade','grade','done',g,{'decision':'correct'})
        _,rows=self.run_export();sample=rows[0]['samples'][0]
        self.assertIn('unlinked_job_identity',sample['issues'])
        self.assertEqual(sample['status'],'conflict')

    def test_pending_retry_cannot_yet_be_counted_complete(self):
        p,response,g=self.add_sample(0)
        old=pipeline.job_id('grade',p['sample_id'])
        self.attempt(old,'grade',g,'pending',None)
        _,rows=self.run_export();sample=rows[0]['samples'][0]
        self.assertIn('attempt_in_progress',sample['issues'])
        self.assertEqual(sample['status'],'unresolved')

    def test_oversized_candidate_fails_without_partial_output(self):
        self.add_sample(0)
        with patch.object(export, 'MAX_JOBS_PER_CANDIDATE', 1):
            with self.assertRaises(export.ExportError):
                export.export(self.db,self.root/'export.jsonl')
        self.assertFalse((self.root/'export.jsonl').exists())
        self.assertFalse(list(self.root.glob('.gpt-export-*.partial')))


if __name__=='__main__':unittest.main()
