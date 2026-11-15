import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
from stream_train import gpt_export, gpt_continuation, pipeline

class BF16ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.path=self.root/'queue.sqlite'
        self.db=sqlite3.connect(str(self.path))
        self.addCleanup(self.db.close)
        self.db.executescript('''
          CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
          CREATE TABLE jobs(id TEXT PRIMARY KEY,kind TEXT,state TEXT,payload TEXT,result TEXT,created REAL,updated REAL);
          CREATE TABLE gpt_continuation_lineage_v1(original_job_id TEXT PRIMARY KEY,attempt_job_id TEXT UNIQUE,original_state TEXT,kind TEXT,disposition TEXT,model TEXT);
          CREATE TABLE gpt_transient_retries_v1(retry_job_id TEXT PRIMARY KEY,root_job_id TEXT,parent_job_id TEXT,attempt_no INTEGER,not_before REAL);
          CREATE TABLE bf16_agnes_retry_v1(root_job_id TEXT PRIMARY KEY,parent_job_id TEXT NOT NULL,attempt_job_id TEXT NOT NULL UNIQUE,kind TEXT NOT NULL,created_unix REAL NOT NULL);
        ''')
        for k,v in [('protocol',{'namespace':'test','student_model':'student-8b'}),
                    ('gpt_continuation_v1',{'version':'old'}),
                    ('bf16_agnes_migration_v1',{'api_model':'agnes-3.0-flash'})]:
            self.db.execute('insert into metadata values (?,?)',(k,json.dumps(v)))
        self.source={'source_id':'src','problem':'fake'}
        self.candidate={'candidate_id':'candidate','origin':'self_generated','question':'what is 2+3','answer':'5'}
        self.sid=pipeline.sample_id('test',self.candidate,0)
        self.p={'source':self.source,'candidate':self.candidate,'sample_index':0,'sample_id':self.sid,'seed':int(self.sid[:8],16)}
        self.answer={'text':'5','finish_reason':'stop'}
        self.grade=dict(self.p,student=self.answer)
        self.root_grade=pipeline.job_id('grade',self.sid)
        self.add('student:'+self.sid,'student','done',self.p,self.answer)
    def add(self,jid,kind,state,payload,result):
        self.db.execute('insert into jobs values(?,?,?,?,?,?,?)',(jid,kind,state,json.dumps(payload),json.dumps(result) if result is not None else None,1,2))
    def retry(self,root,parent,jid,kind='grade'):
        self.db.execute('insert into bf16_agnes_retry_v1 values(?,?,?,?,?)',(root,parent,jid,kind,3))
    def export(self):
        self.db.commit(); out=self.root/'output.jsonl'
        counts=gpt_export.export(self.path,out)
        rows=[json.loads(x) for x in out.read_text().splitlines()]
        return counts,[r for r in rows if r['type']=='candidate'][0]['samples'][0]
    def test_old_unknown_then_bf16_agnes_first_attempt_resolves(self):
        self.add(self.root_grade,'grade','unknown',self.grade,{'reason':'http_500'})
        self.add('agnes-first','grade','done',self.grade,{'decision':'correct','_continuation_execution':{'provider':'agnes_direct','requested_model':'agnes-3.0-flash'}})
        self.retry(self.root_grade,self.root_grade,'agnes-first')
        _,sample=self.export()
        self.assertEqual((sample['status'],sample['decision']),('resolved','correct'))
        attempt=next(x for x in sample['attempts'] if x['id']=='agnes-first')
        self.assertEqual(attempt['lineage'][0]['model'],'agnes-3.0-flash')
        self.assertEqual(attempt['lineage'][0]['disposition'],'bf16_agnes_unresolved_retry')
        self.assertTrue(any(x['id']==self.root_grade and x['state']=='unknown' for x in sample['attempts']))
    def test_mixed_gpt_and_agnes_network_retries_attributed_to_actual_provider(self):
        self.add(self.root_grade,'grade','unknown',self.grade,{'reason':'http_500','_continuation_execution':{'provider':'local_gpt_proxy','requested_model':'gpt-6.1-sol'}})
        self.add('gpt-try','grade','unknown',self.grade,{'reason':'http_500','_continuation_execution':{'provider':'local_gpt_proxy','requested_model':'gpt-6.1-sol'}})
        self.db.execute('insert into gpt_continuation_lineage_v1 values (?,?,?,?,?,?)',(self.root_grade,'gpt-try','unknown','grade','new_attempt','gpt-6.1-sol'))
        self.add('gpt-again','grade','unknown',self.grade,{'reason':'http_500','_continuation_execution':{'provider':'local_gpt_proxy','requested_model':'gpt-6.1-sol'}})
        self.db.execute('insert into gpt_transient_retries_v1 values (?,?,?,?,?)',('gpt-again',self.root_grade,'gpt-try',1,0))
        self.add('agnes-first','grade','unknown',self.grade,{'reason':'http_429','_continuation_execution':{'provider':'agnes_direct','requested_model':'agnes-3.0-flash'}})
        self.retry(self.root_grade,'gpt-again','agnes-first')
        self.add('agnes-again','grade','done',self.grade,{'decision':'correct','_continuation_execution':{'provider':'agnes_direct','requested_model':'agnes-3.0-flash'}})
        self.db.execute('insert into gpt_transient_retries_v1 values (?,?,?,?,?)',('agnes-again',self.root_grade,'agnes-first',2,0))
        _,sample=self.export()
        self.assertEqual((sample['status'],sample['decision']),('resolved','correct'))
        lineage={x['id']:x['lineage'][0] for x in sample['attempts'] if x['id'] in ('gpt-again','agnes-first','agnes-again')}
        self.assertEqual(lineage['gpt-again']['model'],'gpt-6.1-sol')
        self.assertEqual(lineage['agnes-first']['model'],'agnes-3.0-flash')
        self.assertEqual(lineage['agnes-again']['model'],'agnes-3.0-flash')
        self.assertEqual(lineage['agnes-again']['parent_job_id'],'agnes-first')
    def test_conflict_old_and_new_decisions_not_silently_selected(self):
        self.add(self.root_grade,'grade','done',self.grade,{'decision':'correct'})
        self.add('conflict','grade','done',self.grade,{'decision':'incorrect','_continuation_execution':{'provider':'agnes_direct','requested_model':'agnes-3.0-flash'}})
        self.retry(self.root_grade,self.root_grade,'conflict')
        _,sample=self.export()
        self.assertEqual(sample['status'],'conflict')
        self.assertIsNone(sample['decision'])
        self.assertIn('conflicting_decisions',sample['issues'])
    def test_unknown_technical_model_not_assumed_gpt(self):
        self.add(self.root_grade,'grade','unknown',self.grade,{'reason':'http_500'})
        self.add('unknown-model','grade','done',self.grade,{'decision':'correct'})
        self.db.execute('insert into gpt_transient_retries_v1 values (?,?,?,?,?)',('unknown-model',self.root_grade,self.root_grade,1,0))
        _,sample=self.export()
        attempt=next(x for x in sample['attempts'] if x['id']=='unknown-model')
        self.assertIsNone(attempt['lineage'][0]['model'])
        self.assertEqual(attempt['lineage'][0]['model_source'],'unknown')
    def test_pending_technical_retry_does_not_inherit_parent_gpt_model(self):
        self.add(self.root_grade,'grade','unknown',self.grade,{'reason':'http_500','_continuation_execution':{'provider':'local_gpt_proxy','requested_model':'gpt-6.1-sol'}})
        self.add('pending-retry','grade','pending',self.grade,None)
        self.db.execute('insert into gpt_transient_retries_v1 values (?,?,?,?,?)',('pending-retry',self.root_grade,self.root_grade,1,0))
        _,sample=self.export()
        attempt=next(x for x in sample['attempts'] if x['id']=='pending-retry')
        self.assertIsNone(attempt['lineage'][0]['model'])
        self.assertEqual(attempt['lineage'][0]['model_source'],'unknown')
        self.assertEqual(sample['status'],'unresolved')
    def test_missing_retry_parent_refuses_export(self):
        self.add('retry','grade','done',self.grade,{'decision':'correct'})
        self.db.execute('insert into gpt_transient_retries_v1 values (?,?,?,?,?)',('retry',self.root_grade,'missing',1,0))
        self.db.commit()
        with self.assertRaises(gpt_export.ExportError): gpt_export.export(self.path,self.root/'bad.jsonl')
        self.assertFalse((self.root/'bad.jsonl').exists())
    def test_missing_bf16_parent_refuses_export(self):
        self.add(self.root_grade,'grade','unknown',self.grade,{'reason':'http_500'})
        self.add('bf16-new','grade','done',self.grade,{'decision':'correct'})
        self.retry(self.root_grade,'missing','bf16-new')
        self.db.commit()
        with self.assertRaises(gpt_export.ExportError): gpt_export.export(self.path,self.root/'bad.jsonl')
        self.assertFalse((self.root/'bad.jsonl').exists())

if __name__=='__main__': unittest.main()
