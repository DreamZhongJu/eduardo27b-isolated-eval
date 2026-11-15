import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stream_train import gpt_scoped_pilot as pilot
from stream_train import pipeline


class ScopedPilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.db=Path(self.tmp.name)/'work.sqlite'
        self.source={'source_id':'synthetic-source','source_row_index':1,'source_split':'train',
                     'problem':'source','answer':'5','direction_band':'mixed'}
        self.candidate={'origin':'self_generated','candidate_id':'candidate-1','question':'question',
                        'answer':'5','solution':'5','construction_status':'proposed','notes':''}
        self.scope=(self.source['source_id'],self.candidate['candidate_id'],self.candidate['question'])
        self.store=pilot.ScopedStore(self.db,self.scope,'review-selected')
        self.cfg={'namespace':'frozen','api_base':'https://example.invalid/v1','api_model':'old',
                  'student_base':'http://127.0.0.1:8000/v1','student_model':'student-8b'}
        self.store.bind('protocol',self.cfg)
        self.payload={'source':self.source,'candidate':self.candidate,'proposal':1,'feedback':[]}
        self.store.enqueue('review-selected','review',self.payload)
        other=dict(self.candidate,candidate_id='candidate-2',question='other')
        self.store.enqueue('review-other','review',dict(self.payload,candidate=other))

    def test_scoped_claim_never_takes_other_candidate(self):
        self.assertEqual(self.store.claim(['review'])[0],'review-selected')
        self.assertIsNone(self.store.claim(['review']))
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-other'").fetchone(),('pending',))

    def test_remote_scoped_claim_checks_pinned_manifest_before_every_claim(self):
        binding={'sha256':'synthetic','manifest':{'host':'synthetic','model':'student-8b'}}
        self.store.remote_student=binding
        checks=[]
        self.store.claim_guard=lambda:checks.append('checked')
        with self.store.connect() as db:
            db.execute("INSERT INTO metadata(key,value) VALUES('gpt_remote_student_v1',?)",(json.dumps(binding),))
        with patch.object(pilot.c,'remote_student_manifest',return_value=binding):
            self.assertEqual(self.store.claim(['review'])[0],'review-selected')
            self.assertIsNone(self.store.claim(['review']))
        self.assertEqual(checks,['checked','checked'])

    def test_changed_or_missing_remote_manifest_never_claims(self):
        self.store.remote_student={'sha256':'original'}
        self.store.claim_guard=lambda:None
        for changed in (None, {'sha256':'different'}):
            with self.subTest(changed=changed),patch.object(pilot.c,'remote_student_manifest',return_value=changed):
                with self.assertRaises(pilot.PilotError):self.store.claim(['review'])
        self.store.remote_student=None
        with self.assertRaises(pilot.PilotError):self.store.claim(['review'])
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-selected'").fetchone(),('pending',))

    def test_changed_database_remote_binding_never_claims(self):
        binding={'sha256':'original','manifest':{'model':'student-8b'}}
        self.store.remote_student=binding
        self.store.claim_guard=lambda:None
        with self.store.connect() as db:
            db.execute("INSERT INTO metadata(key,value) VALUES('gpt_remote_student_v1',?)",(json.dumps({'sha256':'other'}),))
        with patch.object(pilot.c,'remote_student_manifest',return_value=binding):
            with self.assertRaises(pilot.PilotError):self.store.claim(['review'])
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-selected'").fetchone(),('pending',))

    def test_remote_pilot_uses_explicit_verifier_not_local_pid(self):
        key=Path(self.tmp.name)/'key';key.write_text('synthetic-key')
        def failed_probe(*args,**kwargs):
            print(json.dumps({'stage':'review','status':'failed','category':'congestion','reason':'http_429'}))
            return False
        with patch.object(pilot.c,'validate_working'),patch.object(pilot.app,'config',return_value=self.cfg), \
             patch.object(pilot,'verify_manifest'),patch.object(pilot,'check_student_service') as local, \
             patch.object(pilot,'assert_no_other_workers'),patch.object(pilot.c,'install_gpt_adapter'), \
             patch.object(pilot.retry,'acquire_lock',return_value=99),patch.object(pilot.os,'close'), \
             patch.object(pilot.probe,'probe',side_effect=failed_probe),contextlib.redirect_stdout(io.StringIO()):
            checks=[]
            status=pilot.pilot(self.db,Path(self.tmp.name)/'config',key,
                               Path(self.tmp.name)/'manifest',Path(self.tmp.name),None,1,
                               remote_verifier=lambda:checks.append(True) or True)
            self.assertEqual(status,2)
            self.assertEqual(checks,[True])
            local.assert_not_called()
            with self.assertRaises(pilot.PilotError):
                pilot.pilot(self.db,Path(self.tmp.name)/'config',key,
                            Path(self.tmp.name)/'manifest',Path(self.tmp.name),123,1,
                            remote_verifier=lambda:True)
            with self.assertRaises(pilot.PilotError):
                pilot.pilot(self.db,Path(self.tmp.name)/'config',key,
                            Path(self.tmp.name)/'manifest',Path(self.tmp.name),None,1,
                            remote_verifier=lambda:{'ready':True})

    def test_student_transient_retry_is_visible_to_pilot(self):
        sid=pipeline.sample_id(self.cfg['namespace'],self.candidate,0)
        original='student:'+sid
        data=dict(self.payload,sample_id=sid,sample_index=0,seed=int(sid[:8],16))
        self.store.enqueue(original,'student',data)
        with self.store.connect() as db:
            db.execute("UPDATE jobs SET state='unknown',result=? WHERE id=?",(json.dumps({'reason':'http_503'}),original))
            db.execute("INSERT INTO jobs(id,kind,payload,state,result,created,updated) VALUES(?,?,?,?,?,?,?)",
                       ('student-retry','student',json.dumps(data),'pending',None,1000,1000))
            db.execute('INSERT INTO gpt_transient_retries_v1 VALUES (?,?,?,?,?)',
                       ('student-retry',original,original,1,1060))
        self.assertEqual(pilot.scoped_retry_kind(self.store),'transient')

    def test_scoped_claim_respects_transient_backoff(self):
        from stream_train import gpt_continuation as c
        with self.store.connect() as db:
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')
        self.assertEqual(self.store.claim(['review'])[0],'review-selected')
        with patch.object(c.time,'time',return_value=1000):
            self.store.finish('review-selected',{'reason':'http_429'},state='unknown')
        with patch.object(pilot.time,'time',return_value=1059):
            self.assertIsNone(self.store.claim(['review']))
            job,_=pilot.pick_review(self.db,set())
            self.assertEqual(job,'review-other')
        self.assertTrue(pilot.scoped_transient(self.store))

    def test_probe_congestion_returns_temporary_failure(self):
        key=Path(self.tmp.name)/'key';key.write_text('synthetic-key')
        for category,reason in [('congestion','http_429'),('auth','http_401'),
                                ('protocol','http_402'),('auth','http_403')]:
            def failed_probe(*args,**kwargs):
                print(json.dumps({'stage':'review','status':'failed','category':category,'reason':reason}))
                return False
            with self.subTest(reason=reason), \
                 patch.object(pilot.c,'validate_working'),patch.object(pilot.app,'config',return_value=self.cfg), \
                 patch.object(pilot,'verify_manifest'),patch.object(pilot,'check_student_service'), \
                 patch.object(pilot,'assert_no_other_workers'),patch.object(pilot.c,'install_gpt_adapter'), \
                 patch.object(pilot.retry,'acquire_lock',return_value=99),patch.object(pilot.os,'close'), \
                 patch.object(pilot.probe,'probe',side_effect=failed_probe),contextlib.redirect_stdout(io.StringIO()):
                status=pilot.pilot(self.db,Path(self.tmp.name)/'config',key,
                                   Path(self.tmp.name)/'manifest',Path(self.tmp.name),123,1)
            self.assertEqual(status,2)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-selected'").fetchone(),('pending',))

    def test_probe_format_failure_is_bounded_retry_not_a_real_claim(self):
        key=Path(self.tmp.name)/'key';key.write_text('synthetic-key')
        for reason in ('review_schema','missing_content','incomplete_response'):
            def failed_probe(*args,**kwargs):
                print(json.dumps({'stage':'review','status':'failed','category':'protocol','reason':reason}))
                return False
            with self.subTest(reason=reason), \
                 patch.object(pilot.c,'validate_working'),patch.object(pilot.app,'config',return_value=self.cfg), \
                 patch.object(pilot,'verify_manifest'),patch.object(pilot,'check_student_service'), \
                 patch.object(pilot,'assert_no_other_workers'),patch.object(pilot.c,'install_gpt_adapter'), \
                 patch.object(pilot.retry,'acquire_lock',return_value=99),patch.object(pilot.os,'close'), \
                 patch.object(pilot.probe,'probe',side_effect=failed_probe),contextlib.redirect_stdout(io.StringIO()):
                status=pilot.pilot(self.db,Path(self.tmp.name)/'config',key,
                                   Path(self.tmp.name)/'manifest',Path(self.tmp.name),123,1)
            self.assertEqual(status,3)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-selected'").fetchone(),('pending',))

    def test_old_transient_resolved_does_not_mask_semantic_unknown(self):
        from stream_train import gpt_continuation as c
        with self.store.connect() as db:
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')
        self.store.claim(['review'])
        with patch.object(c.time,'time',return_value=1000):
            self.store.finish('review-selected',{'reason':'http_500'},state='unknown')
        with patch.object(c.time,'time',return_value=1060):
            job=self.store.claim(['review'])[0]
            self.store.finish(job,{'solvable':True},state='done')
        eq=pipeline.job_id('equivalence',self.candidate['candidate_id'])
        self.store.enqueue(eq,'equivalence',self.payload)
        self.store.claim(['equivalence'])
        self.store.finish(eq,{'decision':'unknown'},state='unknown')
        self.assertFalse(pilot.scoped_transient(self.store))

    def test_format_retry_takes_precedence_over_other_pending_network_retry(self):
        from stream_train import gpt_continuation as c
        with self.store.connect() as db:
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')
        same=pipeline.job_id('review',self.candidate['candidate_id'])
        self.store.enqueue(same,'review',self.payload)
        with patch.object(c.time,'time',return_value=1000):
            one=self.store.claim(['review'])[0]
            self.store.finish(one,{'reason':'http_503'},state='unknown')
            two=self.store.claim(['review'])[0]
            self.store.finish(two,{'reason':'review_schema'},state='unknown')
        self.assertEqual(pilot.scoped_retry_kind(self.store),'format')

    def test_real_candidate_format_failure_returns_bounded_status(self):
        from stream_train import gpt_continuation as c
        key=Path(self.tmp.name)/'key';key.write_text('synthetic-key')
        with self.store.connect() as db:
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')
        def fake_candidate(store,cfg,key,job,candidate):
            self.assertEqual(store.claim(['review'])[0],job)
            store.finish(job,{'reason':'review_schema','receipt':{'raw_response':'synthetic'}},state='unknown')
            return {'review':'unknown','complete':False}
        with patch.object(pilot.c,'validate_working'),patch.object(pilot.app,'config',return_value=self.cfg), \
             patch.object(pilot,'verify_manifest'),patch.object(pilot,'check_student_service'), \
             patch.object(pilot,'assert_no_other_workers'),patch.object(pilot.c,'install_gpt_adapter'), \
             patch.object(pilot.retry,'acquire_lock',return_value=99),patch.object(pilot.os,'close'), \
             patch.object(pilot.probe,'probe',return_value=True),patch.object(pilot,'run_candidate',side_effect=fake_candidate), \
             contextlib.redirect_stdout(io.StringIO()):
            status=pilot.pilot(self.db,Path(self.tmp.name)/'config',key,
                               Path(self.tmp.name)/'manifest',Path(self.tmp.name),123,1)
        self.assertEqual(status,3)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE state='pending' AND id LIKE 'gpt-transient-v1:%'").fetchone()[0],1)

    def test_probe_permanent_bad_request_does_not_loop(self):
        key=Path(self.tmp.name)/'key';key.write_text('synthetic-key')
        def failed_probe(*args,**kwargs):
            print(json.dumps({'stage':'review','status':'failed','category':'protocol','reason':'http_400'}))
            return False
        with patch.object(pilot.c,'validate_working'),patch.object(pilot.app,'config',return_value=self.cfg), \
             patch.object(pilot,'verify_manifest'),patch.object(pilot,'check_student_service'), \
             patch.object(pilot,'assert_no_other_workers'),patch.object(pilot.c,'install_gpt_adapter'), \
             patch.object(pilot.retry,'acquire_lock',return_value=99),patch.object(pilot.os,'close'), \
             patch.object(pilot.probe,'probe',side_effect=failed_probe),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(pilot.PilotError):
                pilot.pilot(self.db,Path(self.tmp.name)/'config',key,
                            Path(self.tmp.name)/'manifest',Path(self.tmp.name),123,1)

    def test_retry_done_before_old_unknown_and_conflicts_fail_closed(self):
        sid='synthetic-sample';answer={'text':'5','finish_reason':'stop'}
        student=[('student','done',json.dumps({'sample_id':sid}),json.dumps(answer))]
        payload=json.dumps({'sample_id':sid,'student':answer})
        value={'decision':'correct','_continuation_execution':{'provider':'local_gpt_proxy'}}
        retry_row=('gpt-transient','done',payload,json.dumps(value))
        old_unknown=('grade:old','unknown',payload,json.dumps({'reason':'http_503'}))
        def rows(store,kind):return student if kind=='student' else [retry_row,old_unknown]
        with patch.object(pilot,'scoped_rows',side_effect=rows):
            out=pilot.outcome(self.store,{sid:0})
        self.assertEqual((out['students'],out['grades'],out['correct'],out['gpt_grades']),(1,1,1,1))
        conflict=('grade:old','done',payload,json.dumps({'decision':'incorrect'}))
        def conflicting(store,kind):return student if kind=='student' else [retry_row,conflict]
        with patch.object(pilot,'scoped_rows',side_effect=conflicting):
            with self.assertRaises(pilot.PilotError):pilot.outcome(self.store,{sid:0})

    def test_full_candidate_reuses_real_queue_and_all_16_sample_seeds(self):
        def api(base,key,model,prompt,**kwargs):
            if prompt.startswith('Independently'):
                return ({'solvability':'solvable','independent_answer':'5','independent_solution':'5',
                         'core_relation':'related','direct_repeat':'no','explanation':''},{'model':'gpt-6.1-sol'})
            return ({'final_answer_complete':'yes','decision':'correct',
                     'student_final_answer':'5','reason':''},{'model':'gpt-6.1-sol'})
        def student(url,body,key,**kwargs):
            return ({'model':'student-8b','choices':[{'finish_reason':'stop',
                     'message':{'content':'\\boxed{5}'}}]},[200])
        with patch.object(pipeline,'api_message',side_effect=api), \
             patch.object(pipeline,'request_json',side_effect=student), \
             contextlib.redirect_stdout(io.StringIO()):
            result=pilot.run_candidate(self.store,self.cfg,'key','review-selected',self.candidate)
        self.assertTrue(result['complete'])
        self.assertEqual((result['students'],result['grades'],result['gpt_grades']),(16,16,16))
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-other'").fetchone(),('pending',))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE kind='student' AND state='done'").fetchone(),(16,))
        # A second pilot refuses to consume the same already-tested candidate.
        with self.assertRaises(pilot.PilotError):
            pilot.run_candidate(self.store,self.cfg,'key','review-selected',self.candidate)

    def test_rejection_and_semantic_unknown_never_pass(self):
        for disposition in ('invalid','uncertain'):
            with self.subTest(disposition=disposition), tempfile.TemporaryDirectory() as d:
                store=pilot.ScopedStore(Path(d)/'q.sqlite',self.scope,'review');store.bind('protocol',self.cfg)
                store.enqueue('review','review',self.payload)
                reply={'solvability':disposition,'independent_answer':'','independent_solution':'',
                       'core_relation':'related','direct_repeat':'no','explanation':''}
                with patch.object(pipeline,'api_message',return_value=(reply,{})):
                    result=pilot.run_candidate(store,self.cfg,'key','review',self.candidate)
                self.assertFalse(result['complete'])
                self.assertEqual(result['review'],'rejected' if disposition=='invalid' else 'unknown')
                self.assertFalse(pilot.scoped_rows(store,'student'))

    def test_same_id_with_different_question_is_rejected(self):
        sid=pipeline.sample_id(self.cfg['namespace'],self.candidate,0)
        bad=dict(self.candidate,question='different')
        payload={'source':self.source,'candidate':bad,'sample_id':sid,'sample_index':0,'seed':int(sid[:8],16)}
        self.store.enqueue('student:'+sid,'student',payload)
        with self.assertRaises(pilot.PilotError):
            pilot.scoped_rows(self.store,'student')

    def test_student_service_validates_pid_model_and_socket(self):
        cfg=dict(self.cfg,student_base='http://127.0.0.1:18761/v1')
        with patch.object(pilot.guard,'validate_service') as check, \
             patch.object(pilot.urllib.request,'build_opener') as opener:
            response=opener.return_value.open.return_value.__enter__.return_value
            response.read.return_value=b'{"data":[{"id":"student-8b"}]}'
            pilot.check_student_service(cfg,'/tmp/student',123)
            check.assert_called_once_with(123,Path('/tmp/student').resolve(),'student-8b',18761)

    def test_sample_seed_mismatch_fails_closed(self):
        payload={'source':self.source,'candidate':self.candidate,'proposal':1,'feedback':[]}
        self.store.claim(['review'])
        pipeline.approve(self.store,'review-selected',payload,self.cfg,{})
        with self.store.connect() as db:
            job,raw=db.execute("SELECT id,payload FROM jobs WHERE kind='student' LIMIT 1").fetchone()
            value=json.loads(raw);value['seed']+=1
            db.execute('UPDATE jobs SET payload=? WHERE id=?',(json.dumps(value),job))
        with self.assertRaises(pilot.PilotError):
            pilot.verify_student_jobs(self.store,self.cfg,self.candidate)


if __name__ == '__main__':
    unittest.main()
