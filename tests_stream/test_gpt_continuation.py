import contextlib
import concurrent.futures
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stream_train import __main__ as app
from stream_train import gpt_continuation as c
from stream_train import pipeline
from stream_train.store import Store


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.sqlite'
        self.cfgpath = self.root / 'config.json'
        self.output = self.root / 'work'
        self.cfgpath.write_text(json.dumps({'namespace':'frozen',
            'api_base':'https://api.agnes-ai.cn/v1','api_model':'agnes-3.0-flash',
            'student_base':'http://127.0.0.1:18761/v1','student_model':'student-8b'}))
        self.cfg = app.config(self.cfgpath)
        store = Store(self.source)
        store.bind('protocol', self.cfg)
        own = {'candidate': {'origin':'self_generated','candidate_id':'secret-candidate'},
               'source': {'source_id':'secret-source'}, 'feedback':[], 'proposal':1}
        author = {'candidate': {'origin':'paper_transfer','candidate_id':'author'},
                  'source': {'source_id':'secret-source'}, 'feedback':[], 'proposal':0}
        store.enqueue('review-author','review',author)
        store.enqueue('review-own','review',own)
        store.enqueue('review-unknown','review',own)
        store.enqueue('grade-unknown','grade',{'sample_id':'s','secret':'do not print'})
        store.enqueue('student-unknown','student',{'sample_id':'sid'})
        store.enqueue('generate-started','generate',{'source':{},'proposal':1})
        store.enqueue('grade-done','grade',{'sample_id':'done'})
        store.enqueue(pipeline.job_id('grade','sid'),'grade',{'sample_id':'sid'})
        with store.connect() as db:
            db.execute("UPDATE jobs SET state='unknown',result='{}' WHERE id IN ('review-unknown','grade-unknown','student-unknown')")
            db.execute("UPDATE jobs SET state='started' WHERE id='generate-started'")
            db.execute("UPDATE jobs SET state='done',result='{}' WHERE id='grade-done'")

    def test_original_immutable_ambiguous_new_attempts_and_lineage(self):
        before = c.sha256(self.source)
        with contextlib.redirect_stdout(io.StringIO()):
            c.prepare(self.source, self.cfgpath, self.output)
        self.assertEqual(c.sha256(self.source), before)
        self.assertFalse(Path(str(self.source)+'-wal').exists())
        with sqlite3.connect(str(self.source)) as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-unknown'").fetchone(),('unknown',))
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='gpt_continuation_lineage_v1'").fetchone())
        with sqlite3.connect(str(self.output/'working.sqlite')) as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='review-unknown'").fetchone(),('unknown',))
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id=?",(c.job_retry_id('review-unknown'),)).fetchone(),('pending',))
            self.assertEqual(db.execute("SELECT disposition FROM gpt_continuation_lineage_v1 WHERE original_job_id='student-unknown'").fetchone(),('existing_grade_preserved',))
            self.assertEqual(db.execute("SELECT count(*) FROM gpt_continuation_lineage_v1").fetchone(),(4,))
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='grade-done'").fetchone(),('done',))
            plan=db.execute("EXPLAIN QUERY PLAN SELECT id,kind,payload FROM jobs WHERE kind='review' AND state=? "
                            "AND json_extract(payload,'$.candidate.origin')='self_generated' "
                            'ORDER BY created,id LIMIT 1',('pending',)).fetchall()
            self.assertTrue(any('gpt_self_review_priority_v1' in str(row) for row in plan))
        with self.assertRaises(c.ContinuationError):
            c.prepare(self.source, self.cfgpath, self.output)

    def test_existing_or_live_wal_is_rejected_without_writes(self):
        Path(str(self.source)+'-wal').write_bytes(b'x')
        with self.assertRaises(c.ContinuationError):
            c.prepare(self.source, self.cfgpath, self.output)
        self.assertFalse(self.output.exists())

    def test_status_does_not_print_raw_payload(self):
        with contextlib.redirect_stdout(io.StringIO()):
            c.prepare(self.source, self.cfgpath, self.output)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.show_status(self.output/'working.sqlite')
        self.assertIn('自生成题审核', out.getvalue())
        self.assertNotIn('secret-source', out.getvalue())
        self.assertNotIn('do not print', out.getvalue())

    def test_complete_candidate_requires_16_responses_and_no_grade_conflict(self):
        with contextlib.redirect_stdout(io.StringIO()):
            c.prepare(self.source, self.cfgpath, self.output)
        s=c.SelfReviewFirstStore(self.output/'working.sqlite')
        for i in range(16):
            candidate={'candidate_id':'private-candidate','origin':'self_generated','question':'synthetic question'}
            p={'source':{'source_id':'private-source'},
               'candidate':candidate, 'sample_index':i,
               'sample_id':pipeline.sample_id('frozen',candidate,i),
               'student':{'text':'private answer','finish_reason':'stop'}}
            s.enqueue('complete-%d'%i,'grade',p)
        with s.connect() as db:
            db.execute("UPDATE jobs SET state='done',result=? WHERE id LIKE 'complete-%'",(json.dumps({'decision':'correct'}),))
        out=io.StringIO()
        with contextlib.redirect_stdout(out): c.show_status(self.output/'working.sqlite',full=True)
        self.assertIn('| 自生成 | 1 | 1 |',out.getvalue())
        self.assertNotIn('private answer',out.getvalue())
        p={'source':{'source_id':'private-source'},
           'candidate':{'candidate_id':'private-candidate','origin':'self_generated','question':'synthetic question'},
           'sample_index':0, 'sample_id':pipeline.sample_id('frozen',candidate,0),
           'student':{'text':'different','finish_reason':'stop'}}
        s.enqueue('conflict','grade',p)
        with s.connect() as db:
            db.execute("UPDATE jobs SET state='done',result=? WHERE id='conflict'",(json.dumps({'decision':'incorrect'}),))
        out=io.StringIO()
        with contextlib.redirect_stdout(out): c.show_status(self.output/'working.sqlite',full=True)
        self.assertNotIn('| 自生成 | 1 | 1 |',out.getvalue())
        # Same candidate ID but different question is a distinct candidate,
        # not a conflicting grade for the first one.
        p['candidate']['question']='a different question'
        with s.connect() as db:
            db.execute('UPDATE jobs SET payload=? WHERE id=?',(json.dumps(p),'conflict'))
        out=io.StringIO()
        with contextlib.redirect_stdout(out): c.show_status(self.output/'working.sqlite',full=True)
        self.assertIn('| 自生成 | 1 | 1 |',out.getvalue())
        # Sixteen arbitrary IDs or a wrong index are not the frozen samples.
        with s.connect() as db:
            payload=json.loads(db.execute("SELECT payload FROM jobs WHERE id='complete-0'").fetchone()[0])
            payload['sample_index']=1
            db.execute("UPDATE jobs SET payload=? WHERE id='complete-0'",(json.dumps(payload),))
        out=io.StringIO()
        with contextlib.redirect_stdout(out): c.show_status(self.output/'working.sqlite',full=True)
        self.assertNotIn('| 自生成 | 1 | 1 |',out.getvalue())


class ReuseTests(unittest.TestCase):
    def make_store(self, directory):
        s=c.SelfReviewFirstStore(Path(directory)/'q.sqlite')
        with s.connect() as db:
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')
            db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',('protocol',json.dumps({'student_model':'student-8b','student_base':'http://127.0.0.1:18761/v1'})))
        return s

    def test_self_review_precedes_author_with_original_fair_cycle(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('author','review',{'candidate':{'origin':'paper_transfer'}})
            s.enqueue('own','review',{'candidate':{'origin':'self_generated'}})
            self.assertEqual(s.claim(['generate','review','equivalence','grade'])[0], 'own')
            self.assertEqual(s.claim(['generate','review','equivalence','grade'])[0], 'author')

    def test_technical_unknown_preserves_receipt_and_retries_after_backoff(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('task','review',{'candidate':{'origin':'self_generated'}})
            self.assertEqual(s.claim(['generate','review','equivalence','grade'])[0], 'task')
            with patch.object(c.time,'time',return_value=1000):
                s.finish('task',{'error_type':'UnknownOutcome','reason':'http_429',
                                 'receipt':{'http_statuses':[429]}},state='unknown')
            with s.connect() as db:
                self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='task'").fetchone(),('unknown',))
                result=json.loads(db.execute("SELECT result FROM jobs WHERE id='task'").fetchone()[0])
                self.assertEqual(result['receipt']['http_statuses'],[429])
                self.assertEqual(result['_continuation_execution']['requested_model'],c.GPT_MODEL)
                self.assertEqual(result['_continuation_execution']['provider'],'local_gpt_proxy')
                self.assertEqual(result['_continuation_execution']['requested_reasoning_effort'],'medium')
                retry_id,root,parent,n,due=db.execute('SELECT * FROM gpt_transient_retries_v1').fetchone()
                self.assertEqual((root,parent,n,due),('task','task',1,1060))
            counts=c.retry.read_counts(Path(d)/'q.sqlite')
            self.assertFalse(c.retry.is_drained(counts))
            with patch.object(c.time,'time',return_value=1059):
                self.assertIsNone(s.claim(['generate','review','equivalence','grade']))
            with patch.object(c.time,'time',return_value=1060):
                self.assertEqual(s.claim(['generate','review','equivalence','grade'])[0],retry_id)
                s.finish(retry_id,{'error_type':'UnknownOutcome','reason':'http_503'},state='unknown')
            with s.connect() as db:
                row=db.execute('SELECT root_job_id,parent_job_id,attempt_no,not_before FROM '
                               'gpt_transient_retries_v1 WHERE attempt_no=2').fetchone()
                self.assertEqual(row,('task',retry_id,2,1180))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('pending','started')").fetchone()[0],1)

    def test_only_transient_errors_are_retried_and_delay_is_capped(self):
        for reason in ('http_401','http_402','http_403','http_408','http_429','http_500','http_503','URLError','TimeoutError'):
            self.assertTrue(c.transient_error({'reason':reason}))
        for reason in ('http_400','http_404','http_422','invalid_json_response','review_schema',None):
            self.assertFalse(c.transient_error({'reason':reason}))
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('task','review',{'candidate':{'origin':'self_generated'}})
            current=s.claim(['generate','review','equivalence','grade'])[0]
            for n in range(1,10):
                with patch.object(c.time,'time',return_value=n*10000):
                    s.finish(current,{'error_type':'UnknownOutcome','reason':'http_500'},state='unknown')
                    with s.connect() as db:
                        current,due=db.execute('SELECT retry_job_id,not_before FROM gpt_transient_retries_v1 '
                                               'WHERE attempt_no=?',(n,)).fetchone()
                        self.assertEqual(due-n*10000,min(60*(2**(n-1)),3600))
                with patch.object(c.time,'time',return_value=due):
                    self.assertEqual(s.claim(['generate','review','equivalence','grade'])[0],current)

    def test_format_failures_get_three_extra_attempts_and_keep_all_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('task','review',{'candidate':{'origin':'self_generated'}})
            current=s.claim(['generate','review','equivalence','grade'])[0]
            # A network failure between format failures does not consume the
            # format budget.  Four format failures means three extra attempts.
            reasons=['invalid_json_response','http_503','review_schema',
                     'incomplete_response','unparseable_content']
            for i,reason in enumerate(reasons):
                with patch.object(c.time,'time',return_value=(i+1)*10000):
                    s.finish(current,{'error_type':'UnknownOutcome','reason':reason,
                                      'receipt':{'attempt':i}},state='unknown')
                with s.connect() as db:
                    saved=json.loads(db.execute('SELECT result FROM jobs WHERE id=?',(current,)).fetchone()[0])
                    self.assertEqual(saved['receipt']['attempt'],i)
                    pending=db.execute("SELECT id FROM jobs WHERE state='pending'").fetchall()
                if i < len(reasons)-1:
                    self.assertEqual(len(pending),1)
                    counts=c.retry.read_counts(Path(d)/'q.sqlite')
                    self.assertFalse(c.retry.is_drained(counts))
                    with patch.object(c.time,'time',return_value=(i+1)*10000+3600):
                        current=s.claim(['generate','review','equivalence','grade'])[0]
                else:
                    self.assertEqual(pending,[])
            with s.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE state='unknown'").fetchone()[0],5)
                self.assertEqual(db.execute('SELECT COUNT(*) FROM gpt_transient_retries_v1').fetchone()[0],4)

    def test_semantic_unknown_and_provider_mismatch_are_not_format_retried(self):
        for value in ({'decision':'unknown'}, {'reason':'unexpected_provider_model'},
                      {'reason':'http_400'}, {'reason':'student_incomplete_response'}):
            self.assertFalse(c.format_error(value))
        for reason in ('missing_content','grade_schema','review_enum','incomplete_response'):
            self.assertTrue(c.format_error({'reason':reason}))

    def test_original_unknown_does_not_consume_new_gpt_format_budget(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            payload={'candidate':{'origin':'self_generated'}}
            s.enqueue('original','review',payload)
            with s.connect() as db:
                db.execute("UPDATE jobs SET state='unknown',result=? WHERE id='original'",
                           (json.dumps({'reason':'review_schema'}),))
                db.execute('INSERT INTO gpt_continuation_lineage_v1 VALUES (?,?,?,?,?,?)',
                           ('original',c.job_retry_id('original'),'unknown','review','new_attempt',c.GPT_MODEL))
            s.enqueue(c.job_retry_id('original'),'review',payload)
            current=s.claim(['generate','review','equivalence','grade'])[0]
            for i in range(4):
                with patch.object(c.time,'time',return_value=(i+1)*10000):
                    s.finish(current,{'reason':'review_schema'},state='unknown')
                with s.connect() as db:
                    pending=db.execute("SELECT id FROM jobs WHERE state='pending'").fetchall()
                if i<3:
                    self.assertEqual(len(pending),1)
                    with patch.object(c.time,'time',return_value=(i+1)*10000+3600):
                        current=s.claim(['generate','review','equivalence','grade'])[0]
                else:
                    self.assertEqual(pending,[])

    def test_success_or_existing_done_never_requeued(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('root','review',{'candidate':{'origin':'self_generated'}})
            s.claim(['generate','review','equivalence','grade'])
            s.finish('root',{'accepted':True},state='done')
            self.assertIsNone(s.claim(['generate','review','equivalence','grade']))
            with s.connect() as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM gpt_transient_retries_v1').fetchone()[0],0)

    def test_transient_retry_has_only_one_concurrent_claim_and_done_is_final(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('task','review',{'candidate':{'origin':'self_generated'}})
            s.claim(['generate','review','equivalence','grade'])
            with patch.object(c.time,'time',return_value=1000):
                s.finish('task',{'error_type':'UnknownOutcome','reason':'http_503'},state='unknown')
            def claim():return s.claim(['generate','review','equivalence','grade'])
            with patch.object(c.time,'time',return_value=1060):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    results=list(pool.map(lambda _:claim(),range(2)))
                claimed=[r for r in results if r]
                self.assertEqual(len(claimed),1)
                s.finish(claimed[0][0],{'accepted':True},state='done')
                self.assertIsNone(claim())
            with s.connect() as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM gpt_transient_retries_v1').fetchone()[0],1)

    def test_backoff_pending_prevents_auto_stop(self):
        from stream_train import auto_stop_student as guard
        for reason in ('http_429','review_schema'):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as d:
                s=self.make_store(d)
                with s.connect() as db:
                    db.execute('UPDATE metadata SET value=? WHERE key=?',
                               (json.dumps({'namespace':'n','student_model':'student-8b',
                                            'student_base':'http://127.0.0.1:18761/v1'}),'protocol'))
                s.enqueue('task','review',{'candidate':{'origin':'self_generated'}})
                s.claim(['generate','review','equivalence','grade'])
                s.finish('task',{'error_type':'UnknownOutcome','reason':reason},state='unknown')
                dbpath=Path(d)/'q.sqlite';st=dbpath.stat()
                counts,_=guard.snapshot(dbpath,(st.st_dev,st.st_ino),'n','student-8b',18761)
                self.assertEqual(counts['pending'],1)
                self.assertFalse(c.retry.is_drained(counts))

    def test_api_account_error_then_recovery_with_original_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            payload={'candidate':{'question':'synthetic','answer':'5'},
                     'student':{'text':'5','finish_reason':'stop'}}
            s.enqueue('grade-task','grade',payload)
            cfg={'api_base':'http://127.0.0.1:1','api_model':'synthetic'}
            good={'final_answer_complete':'yes','decision':'correct',
                  'student_final_answer':'5','reason':''}
            outcomes=[]
            with patch.object(pipeline,'api_message',side_effect=[
                    pipeline.UnknownOutcome('http_401',{'http_statuses':[401]}),(good,{})]) as api:
                with patch.object(c.time,'time',return_value=1000):
                    self.assertTrue(app.run_one(s,cfg,'synthetic',list(c._API_KINDS),outcomes.append))
                with patch.object(c.time,'time',return_value=1059):
                    self.assertFalse(app.run_one(s,cfg,'synthetic',list(c._API_KINDS),outcomes.append))
                with patch.object(c.time,'time',return_value=1060):
                    self.assertTrue(app.run_one(s,cfg,'synthetic',list(c._API_KINDS),outcomes.append))
                    self.assertFalse(app.run_one(s,cfg,'synthetic',list(c._API_KINDS),outcomes.append))
            self.assertEqual(api.call_count,2)
            self.assertEqual(outcomes,['auth','success'])
            with s.connect() as db:
                old=json.loads(db.execute('SELECT result FROM jobs WHERE id=?',('grade-task',)).fetchone()[0])
                self.assertEqual(old['receipt']['http_statuses'],[401])
                self.assertEqual(db.execute("SELECT state FROM jobs WHERE id LIKE 'gpt-transient-v1:%'").fetchone(),('done',))

    def test_truncated_grade_is_recorded_as_local_rule(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('truncated','grade',{'sample_id':'synthetic'})
            s.claim(['generate','review','equivalence','grade'])
            s.finish('truncated',{'decision':'incorrect','basis':'truncated_output'})
            with s.connect() as db:
                result=json.loads(db.execute("SELECT result FROM jobs WHERE id='truncated'").fetchone()[0])
            self.assertEqual(result['_continuation_execution']['provider'],'local_truncation_rule')
            self.assertIsNone(result['_continuation_execution']['requested_model'])

    def test_semantic_uncertainty_is_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            s.enqueue('attempt3','grade',{'sample_id':'synthetic'})
            self.assertEqual(s.claim(['generate','review','equivalence','grade'])[0], 'attempt3')
            s.finish('attempt3',{'decision':'unknown'},state='unknown')
            with s.connect() as db:
                self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='attempt3'").fetchone(),('unknown',))
                self.assertIsNone(db.execute('SELECT state FROM jobs WHERE id=?',(c.job_retry_id('attempt3'),)).fetchone())

    def test_retried_review_flows_to_16_students_and_grades(self):
        with tempfile.TemporaryDirectory() as d:
            s=self.make_store(d)
            source={'source_id':'synthetic','source_row_index':1,'source_split':'train',
                    'problem':'source','answer':'5','direction_band':'mixed'}
            candidate={'origin':'self_generated','candidate_id':'own-1','question':'synthetic',
                       'answer':'5','solution':'5','construction_status':'proposed','notes':''}
            payload={'source':source,'candidate':candidate,'proposal':1,'feedback':[]}
            s.enqueue('old-review','review',payload)
            with s.connect() as db:
                db.execute("UPDATE jobs SET state='unknown' WHERE id='old-review'")
            s.enqueue(c.job_retry_id('old-review'),'review',payload)
            cfg={'namespace':'test','api_base':'https://example.invalid/v1','api_model':'gpt',
                 'student_base':'http://127.0.0.1:8000/v1','student_model':'student-8b'}
            def fake_api(base,key,model,prompt,**kwargs):
                if prompt.startswith('Independently'):
                    return ({'solvability':'solvable','independent_answer':'5',
                             'independent_solution':'5','core_relation':'related',
                             'direct_repeat':'no','explanation':''},{})
                return ({'final_answer_complete':'yes','decision':'correct',
                         'student_final_answer':'5','reason':''},{})
            def fake_student(url,body,key,**kwargs):
                return ({'model':'student-8b','choices':[{'finish_reason':'stop',
                         'message':{'content':'\\boxed{5}'}}]},[200])
            kinds=['generate','review','equivalence','grade']
            with patch.object(pipeline,'api_message',side_effect=fake_api), \
                 patch.object(pipeline,'request_json',side_effect=fake_student):
                for _ in range(60):
                    app.run_one(s,cfg,'key',kinds)
                    app.run_one(s,cfg,None,['student'])
                    counts={(x['kind'],x['state']):x['count'] for x in s.counts()}
                    if counts.get(('grade','done')) == 16:
                        break
            self.assertEqual(counts.get(('student','done')),16)
            self.assertEqual(counts.get(('grade','done')),16)
            self.assertEqual(counts.get(('review','unknown')),1)
            self.assertEqual(counts.get(('review','done')),1)

    def test_api_adapter_routes_gpt_and_preserves_actual_model(self):
        with patch.object(pipeline, 'request_json'), patch.object(pipeline, 'api_message', return_value=({'ok':True},{'model':c.GPT_MODEL})) as original:
            c.install_gpt_adapter()
            _, meta = pipeline.api_message('https://api.agnes-ai.cn/v1','key','old-model','synthetic',thinking=True)
            self.assertEqual(original.call_args.args[:3],(c.GPT_BASE,'key',c.GPT_MODEL))
            self.assertEqual(meta['model'], c.GPT_MODEL)
            self.assertEqual(meta['continuation_provider'], c.CONTINUATION)

    def test_schema_receipt_is_cleared_between_adjacent_tasks(self):
        from contextlib import ExitStack
        good={'solvability':'uncertain','independent_answer':'5','independent_solution':'5',
              'core_relation':'related','direct_repeat':'no','explanation':''}
        calls=[(good,{'model':c.GPT_MODEL,'raw_response':{'marker':'previous'}}),
               pipeline.UnknownOutcome('http_503'),
               ({},{'model':c.GPT_MODEL,'raw_response':{'marker':'current'}}),
               pipeline.UnknownOutcome('http_429',{'http_statuses':[429]})]
        def fake(*args,**kwargs):
            item=calls.pop(0)
            if isinstance(item,Exception):raise item
            return item
        class Sink:
            def finish(self,*args,**kwargs):pass
        payload={'source':{'problem':'s'},'candidate':{'question':'q'},'feedback':[],'proposal':1}
        cfg={'api_base':'synthetic','api_model':'synthetic'}
        with ExitStack() as stack:
            for name in ('generate','review','equivalence','grade'):
                stack.enter_context(patch.object(pipeline,name,getattr(pipeline,name)))
            stack.enter_context(patch.object(pipeline,'request_json'))
            stack.enter_context(patch.object(pipeline,'api_message',side_effect=fake))
            c.install_gpt_adapter()
            pipeline.review(Sink(),'one',payload,cfg,'synthetic-key')
            with self.assertRaises(pipeline.UnknownOutcome) as second:
                pipeline.review(Sink(),'two',payload,cfg,'synthetic-key')
            self.assertIsNone(second.exception.receipt)
            with self.assertRaises(pipeline.UnknownOutcome) as third:
                pipeline.review(Sink(),'three',payload,cfg,'synthetic-key')
            self.assertEqual(third.exception.receipt['raw_response']['marker'],'current')
            with self.assertRaises(pipeline.UnknownOutcome) as fourth:
                pipeline.review(Sink(),'four',payload,cfg,'synthetic-key')
            self.assertEqual(fourth.exception.receipt,{'http_statuses':[429]})
            self.assertFalse(hasattr(c._receipt_context,'receipt'))
            self.assertFalse(hasattr(c._receipt_context,'active'))

    def test_schema_receipts_are_thread_isolated(self):
        import threading
        from contextlib import ExitStack
        barrier=threading.Barrier(2)
        def fake(base,key,model,prompt,**kwargs):
            marker='alpha' if 'alpha' in prompt else 'beta'
            barrier.wait(timeout=10)
            return {},{'model':c.GPT_MODEL,'raw_response':{'marker':marker}}
        def worker(marker):
            payload={'source':{'problem':'s'},'candidate':{'question':marker},'feedback':[],'proposal':1}
            try:pipeline.review(None,'job',payload,{'api_base':'synthetic','api_model':'synthetic'},'synthetic-key')
            except pipeline.UnknownOutcome as exc:
                return exc.receipt['raw_response']['marker'],hasattr(c._receipt_context,'receipt')
            self.fail('schema error expected')
        with ExitStack() as stack:
            for name in ('generate','review','equivalence','grade'):
                stack.enter_context(patch.object(pipeline,name,getattr(pipeline,name)))
            stack.enter_context(patch.object(pipeline,'request_json'))
            stack.enter_context(patch.object(pipeline,'api_message',side_effect=fake))
            c.install_gpt_adapter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(worker,['alpha','beta']))
        self.assertEqual(results,[('alpha',False),('beta',False)])

    def test_schema_receipt_redacts_api_key(self):
        from contextlib import ExitStack
        secret='synthetic-secret-key'
        raw={'model':c.GPT_MODEL,'choices':[{'finish_reason':'stop',
             'message':{'content':json.dumps({'bad':secret})}}]}
        payload={'source':{'problem':'s'},'candidate':{'question':'q'},'feedback':[],'proposal':1}
        with ExitStack() as stack:
            for name in ('generate','review','equivalence','grade'):
                stack.enter_context(patch.object(pipeline,name,getattr(pipeline,name)))
            stack.enter_context(patch.object(pipeline,'api_message',pipeline.api_message))
            stack.enter_context(patch.object(pipeline,'request_json',return_value=(raw,[200])))
            c.install_gpt_adapter()
            with self.assertRaises(pipeline.UnknownOutcome) as failure:
                pipeline.review(None,'job',payload,{'api_base':'synthetic','api_model':'synthetic'},secret)
            self.assertIsNotNone(failure.exception.receipt)
            self.assertNotIn(secret,json.dumps(failure.exception.receipt))

    def test_adapter_requests_explicit_reasoning_without_changing_student_calls(self):
        raw = {'model':c.GPT_MODEL,'choices':[{'finish_reason':'stop',
               'message':{'content':'{"ok":true}'}}]}
        original_message = pipeline.api_message
        with patch.object(pipeline, 'api_message', original_message), \
             patch.object(pipeline, 'request_json', return_value=(raw,[200])) as request:
            c.install_gpt_adapter()
            pipeline.api_message('old','key','old','synthetic',thinking=True)
            self.assertEqual(request.call_args.args[1]['reasoning_effort'],'medium')
            self.assertNotIn('chat_template_kwargs',request.call_args.args[1])
            pipeline.api_message('old','key','old','synthetic',thinking=False)
            self.assertEqual(request.call_args.args[1]['reasoning_effort'],'low')

    def test_router_changes_only_expected_child_modules(self):
        class Fake:
            def __init__(self): self.commands=[]
            def Popen(self, args, *a, **kw): self.commands.append(args); return 1
        f=Fake(); router=c.ModuleRouter(f)
        router.Popen(['python','-m','stream_train.api_adaptive_external','--db','x'])
        router.Popen(['python','-m','stream_train.agnes_protocol_probe','--config','x'])
        router.Popen(['python','-m','another','x'])
        self.assertEqual(f.commands[0][2:4],['stream_train.gpt_continuation','_api_worker'])
        self.assertEqual(f.commands[1][2:4],['stream_train.gpt_continuation','_probe'])
        self.assertEqual(f.commands[2][2], 'another')


class RemoteStudentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.manifest=self.root/'backend.json'
        self.spec={'schema':'remote-student-v1','hostname':'synthetic-host',
            'address':'192.0.2.1','model':'student-8b','backend':'vllm',
            'vllm_version':'synthetic','precision':'float16',
            'gpu_indices':[1,6],'model_path':'/synthetic/model',
            'config_sha256':'a'*64,'tokenizer_sha256':'b'*64,'tokenizer_config_sha256':'d'*64,
            'weights_sha256_manifest':'c'*64}
        self.manifest.write_text(json.dumps(self.spec))
        env=patch.dict(os.environ,{'GPT_REMOTE_STUDENT_MANIFEST':str(self.manifest)})
        env.start();self.addCleanup(env.stop)
        self.db=self.root/'q.sqlite';self.s=c.SelfReviewFirstStore(self.db)
        self.s.bind('protocol',{'student_model':'student-8b','student_base':'http://127.0.0.1:18761/v1'})
        with self.s.connect() as db:
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT UNIQUE, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')

    def test_transient_student_retry_retains_seed_and_receipt(self):
        payload={'sample_id':'11223344','sample_index':0,'seed':int('11223344',16),'candidate':{'question':'synthetic'}}
        self.s.enqueue('student:11223344','student',payload)
        self.assertEqual(self.s.claim(['student'])[0],'student:11223344')
        with patch.object(c.time,'time',return_value=1000):
            self.s.finish('student:11223344',{'reason':'URLError','receipt':{'synthetic':True}},state='unknown')
        with self.s.connect() as db:
            old=json.loads(db.execute("SELECT result FROM jobs WHERE id='student:11223344'").fetchone()[0])
            jid,due=db.execute('SELECT retry_job_id,not_before FROM gpt_transient_retries_v1').fetchone()
        self.assertEqual((old['receipt'],old['_continuation_execution']['provider']),({'synthetic':True},'remote_vllm'))
        self.assertEqual(old['_continuation_execution']['student_hostname'],'synthetic-host')
        self.assertEqual(old['_continuation_execution']['tokenizer_config_sha256'],'d'*64)
        with patch.object(c.time,'time',return_value=due-1):self.assertIsNone(self.s.claim(['student']))
        with patch.object(c.time,'time',return_value=due):
            job=self.s.claim(['student']);self.assertEqual((job[0],job[2]),(jid,payload))
            self.s.finish(jid,{'text':'5','finish_reason':'stop'},state='done')
        self.assertIsNone(self.s.claim(['student']))

    def test_existing_grade_prevents_resampling(self):
        sid='11223344';self.s.enqueue('student:'+sid,'student',{'sample_id':sid,'seed':int(sid,16)})
        self.s.enqueue(pipeline.job_id('grade',sid),'grade',{'sample_id':sid})
        self.s.claim(['student']);self.s.finish('student:'+sid,{'reason':'TimeoutError'},state='unknown')
        with self.s.connect() as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM gpt_transient_retries_v1').fetchone()[0],0)

    def test_sixteen_retries_keep_samples_and_claim_once(self):
        payloads={}
        for i in range(16):
            sid=('%08x'%i);p={'sample_id':sid,'sample_index':i,'seed':int(sid,16)}
            payloads[sid]=p;self.s.enqueue('student:'+sid,'student',p)
        with patch.object(c.time,'time',return_value=1000):
            for i in range(16):
                job=self.s.claim(['student']);self.s.finish(job[0],{'reason':'http_503'},state='unknown')
        with patch.object(c.time,'time',return_value=1060):
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                jobs=list(pool.map(lambda _: self.s.claim(['student']),range(16)))
        self.assertEqual(len({j[0] for j in jobs}),16)
        self.assertEqual({j[2]['sample_id']:j[2] for j in jobs},payloads)
        self.assertIsNone(self.s.claim(['student']))

    def test_remote_binding_and_changed_manifest_preserve_response(self):
        self.s.enqueue('student:11223344','student',{'sample_id':'11223344','seed':int('11223344',16)})
        self.s.claim(['student']);self.spec['hostname']='changed';self.manifest.write_text(json.dumps(self.spec))
        self.s.finish('student:11223344',{'text':'synthetic','finish_reason':'stop'},
                      [('grade:synthetic','grade',{})])
        with self.s.connect() as db:
            state,result=db.execute("SELECT state,result FROM jobs WHERE id='student:11223344'").fetchone()
            self.assertEqual(state,'unknown');self.assertEqual(json.loads(result)['uncommitted_result']['text'],'synthetic')
            self.assertIsNone(db.execute("SELECT id FROM jobs WHERE id='grade:synthetic'").fetchone())
        with self.assertRaises(c.ContinuationError):self.s.claim(['student'])
        with self.assertRaises(c.ContinuationError):c.SelfReviewFirstStore(self.db)
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(c.ContinuationError):c.SelfReviewFirstStore(self.db)

    def test_unverified_weight_manifest_rejected(self):
        self.spec['weights_sha256_manifest']='not-verified';self.manifest.write_text(json.dumps(self.spec))
        with self.assertRaises(c.ContinuationError):c.remote_student_manifest()

    def test_tokenizer_config_hash_is_required_and_valid(self):
        del self.spec['tokenizer_config_sha256'];self.manifest.write_text(json.dumps(self.spec))
        with self.assertRaises(c.ContinuationError):c.remote_student_manifest()
        self.spec['tokenizer_config_sha256']='invalid';self.manifest.write_text(json.dumps(self.spec))
        with self.assertRaises(c.ContinuationError):c.remote_student_manifest()

    def test_wrong_model_alias_fails_before_claim(self):
        self.s.enqueue('student:11223344','student',{'sample_id':'11223344','seed':int('11223344',16)})
        with self.s.connect() as db:
            db.execute("UPDATE metadata SET value=? WHERE key='protocol'",(json.dumps({'student_model':'other-model'}),))
        with self.assertRaises(c.ContinuationError):self.s.claim(['student'])
        with self.s.connect() as db:
            self.assertEqual(db.execute("SELECT state FROM jobs WHERE id='student:11223344'").fetchone(),('pending',))


if __name__ == '__main__':
    unittest.main()
