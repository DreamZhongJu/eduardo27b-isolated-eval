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
