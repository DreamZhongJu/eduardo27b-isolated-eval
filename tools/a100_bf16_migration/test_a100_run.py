import hashlib
import json
import os
import sqlite3
import signal
import subprocess
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import a100_run as a
from stream_train import gpt_continuation as c, pipeline
from stream_train.store import Store, encode


class A100RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='bf16-a100-test-')
        self.root = Path(self.tmp.name)
        self.db = self.root/'working.sqlite'
        Store(self.db)
        self.cfg = {'namespace':'test', 'student_model':'student-8b', 'student_base':'http://127.0.0.1:18761/v1',
                    'api_model':'agnes-3.0-flash', 'api_base':'https://api.agnes-ai.cn/v1'}
        self.manifest = self.root/'backend.json'
        h='a'*64
        self.manifest.write_text(json.dumps({'schema':'bf16-student-v1', 'hostname':'synthetic',
            'address':'127.0.0.1', 'model':'student-8b', 'backend':'vllm', 'vllm_version':'0.18.0',
            'precision':'bfloat16', 'model_path':'/synthetic/model', 'config_sha256':h,
            'tokenizer_sha256':h, 'tokenizer_config_sha256':h, 'weights_sha256_manifest':h,
            'gpu_indices':[0]}))
        self.env = mock.patch.dict(os.environ, {'BF16_STUDENT_MANIFEST':str(self.manifest)})
        self.env.start()
        with sqlite3.connect(self.db) as db:
            db.execute('INSERT INTO metadata VALUES (?,?)', ('protocol',encode(self.cfg)))
            db.execute('CREATE TABLE gpt_continuation_lineage_v1 (original_job_id TEXT PRIMARY KEY, attempt_job_id TEXT, original_state TEXT, kind TEXT, disposition TEXT, model TEXT)')
            db.execute('CREATE TABLE gpt_transient_retries_v1 (retry_job_id TEXT PRIMARY KEY, root_job_id TEXT, parent_job_id TEXT UNIQUE, attempt_no INTEGER, not_before REAL, UNIQUE(root_job_id,attempt_no))')
            db.execute('CREATE TABLE bf16_agnes_retry_v1 (root_job_id TEXT PRIMARY KEY, parent_job_id TEXT, attempt_job_id TEXT UNIQUE, kind TEXT, created_unix REAL)')
            db.execute('INSERT INTO metadata VALUES (?,?)',('gpt_remote_student_v1',encode({'old':'v100'})))
    def tearDown(self):
        self.env.stop(); self.tmp.cleanup()
    def test_workers_use_packaged_runtime_even_without_pythonpath_and_with_shadow_cwd(self):
        shadow = self.root/'stream_train'; shadow.mkdir()
        (shadow/'__init__.py').write_text('raise RuntimeError("wrong project")\n')
        with mock.patch.dict(os.environ, {}, clear=True):
            env=a.runtime_environment()
            self.assertEqual(env['PYTHONPATH'], str(a.ROOT/'runtime'))
            a.verify_child_runtime(env)
            # Match launch(): cwd is the tool directory, not the caller's cwd.
            result=subprocess.run([sys.executable,'-m','stream_train.agnes_protocol_probe','--help'],
                                  cwd=str(a.ROOT), env=env, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('--config',result.stdout)
            code="import subprocess,sys; subprocess.run([sys.executable,'-c'," \
                 "'import pathlib,stream_train; print(pathlib.Path(stream_train.__file__).resolve())'],check=True)"
            nested=subprocess.run([sys.executable,'-c',code],cwd=str(a.ROOT),env=env,text=True,capture_output=True,timeout=30)
            self.assertEqual(nested.returncode,0,nested.stderr)
            self.assertEqual(nested.stdout.strip(),str((a.ROOT/'runtime'/'stream_train'/'__init__.py').resolve()))

    def test_safe_error_does_not_echo_provider_response(self):
        self.assertIn('所选 GPU 已被占用', a.safe_error(ValueError('所选 GPU 已被占用')))
        self.assertNotIn('synthetic-sensitive-answer', a.safe_error(ValueError('synthetic-sensitive-answer')))

    def test_model_checks_every_required_file(self):
        model=self.root/'model'; model.mkdir()
        lines=[]
        for name in sorted(a.EXPECTED_NAMES):
            b=('contents:'+name).encode(); (model/name).write_bytes(b)
            lines.append(hashlib.sha256(b).hexdigest()+'  ./'+name)
        manifest=self.root/'files.txt'; manifest.write_text('\n'.join(lines)+'\n')
        _, data=a.verify_model(model, manifest)
        self.assertEqual(len(data),9)
        (model/'model-00004-of-00004.safetensors').write_text('changed')
        with self.assertRaises(ValueError):a.verify_model(model,manifest)
    def test_explicit_bf16_and_agnes_recorded_for_new_sample(self):
        candidate={'candidate_id':'q1','origin':'self_generated','question':'2+3?', 'answer':'5'}
        payload={'source':{'source_id':'x'},'candidate':candidate,'sample_id':'sample1','seed':7,'sample_index':0}
        Store(self.db).enqueue('student:sample1','student',payload)
        orig = pipeline.request_json
        def fake(url, body, key, **kwargs):
            if url.startswith('http://127.0.0.1:18761/'):
                return {'model':'student-8b','choices':[{'finish_reason':'stop','message':{'content':'\\boxed{5}'}}]}, [200]
            if url.startswith('https://api.agnes-ai.cn/v1/'):
                result={'decision':'correct','final_answer_complete':'yes','student_final_answer':'5','reason':'equal'}
                return {'model':'agnes-3.0-flash','choices':[{'finish_reason':'stop','message':{'content':json.dumps(result)}}]}, [200]
            raise AssertionError('unexpected outbound endpoint')
        try:
            with mock.patch.object(pipeline,'request_json',side_effect=fake):
                a.fallback_pilot(self.db,self.cfg,'not-a-real-key')
        finally:
            pipeline.request_json = orig
        grade_id=pipeline.job_id('grade','sample1')
        with sqlite3.connect(self.db) as db:
            rows=dict(db.execute("SELECT id,result FROM jobs WHERE id IN (?,?)",('student:sample1',grade_id)).fetchall())
            old=json.loads(db.execute("SELECT value FROM metadata WHERE key='gpt_remote_student_v1'").fetchone()[0])
        student=json.loads(rows['student:sample1'])['_continuation_execution']
        grade=json.loads(rows[grade_id])['_continuation_execution']
        self.assertEqual((student['provider'],student['precision']),('local_vllm_bf16','bfloat16'))
        self.assertEqual((grade['provider'],grade['requested_model']),('agnes_direct','agnes-3.0-flash'))
        self.assertEqual(old,{'old':'v100'})
    def test_retry_keeps_original_root_and_advances_counter(self):
        with sqlite3.connect(self.db) as db:
            for job,state in [('old','unknown'),('old-retry','unknown'),('bf16-job','started')]:
                db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?)',(job,'review','{}',state,'{}',1,1))
            db.execute('INSERT INTO gpt_transient_retries_v1 VALUES(?,?,?,?,?)',('old-retry','old','old',1,0))
            db.execute('INSERT INTO bf16_agnes_retry_v1 VALUES(?,?,?,?,?)',('old','old-retry','bf16-job','review',1))
        store=c.SelfReviewFirstStore(self.db)
        store.finish('bf16-job',{'reason':'http_503'},state='unknown')
        with sqlite3.connect(self.db) as db:
            rows=db.execute("SELECT root_job_id,attempt_no FROM gpt_transient_retries_v1 ORDER BY attempt_no").fetchall()
        self.assertEqual(rows,[('old',1),('old',2)])
    def test_cleanup_stops_worker_and_service_after_supervisor_error(self):
        worker=mock.Mock(); worker.poll.return_value=None
        with mock.patch.object(a,'stop_supervisor',side_effect=RuntimeError('synthetic')) as sup, \
             mock.patch.object(a,'stop_worker') as sw, mock.patch.object(a,'stop_service') as ss:
            with self.assertRaises(RuntimeError):a.cleanup_processes(object(),worker,object())
            sup.assert_called_once();sw.assert_called_once_with(worker);ss.assert_called_once()
    def test_agnes_quota_waits_without_gpu(self):
        def fail(*args,**kwargs):
            print(json.dumps({'stage':'generate','status':'failed','category':'auth','reason':'http_402'}))
            return False
        stop=mock.Mock();stop.is_set.return_value=False;stop.wait.return_value=True
        with mock.patch.object(a.api_probe,'probe',side_effect=fail), mock.patch.object(a,'check_free') as gpu:
            self.assertFalse(a.preflight_agnes(self.cfg,'synthetic',stop,initial_delay=1))
            gpu.assert_not_called();stop.wait.assert_called_once_with(1)
    def test_fallback_only_synthetic_when_no_work(self):
        self.assertEqual(a.fallback_pilot(self.db,self.cfg,'synthetic'), 'synthetic_only')
    def test_service_session_dies_when_supervisor_dies(self):
        import textwrap
        package=self.root/'vllm'/'entrypoints'/'openai';package.mkdir(parents=True)
        for path in (self.root/'vllm',self.root/'vllm'/'entrypoints',package):
            (path/'__init__.py').write_text('')
        nested=self.root/'nested.pid'
        (package/'api_server.py').write_text("import os,subprocess,sys,time\n"
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
            "open(os.environ['TEST_NESTED_PID'],'w').write(str(p.pid))\n"
            "time.sleep(60)\n")
        state=self.root/'service.json'; wrapper=self.root/'wrapper.pid'
        code="""import os,subprocess,sys,time
p=subprocess.Popen([sys.executable,sys.argv[1],'--parent-pid',str(os.getpid()),'--model','/synthetic','--max-num-seqs','1','--state-file',sys.argv[2]],start_new_session=True)
open(sys.argv[3],'w').write(str(p.pid))
time.sleep(60)
"""
        env=os.environ.copy();env['PYTHONPATH']=str(self.root);env['TEST_NESTED_PID']=str(nested)
        proc=subprocess.Popen([sys.executable,'-c',code,str(a.ROOT/'a100_service_child.py'),str(state),str(wrapper)],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            deadline=time.monotonic()+15
            while time.monotonic()<deadline and (not state.exists() or not nested.exists()):time.sleep(.1)
            self.assertTrue(state.exists() and nested.exists(), 'synthetic service failed to launch')
            details=json.loads(state.read_text()); ids=[details['wrapper_pid'],details['service_pid'],int(nested.read_text())]
            proc.kill();proc.wait(timeout=5)
            def live(pid):
                try:return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
                except FileNotFoundError:return False
            deadline=time.monotonic()+12
            while time.monotonic()<deadline and any(live(pid) for pid in ids):time.sleep(.2)
            self.assertFalse(any(live(pid) for pid in ids),'owned service process survived')
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            if wrapper.exists():
                pid=int(wrapper.read_text())
                try:
                    if os.getpgid(pid)==pid:os.killpg(pid,signal.SIGKILL)
                except ProcessLookupError:pass
    def test_no_import_marker_refuses_before_api_or_gpu(self):
        args=type('Args',(),{'work':str(self.root),'model_dir':str(self.root),'key_file':str(self.root/'key'),
                            'gpu':0,'workers':32,'max_num_seqs':32})()
        (self.root/'key').write_text('synthetic')
        with mock.patch.object(a.api_probe,'probe') as ap, mock.patch.object(a,'gpu_info') as gpu:
            with self.assertRaises(ValueError):a.run(args)
            ap.assert_not_called();gpu.assert_not_called()

if __name__ == '__main__':unittest.main()
