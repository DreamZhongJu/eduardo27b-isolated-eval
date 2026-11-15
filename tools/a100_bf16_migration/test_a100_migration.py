import hashlib, importlib.util, json, sqlite3, tempfile, unittest, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('bf16_migration', ROOT/'a100_migration.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
RUNTIME = ROOT/'runtime'

class MigrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='bf16-import-test-')
        self.root = Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()
    def bundle(self, started=False, corrupt=False):
        r = self.root/'input'; r.mkdir()
        dbpath = r/'working.sqlite'; db = sqlite3.connect(dbpath)
        db.executescript('''CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE jobs(id TEXT PRIMARY KEY,kind TEXT,payload TEXT,state TEXT,result TEXT,created REAL,updated REAL);
            CREATE TABLE gpt_continuation_lineage_v1(original_job_id TEXT PRIMARY KEY,attempt_job_id TEXT,original_state TEXT,kind TEXT,disposition TEXT,model TEXT);
            CREATE TABLE gpt_transient_retries_v1(retry_job_id TEXT PRIMARY KEY,root_job_id TEXT,parent_job_id TEXT,attempt_no INTEGER,not_before REAL);''')
        cfg = {'namespace':'train-demo','api_base':'https://api.agnes-ai.cn/v1','api_model':'agnes-3.0-flash',
               'student_base':'http://127.0.0.1:18761/v1','student_model':'student-8b'}
        protocol = dict(cfg); protocol['code_sha256'] = {name:m.digest(RUNTIME/'stream_train'/name) for name in ('__main__.py','pipeline.py','store.py')}
        (r/'model-required-sha256.txt').write_text('fake model checksum\n')
        runtime_info = {'precision':'float16','weights_sha256_manifest':m.digest(r/'model-required-sha256.txt')}
        (r/'runtime-manifest.json').write_text(json.dumps(runtime_info))
        remote_binding = {'manifest':runtime_info,'sha256':m.digest(r/'runtime-manifest.json')}
        for k,v in [('protocol',protocol),('gpt_continuation_v1',{'old':'gpt'}),('gpt_remote_student_v1',remote_binding)]:
            db.execute('INSERT INTO metadata VALUES(?,?)',(k,json.dumps(v)))
        add = lambda jid, kind, state, payload={}: db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?)',(jid,kind,json.dumps(payload),state,json.dumps({'old':True}),1,2))
        add('old-done','grade','unknown'); add('attempt-done','grade','done')
        add('old-pending','review','unknown'); add('attempt-pending','review','pending')
        add('old-unresolved','generate','unknown'); add('attempt-unknown','generate','unknown')
        add('old-transient','review','unknown'); add('attempt-transient','review','unknown'); add('transient-done','review','done')
        add('standalone-unknown','grade','unknown')
        add('sample-new','student','unknown',{'sample_id':'new'})
        add('sample-graded','student','unknown',{'sample_id':'done'})
        add('grade:'+hashlib.sha256(m.encode('done').encode()).hexdigest(),'grade','done')
        for old,attempt,kind in [('old-done','attempt-done','grade'),('old-pending','attempt-pending','review'),('old-unresolved','attempt-unknown','generate'),('old-transient','attempt-transient','review')]:
            db.execute('INSERT INTO gpt_continuation_lineage_v1 VALUES(?,?,?,?,?,?)',(old,attempt,'unknown',kind,'new_attempt','gpt'))
        db.execute('INSERT INTO gpt_transient_retries_v1 VALUES(?,?,?,?,?)',('transient-done','old-transient','attempt-transient',1,0))
        if started: add('unsafe-inflight','review','started')
        db.commit(); db.close()
        (r/'config.json').write_text(json.dumps(cfg))
        files={name:{'sha256':m.digest(r/name),'bytes':(r/name).stat().st_size} for name in m.FILES}
        if corrupt: files['config.json']['sha256']='0'*64
        manifest={'schema':m.SCHEMA,'namespace':'train-demo','files':files,'database':{'lineage_count':4,'transient_retry_count':1}}
        archive=self.root/'snapshot.zip'
        with zipfile.ZipFile(archive,'w') as z:
            for name in m.FILES:z.write(r/name,name)
            z.writestr('manifest.json',json.dumps(manifest))
        return archive
    def test_import_preserves_source_and_resolves_only_terminal_unknown(self):
        archive=self.bundle(); before=m.digest(archive); target=self.root/'new-run'
        m.migrate(archive,target,RUNTIME)
        self.assertEqual(m.digest(archive),before)
        db=sqlite3.connect(target/'working.sqlite')
        self.assertEqual(db.execute("select state from jobs where id='old-unresolved'").fetchone()[0],'unknown')
        self.assertEqual(db.execute("select state from jobs where id='attempt-done'").fetchone()[0],'done')
        self.assertEqual(db.execute("select count(*) from bf16_agnes_retry_v1").fetchone()[0],3)
        self.assertEqual({x[0] for x in db.execute('select root_job_id from bf16_agnes_retry_v1')},{'old-unresolved','standalone-unknown','sample-new'})
        self.assertEqual(db.execute("select value from metadata where key='gpt_continuation_v1'").fetchone()[0],json.dumps({'old':'gpt'}))
        self.assertEqual(json.loads(db.execute("select value from metadata where key='bf16_agnes_migration_v1'").fetchone()[0])['precision'],'bfloat16')
        db.close()
        with self.assertRaises(m.MigrationError): m.migrate(archive,target,RUNTIME)
    def test_started_remains_untouched_and_import_refused(self):
        archive=self.bundle(started=True); target=self.root/'new-run'
        with self.assertRaises(m.MigrationError):m.migrate(archive,target,RUNTIME)
        self.assertFalse(target.exists())
    def test_hash_mismatch_refused(self):
        archive=self.bundle(corrupt=True); target=self.root/'new-run'
        with self.assertRaises(m.MigrationError):m.migrate(archive,target,RUNTIME)
        self.assertFalse(target.exists())

if __name__=='__main__': unittest.main()
