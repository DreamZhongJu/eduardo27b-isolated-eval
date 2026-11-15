import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('snapshot_export', HERE / 'export_snapshot.py')
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def fixture(path):
    db = sqlite3.connect(str(path))
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA wal_autocheckpoint=0')
    db.execute('CREATE TABLE jobs(id TEXT, kind TEXT, state TEXT, payload TEXT, result TEXT)')
    db.execute('CREATE TABLE metadata(key TEXT, value TEXT)')
    db.execute('CREATE TABLE gpt_continuation_lineage_v1(original_job_id TEXT, attempt_job_id TEXT)')
    db.execute('CREATE TABLE gpt_transient_retries_v1(retry_job_id TEXT, root_job_id TEXT)')
    db.execute('CREATE TABLE gpt_pilot_receipts_v1(job_id TEXT, receipt TEXT)')
    db.executemany('INSERT INTO metadata VALUES (?,?)', [
        ('source_sha256', json.dumps('a'*64)), ('protocol', '{}'),
        ('gpt_continuation_v1', '{}'), ('gpt_remote_student_v1', '{}')])
    db.executemany('INSERT INTO jobs VALUES (?,?,?,?,?)', [
        ('sample-1','student','done','{"x":1}','{"text":"5"}'),
        ('sample-2','student','started','{"x":2}',None),
        ('grade-old','grade','unknown','{"sample_id":"sample-1"}',None)])
    db.execute("INSERT INTO gpt_continuation_lineage_v1 VALUES ('grade-old','retry-1')")
    db.commit()
    return db


class ExportTests(unittest.TestCase):
    def test_backup_includes_committed_wal_and_preserves_uncertain(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); src = fixture(p/'live.sqlite')
            self.assertTrue((p/'live.sqlite-wal').stat().st_size > 0)
            e.backup_db(p/'live.sqlite',p/'copy.sqlite')
            q=e.inspect_db(p/'copy.sqlite')
            self.assertEqual(q['started_total'],1)
            self.assertEqual(q['counts']['grade']['unknown'],1)
            self.assertEqual(q['lineage_count'],1)
            b=sqlite3.connect(str(p/'copy.sqlite'))
            self.assertEqual(b.execute('SELECT COUNT(*) FROM jobs').fetchone()[0],3)
            self.assertEqual(src.execute("SELECT state FROM jobs WHERE id='sample-2'").fetchone()[0],'started')
            b.close(); src.close()

    def test_scan_blocks_possible_key(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'db.sqlite'; db=fixture(p)
            db.execute('UPDATE jobs SET payload=? WHERE id=?', ('cpk-' + 'x'*32, 'sample-1'))
            db.commit(); db.close()
            with self.assertRaises(e.ExportError):e.secret_scan(p)

    def test_manifest_counts_and_file_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); db=fixture(p/'working.sqlite'); db.close()
            (p/'config.json').write_text(json.dumps({'namespace':'example','api_base':'https://example.invalid/v1','api_model':'agnes','student_base':'http://127.0.0.1/v1','student_model':'student-8b'}))
            (p/'runtime-manifest.json').write_text('{}'); (p/'model-required-sha256.txt').write_text('synthetic')
            m=e.make_manifest(p,p,p,p,{'initial_manifest':'b'*64,'code.py':'c'*64})
            self.assertEqual(m['schema'],e.SCHEMA)
            self.assertEqual(m['database']['counts']['student']['started'],1)
            self.assertEqual(m['files']['working.sqlite']['sha256'],e.digest(p/'working.sqlite'))
            self.assertIn('model-required-sha256.txt',m['files'])
            self.assertEqual(m['started_policy'],'preserved_unmodified_do_not_resubmit_automatically')

    def test_drain_only_target_and_hold_lock(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); work=p/'work'; work.mkdir(); (work/'.gpt-background.lock').touch()
            pkg=p/'stream_train';pkg.mkdir(); (pkg/'__init__.py').write_text('')
            (pkg/'slurm_student_coordinator.py').write_text('''import fcntl,sys,time,signal\nf=open(sys.argv[sys.argv.index("--work")+1]+"/.gpt-background.lock","r+")\nfcntl.flock(f,fcntl.LOCK_EX)\nsignal.signal(signal.SIGTERM,lambda *_:sys.exit(0))\nprint("READY",flush=True)\nwhile True: time.sleep(1)\n''')
            env=os.environ.copy();env['PYTHONPATH']=str(p)
            proc=subprocess.Popen([sys.executable,'-m',e.MODULE,'--work',str(work)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                self.assertEqual(proc.stdout.readline().strip(),'READY')
                self.assertEqual(len(e.work_processes(work)['coordinator']),1)
                fd=e.drain_and_lock(work,10)
                try:
                    self.assertTrue(proc.wait(timeout=5)==0)
                    self.assertFalse(any(e.work_processes(work).values()))
                finally:os.close(fd)
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                proc.stdout.close();proc.stderr.close()

    def test_complete_archive_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); work=p/'work'; work.mkdir(); src=fixture(work/'working.sqlite')
            (work/'config.json').write_text(json.dumps({'namespace':'example','api_base':'https://example.invalid/v1','api_model':'agnes','student_base':'http://127.0.0.1/v1','student_model':'student-8b'}))
            model=p/'model-required-sha256.txt';model.write_text('fake model manifest')
            runtime=p/'runtime.json';runtime.write_text(json.dumps({'weights_sha256_manifest':e.digest(model)}))
            code=p/'code'/'stream_train';code.mkdir(parents=True)
            for name in ('pipeline.py','gpt_continuation.py','remote_student_coordinator.py','slurm_student_coordinator.py'):
                (code/name).write_text('# synthetic code\n')
            out=p/'bundle.zip'
            e.export_locked(work,runtime,code.parent,out,model)
            with zipfile.ZipFile(out) as z:
                self.assertEqual(set(z.namelist()), {'working.sqlite','config.json','runtime-manifest.json','model-required-sha256.txt','manifest.json'})
                m=json.loads(z.read('manifest.json'))
                self.assertEqual(m['database']['started_total'],1)
                self.assertEqual(m['files']['working.sqlite']['sha256'], __import__('hashlib').sha256(z.read('working.sqlite')).hexdigest())
            before=e.digest(out)
            with self.assertRaises(e.ExportError):e.export_locked(work,runtime,code.parent,out,model)
            self.assertEqual(e.digest(out),before)
            src.close()


if __name__ == '__main__':unittest.main()
