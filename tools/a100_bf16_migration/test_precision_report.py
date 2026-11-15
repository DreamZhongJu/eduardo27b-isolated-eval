import hashlib, importlib.util, json, os, sqlite3, subprocess, sys, tempfile, unittest
from pathlib import Path
p=Path(__file__).resolve().parent/'precision_report.py'
s=importlib.util.spec_from_file_location('precision_report',p); report=importlib.util.module_from_spec(s);s.loader.exec_module(report)

class PrecisionTest(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(':memory:')
        self.db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE jobs(id TEXT PRIMARY KEY,kind TEXT,state TEXT,payload TEXT,result TEXT);')
        for k,v in [('gpt_remote_student_v1',{'sha256':'old-v100'}),('bf16_student_backend_v1',{'sha256':'new-bf16'})]:
            self.db.execute('insert into metadata values(?,?)',(k,json.dumps(v)))
    def add(self, candidate, index, mode, sid=None, record=None, source='source'):
        sid=sid or candidate+'-'+str(index)
        p={'source':{'source_id':source},'candidate':{'candidate_id':candidate},'sample_id':sid,'sample_index':index}
        e={'bf16':{'provider':'local_vllm_bf16','precision':'bfloat16','backend_manifest_sha256':'new-bf16'},
           'v100':{'provider':'remote_vllm','precision':'float16','backend_manifest_sha256':'old-v100'},
           'mismatch':{'provider':'remote_vllm','precision':'float16','backend_manifest_sha256':'different'},
           'old':{}}[mode]
        r={'_continuation_execution':e}
        self.db.execute('insert into jobs values(?,?,?,?,?)',(record or sid,'student','done',json.dumps(p),json.dumps(r)))
    def test_complete_partial_mixed_and_unverified(self):
        for i in range(16): self.add('pure',i,'bf16');self.add('old',i,'old');self.add('mix',i,'bf16' if i<8 else 'v100')
        for i in range(3): self.add('partial',i,'v100')
        self.add('unmatched',0,'mismatch')
        counts, cats, bad=report.summarize(self.db)
        self.assertEqual((counts['BF16'],counts['V100-FP16'],counts['未证实/其他'],bad),(24,11,17,0))
        self.assertEqual(cats['仅 BF16']['16份齐全'],1)
        self.assertEqual(cats['混合来源/精度']['16份齐全'],1)
        self.assertEqual(cats['仅 V100 FP16']['未齐全'],1)
        self.assertEqual(cats['仅未证实/其他']['候选数'],2)
    def test_duplicate_sample_across_candidates_counted_once(self):
        self.add('a',0,'bf16',sid='same',record='a')
        self.add('b',0,'v100',sid='same',record='b')
        counts,cats,bad=report.summarize(self.db)
        self.assertEqual(sum(counts.values()),1)
        self.assertEqual(counts['重复/冲突'],1)
        self.assertEqual(cats['重复/冲突']['候选数'],2)
        self.assertEqual(cats['重复/冲突']['16份齐全'],0)
    def test_invalid_ignored_and_unbound_precision_unverified(self):
        self.db.execute("delete from metadata where key='bf16_student_backend_v1'")
        self.add('x',0,'bf16')
        self.db.execute('insert into jobs values(?,?,?,?,?)',('bad','student','done','not-json','{}'))
        counts,cats,bad=report.summarize(self.db)
        self.assertEqual(bad,1)
        self.assertEqual(counts['未证实/其他'],1)
    def test_cli_is_read_only_and_omits_problem_and_answer(self):
        self.add('private-candidate',0,'bf16')
        self.db.execute("update jobs set payload=json_set(payload,'$.source.problem','sensitive-problem'), result=json_set(result,'$.text','sensitive-answer')")
        self.db.commit()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'queue.sqlite'
            out=sqlite3.connect(str(path)); self.db.backup(out); out.close()
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            result=subprocess.run([sys.executable,str(p),'--db',str(path)],capture_output=True,text=True,check=True)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)
            self.assertNotIn('sensitive-problem',result.stdout)
            self.assertNotIn('sensitive-answer',result.stdout)
            self.assertIn('仅 BF16',result.stdout)

if __name__=='__main__':unittest.main()
