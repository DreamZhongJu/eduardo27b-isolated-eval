import json,unittest,os,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from stream_train import remote_student_coordinator as m

MANIFEST={'hostname':'bogon','model_path':'/data/bzhang/models/Meta-Llama-3.1-8B-Instruct',
          'vllm_version':'0.6.6.post1','config_sha256':'a'*64,'tokenizer_sha256':'b'*64,'tokenizer_config_sha256':'c'*64,'weights_sha256_manifest':'d'*64,'gpu_indices':[1,6]}

def health():
 return {'schema':'remote-student-health-v1','ready':True,'hostname':'bogon','model_path':MANIFEST['model_path'],
         'dtype':'float16','vllm_version':'0.6.6.post1','model_config_sha256':{'config.json':'a'*64,'tokenizer.json':'b'*64,'tokenizer_config.json':'c'*64},'weights_sha256_manifest':'d'*64,
         'services':[{'gpu_index':1,'port':18861,'pid':101,'start_ticks':555,'uid':1000,'model_path':MANIFEST['model_path']},
                     {'gpu_index':6,'port':18862,'pid':102,'start_ticks':666,'uid':1000,'model_path':MANIFEST['model_path']}]}

class ControlTests(unittest.TestCase):
 def test_pins_identities_and_refuses_replacement(self):
  c=m.Control('x'*40,MANIFEST);data=health()
  with patch.object(c,'request',return_value=(200,json.dumps(data).encode())):
   c.health(ready=True);c.health(ready=True)
  data['services'][0]['start_ticks']+=1
  with patch.object(c,'request',return_value=(200,json.dumps(data).encode())):
   with self.assertRaises(m.RemoteError):c.health(ready=True)
 def test_refuses_wrong_port_or_model(self):
  c=m.Control('x'*40,MANIFEST);data=health();data['services'][1]['port']=18861
  with patch.object(c,'request',return_value=(200,json.dumps(data).encode())):
   with self.assertRaises(m.RemoteError):c.health(ready=True)
  data=health();data['model_config_sha256']['config.json']='c'*64
  with patch.object(c,'request',return_value=(200,json.dumps(data).encode())):
   with self.assertRaises(m.RemoteError):c.health(ready=True)
 def test_not_ready_does_not_pin(self):
  c=m.Control('x'*40,MANIFEST);data=health();data['ready']=False;data['services']=[]
  with patch.object(c,'request',return_value=(200,json.dumps(data).encode())):
   c.health();self.assertIsNone(c.pinned)
   with self.assertRaises(m.RemoteError):c.health(ready=True)
 def test_startup_failure_does_not_send_remote_stop(self):
  with tempfile.TemporaryDirectory() as d:
   work=Path(d);(work/'working.sqlite').touch();(work/'config.json').touch()
   token=work/'token';token.write_text('x'*40);os.chmod(token,0o600)
   manifest=work/'manifest';manifest.write_text('{}')
   a=SimpleNamespace(work=str(work),remote_manifest=str(manifest),token_file=str(token))
   cfg={'student_base':'http://127.0.0.1:18761/v1','student_model':'student-8b'}
   with patch.object(m.continuation,'validate_working'),patch.object(m.continuation,'remote_student_manifest',return_value={'manifest':MANIFEST}),patch.object(m.app,'config',return_value=cfg),patch.object(m.retry,'acquire_lock',side_effect=lambda x:os.open('/dev/null',os.O_RDONLY)),patch.object(m.pilot,'assert_no_other_workers',side_effect=m.pilot.PilotError('busy')),patch.object(m.Control,'stop') as stop:
    with self.assertRaises(m.pilot.PilotError):m.run(a)
    stop.assert_not_called()
 def test_ssh_forwards_only_loopback_and_no_secret(self):
  a=m.ssh_command();self.assertEqual(a.count('-L'),3)
  self.assertTrue(all('127.0.0.1:' in a[i+1] for i,x in enumerate(a) if x=='-L'))
  self.assertNotIn('token',' '.join(a).lower())

if __name__=='__main__':unittest.main()
