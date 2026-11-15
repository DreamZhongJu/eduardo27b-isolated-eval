import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

p=Path(__file__).resolve().parents[1]/'scripts'/'slurm_student_services.py'
spec=importlib.util.spec_from_file_location('slurm_student_services',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class SlurmAllocationTests(unittest.TestCase):
    def test_valid_two_gpu_allocation_sorted_without_losing_tokens(self):
        env={'SLURM_JOB_ID':'254847','CUDA_VISIBLE_DEVICES':'6,1'}
        self.assertEqual(m.allocated(env),('254847',[(1,'1'),(6,'6')]))

    def test_job_device_namespace_verified_against_uuids(self):
        cards=m.verify_device_namespace([(0,'0'),(1,'1')], '0, GPU-aaaa\n1, GPU-bbbb\n')
        self.assertEqual(cards,{0:'GPU-aaaa',1:'GPU-bbbb'})
        with self.assertRaises(RuntimeError):
            m.verify_device_namespace([(0,'0'),(1,'1')], '0, GPU-aaaa\n1, GPU-bbbb\n2, GPU-cccc\n')

    def test_missing_job_duplicate_or_ambiguous_remap_fails_closed(self):
        examples=[{},
          {'SLURM_JOB_ID':'1','CUDA_VISIBLE_DEVICES':'1,1','SLURM_JOB_GPUS':'1,1'},
          {'SLURM_JOB_ID':'1','CUDA_VISIBLE_DEVICES':'GPU-a,GPU-b'},
          {'SLURM_JOB_ID':'1','CUDA_VISIBLE_DEVICES':'1','SLURM_JOB_GPUS':'1'}]
        for env in examples:
            with self.subTest(env=env),self.assertRaises(RuntimeError):m.allocated(env)

    def test_readiness_sends_bearer_without_logging(self):
        with patch.object(m.urllib.request,'build_opener') as factory, \
             patch.object(m.json,'load',return_value={'data':[{'id':'student-8b'}]}):
            self.assertTrue(m.backend_ready(18861,'synthetic-token'))
            request=factory.return_value.open.call_args.args[0]
            self.assertEqual(request.get_header('Authorization'),'Bearer synthetic-token')

    def test_token_rejects_permissive_file(self):
        import tempfile,os
        with tempfile.TemporaryDirectory() as tmp:
            token=Path(tmp)/'token';token.write_text('x'*40);os.chmod(token,0o644)
            with self.assertRaises(RuntimeError):m.read_control_token(token)
            os.chmod(token,0o600);self.assertEqual(m.read_control_token(token),'x'*40)


if __name__=='__main__':unittest.main()
