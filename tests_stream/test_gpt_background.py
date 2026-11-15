import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from stream_train import gpt_background as b


class BackgroundTests(unittest.TestCase):
    def test_format_probe_gets_three_extra_attempts_then_stops(self):
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(work=d)
            failures=[b.FormatPilotFailure() for _ in range(4)]
            with patch.object(b,'_run',side_effect=failures) as attempt, \
                 patch.object(b.time,'sleep') as sleep:
                with self.assertRaises(RuntimeError):b.run(args)
            self.assertEqual(attempt.call_count,4)
            self.assertEqual([x.args[0] for x in sleep.call_args_list],[60,120,240])

    def test_transient_pilot_releases_then_retries_with_backoff(self):
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(work=d)
            with patch.object(b,'_run',side_effect=[b.TransientPilotFailure(),
                    b.TransientPilotFailure(),None]) as attempt, \
                 patch.object(b.time,'sleep') as sleep:
                b.run(args)
            self.assertEqual(attempt.call_count,3)
            self.assertEqual([x.args[0] for x in sleep.call_args_list],[60,120])

    def test_permanent_pilot_error_is_not_retried(self):
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(work=d)
            with patch.object(b,'_run',side_effect=RuntimeError('pilot')) as attempt, \
                 patch.object(b.time,'sleep') as sleep:
                with self.assertRaises(RuntimeError):b.run(args)
            self.assertEqual(attempt.call_count,1)
            sleep.assert_not_called()

    def test_interrupt_waits_for_scoped_pilot_receipt(self):
        from unittest.mock import MagicMock
        proc=MagicMock()
        proc.wait.side_effect=[KeyboardInterrupt(),0]
        with patch.object(b,'start',return_value=proc),patch.object(b.signal,'signal'):
            with self.assertRaises(KeyboardInterrupt):b.run_pilot(['pilot'],None)
        self.assertEqual(proc.wait.call_count,2)
        proc.terminate.assert_not_called()

    def test_work_directory_lock_blocks_second_controller(self):
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(work=d)
            fd=b.retry.acquire_lock(Path(d)/'.gpt-background.lock')
            try:
                with patch.object(b,'_run') as execute:
                    with self.assertRaises(BlockingIOError):b.run(args)
                    execute.assert_not_called()
            finally:
                b.os.close(fd)
            self.assertTrue((Path(d)/'.gpt-background.lock').is_file())

    def test_waits_for_inflight_api_lock_before_cleanup(self):
        with patch.object(b.retry,'api_lock_path',return_value=Path('/tmp/fake-lock')), \
             patch.object(b.retry,'acquire_lock',side_effect=[BlockingIOError(),77]) as acquire, \
             patch.object(b.time,'sleep') as sleep:
            self.assertEqual(b.hold_quiescent_api_lock(),77)
        self.assertEqual(acquire.call_count,2)
        sleep.assert_called_once_with(30)

    def test_gpu_free_requires_no_process_and_low_memory(self):
        self.assertTrue(b.free({'used':8,'util':0,'pids':set()}))
        self.assertFalse(b.free({'used':8,'util':0,'pids':{12}}))
        self.assertFalse(b.free({'used':7000,'util':0,'pids':set()}))
        self.assertFalse(b.free({'used':8,'util':40,'pids':set()}))

    def test_wrong_physical_gpu_fails_closed(self):
        proc=SimpleNamespace(pid=100,poll=lambda:None)
        cards={'GPU-x':{'pids':set(),'used':0,'accounted':0},
               'GPU-y':{'pids':{100},'used':1000,'accounted':1000}}
        with patch.object(b,'gpu_snapshot',return_value=cards), \
             patch.object(b,'process_tree',return_value={100}):
            with self.assertRaises(RuntimeError):b.ensure_owned_gpu(proc,'GPU-x')

    def test_other_gpu_user_during_start_fails(self):
        proc=SimpleNamespace(pid=100,poll=lambda:None)
        with patch.object(b,'gpu_snapshot',return_value={'GPU-x':{'pids':{999},'used':1000,'accounted':1000}}), \
             patch.object(b,'process_tree',return_value={100}):
            with self.assertRaises(RuntimeError): b.service_ready(proc,18761,'student-8b','GPU-x')

    def test_successful_pilot_starts_guard_before_supervisor(self):
        with tempfile.TemporaryDirectory() as d:
            class Proc:
                def __init__(self,pid):self.pid=pid;self.returncode=0
                def poll(self):return None
            class Stopper(Proc):
                def __init__(self):super().__init__(103);self.calls=0
                def poll(self):
                    self.calls+=1
                    return None if self.calls==1 else 0
            class Lock:
                def close(self):pass
            processes=[Proc(101),Proc(102),Stopper(),Proc(104)]
            launches=[]
            def start(command,log,env=None):launches.append(command);return processes[len(launches)-1]
            args=SimpleNamespace(work=d,station_manifest='/manifest',model_dir='/model',key_file='/key',poll_seconds=60)
            cfg={'student_base':'http://127.0.0.1:18761/v1','student_model':'student-8b','namespace':'n'}
            with patch.object(b.continuation,'validate_working'),patch.object(b.app,'config',return_value=cfg), \
                 patch.object(b.pilot,'verify_manifest'),patch.object(b.pilot,'assert_no_other_workers'), \
                 patch.object(b.auto,'open_pidfd',return_value=33),patch.object(b.os,'close'), \
                 patch.object(b,'port_free'),patch.object(b,'acquire_gpu',return_value=('GPU-x',0,Lock())), \
                 patch.object(b,'gpu_snapshot',return_value={'GPU-x':{'index':0,'used':8,'util':0,'pids':set()}}), \
                 patch.object(b,'start',side_effect=start),patch.object(b,'service_ready'),patch.object(b,'ensure_owned_gpu'), \
                 patch.object(b.guard,'validate_service'),patch.object(b,'run_pilot',return_value=0), \
                 patch.object(b,'terminate'),patch.object(b,'stop_supervisor'), \
                 patch.object(b,'hold_quiescent_api_lock',return_value=44),patch.object(b.time,'sleep'):
                b._run(args)
            self.assertEqual(len(launches),4)
            self.assertIn('stream_train.gpt_auto_stop_student',launches[2])
            self.assertIn('supervise',launches[3])

    def test_failed_pilot_never_starts_formal_processes(self):
        with tempfile.TemporaryDirectory() as d:
            class Proc:
                pid=123
                def poll(self):return None
            class Lock:
                closed=False
                def close(self):self.closed=True
            proc=Proc();lock=Lock(); launches=[]
            args=SimpleNamespace(work=d,station_manifest='/manifest',model_dir='/model',key_file='/key',poll_seconds=60)
            cfg={'student_base':'http://127.0.0.1:18761/v1','student_model':'student-8b','namespace':'n'}
            def start(command,log,env=None):launches.append(command);return proc
            with patch.object(b.continuation,'validate_working'),patch.object(b.app,'config',return_value=cfg), \
                 patch.object(b.pilot,'verify_manifest'),patch.object(b.pilot,'assert_no_other_workers'), \
                 patch.object(b.auto,'open_pidfd',return_value=33),patch.object(b.os,'close'), \
                 patch.object(b,'port_free'),patch.object(b,'acquire_gpu',return_value=('GPU-x',0,lock)), \
                 patch.object(b,'gpu_snapshot',return_value={'GPU-x':{'index':0,'used':8,'util':0,'pids':set()}}), \
                 patch.object(b,'start',side_effect=start),patch.object(b,'service_ready'),patch.object(b,'ensure_owned_gpu'), \
                 patch.object(b.guard,'validate_service'),patch.object(b,'run_pilot',return_value=1), \
                 patch.object(b,'terminate') as terminate:
                with self.assertRaises(RuntimeError):b._run(args)
            self.assertEqual(len(launches),1)
            self.assertTrue(lock.closed)
            self.assertEqual(terminate.call_count,3)


if __name__=='__main__':unittest.main()
