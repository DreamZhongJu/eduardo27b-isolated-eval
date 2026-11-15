import unittest
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from stream_train import auto_stop_student as guard
from stream_train import gpt_auto_stop_student as m


class ContinuationStopTests(unittest.TestCase):
    def setUp(self):
        self.db = Path('/tmp/frozen-working.sqlite')
        self.args = ['python', '-m', 'stream_train.gpt_continuation',
                     '_student_worker', '--db', str(self.db),
                     '--config', '/tmp/config.json', 'student']

    def test_exact_wrapper_and_database_required(self):
        self.assertTrue(m.continuation_consumer(self.args, self.db))
        self.assertFalse(m.continuation_consumer(self.args, Path('/tmp/other.sqlite')))
        self.assertFalse(m.continuation_consumer(self.args[:3]+['status']+self.args[4:], self.db))
        self.assertFalse(m.continuation_consumer(self.args[:-1], self.db))
        with self.assertRaises(guard.GuardError):
            m.continuation_consumer(self.args+['--db', str(self.db)], self.db)

    def test_consumer_pid_identity_still_checked(self):
        with patch.object(guard, 'proc_info', return_value=(self.args, 42)):
            self.assertEqual(m.validate_consumer(123, self.db, 42), 42)
            with self.assertRaises(guard.GuardError):
                m.validate_consumer(123, self.db, 43)

    def test_other_process_uses_original_guard(self):
        with patch.object(guard, 'proc_info', return_value=(['python'], 42)), \
             patch.object(m, '_original_validate', side_effect=guard.GuardError('invalid')):
            with self.assertRaises(guard.GuardError):
                m.validate_consumer(123, self.db)

    def test_real_pidfd_terminates_only_fictitious_subprocess(self):
        child=subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
        fd=None
        try:
            fd=m.open_pidfd(child.pid)
            self.assertTrue(m.stop_and_wait(fd, timeout=5))
            self.assertEqual(child.wait(timeout=5), -15)
        finally:
            if fd is not None:
                os.close(fd)
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)

    def test_syscall_failure_does_not_use_kill(self):
        with patch.object(m, '_syscall', side_effect=guard.GuardError('blocked')), \
             patch.object(os, 'kill') as ordinary_kill:
            self.assertFalse(m.stop_and_wait(10))
            ordinary_kill.assert_not_called()


if __name__ == '__main__':
    unittest.main()
