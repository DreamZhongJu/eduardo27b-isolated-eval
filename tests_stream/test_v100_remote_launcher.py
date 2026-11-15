import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

p = Path(__file__).resolve().parents[1] / 'scripts' / 'v100_remote_launcher.py'
spec = importlib.util.spec_from_file_location('v100_remote_launcher', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class LauncherSafety(unittest.TestCase):
    def cards(self, pids=(), unaccounted=0):
        apps = [(x, 1000) for x in pids]
        return {i: {'index': i, 'used': sum(v for _, v in apps) + unaccounted,
                    'apps': apps} for i in (1, 6)}

    def test_own_gpu_accounting_is_accepted(self):
        m.verify_cards(self.cards((12,)), {12})

    def test_foreign_process_or_unexplained_memory_rejected(self):
        with self.assertRaises(RuntimeError):
            m.verify_cards(self.cards((12, 13)), {12})
        with self.assertRaises(RuntimeError):
            m.verify_cards(self.cards((), 513), set())

    def test_mismatched_reservation_is_never_signalled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'reserve.pid').write_text('12345')
            identity = {'uid': os.getuid(), 'state': 'S', 'start_ticks': 42,
                        'args': [b'python', b'/somebody/else.py']}
            with patch.object(m, 'ROOT', root), patch.object(m, 'proc_identity', return_value=identity), \
                    patch.object(m.os, 'kill') as kill:
                with self.assertRaises(RuntimeError):
                    m.release_reservation()
                kill.assert_not_called()

    def test_child_identity_checks_model_port_and_starttime(self):
        item = {'uid': 9, 'start_ticks': 12, 'model_path': '/model', 'port': 18861}
        valid = {'uid': 9, 'start_ticks': 12, 'state': 'S',
                 'args': [b'python', b'--model', b'/model', b'--port', b'18861']}
        self.assertTrue(m.matches_child(valid, item))
        self.assertFalse(m.matches_child(dict(valid, start_ticks=13), item))
        self.assertFalse(m.matches_child(dict(valid, args=[b'python', b'--port', b'18861']), item))
        self.assertTrue(m.matches_child(dict(valid, state='Z', args=[]), item))
        provisional = dict(item, start_ticks=None)
        self.assertTrue(m.matches_child(valid, provisional))
        self.assertTrue(m.matches_child(dict(valid, state='Z', args=[]), provisional))
        self.assertFalse(m.matches_child(dict(valid, args=[b'python']), provisional))

    def test_child_registered_even_when_identity_read_fails(self):
        child = Mock(pid=12345)
        children = []
        with patch.object(m.subprocess, 'Popen', return_value=child), \
                patch.object(m, 'proc_identity', side_effect=OSError('unavailable')):
            with self.assertRaises(OSError):
                m.start_owned(['synthetic'], {}, None, children, 1, 18861)
        self.assertEqual(len(children), 1)
        self.assertIs(children[0][0], child)
        self.assertIsNone(children[0][1]['start_ticks'])

    def test_current_process_identity(self):
        item = m.proc_identity(os.getpid())
        self.assertEqual(item['uid'], os.getuid())
        self.assertGreater(item['start_ticks'], 0)


if __name__ == '__main__':
    unittest.main()
