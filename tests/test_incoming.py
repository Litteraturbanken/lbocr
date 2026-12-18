import concurrent.futures
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from lbocr import queue, window


class IncomingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / 'data'
        self.cache = self.root / 'cache'
        self.files = [self.root / 'first.pdf', self.root / 'second.pdf', self.root / 'third.pdf']
        for path in self.files:
            path.write_bytes(b'%PDF-test')

    def test_append_keeps_current_and_order(self):
        first = queue.add_incoming(self.data, self.files[:2])
        third = queue.add_incoming(self.data, self.files[2:])
        self.assertEqual([x['id'] for x in queue.incoming(self.data)], first + third)
        self.assertFalse(queue.skip_incoming(self.data, first[1]))
        self.assertTrue(queue.skip_incoming(self.data, first[0]))
        self.assertEqual([x['id'] for x in queue.incoming(self.data)], [first[1], third[0]])

    def test_accept_is_atomic_and_does_not_replace_later_inputs(self):
        first, second = queue.add_incoming(self.data, self.files[:2])
        with mock.patch.object(queue, '_spawn_worker'):
            job = queue.accept_incoming(self.data, self.cache, first, 'fraktur', True)
            with self.assertRaises(ValueError):
                queue.accept_incoming(self.data, self.cache, first, 'fraktur', True)
        self.assertEqual([x['id'] for x in queue.incoming(self.data)], [second])
        jobs = queue.snapshot(self.data, self.cache)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]['id'], job)
        self.assertTrue(jobs[0]['proof'])

    def test_simultaneous_accept_does_not_duplicate_job(self):
        ident = queue.add_incoming(self.data, self.files[:1])[0]
        def accept():
            try:
                return queue.accept_incoming(self.data, self.cache, ident, 'swe19', False)
            except ValueError:
                return None
        with mock.patch.object(queue, '_spawn_worker'):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: accept(), range(2)))
        self.assertEqual(sum(value is not None for value in results), 1)
        self.assertEqual(len(queue.snapshot(self.data, self.cache)), 1)

    def test_invalid_input_is_not_partially_added(self):
        with self.assertRaises(ValueError):
            queue.add_incoming(self.data, [self.files[0], self.root / 'missing.pdf'])
        self.assertEqual(queue.incoming(self.data), [])

    def test_one_window_launch_until_heartbeat_is_stale(self):
        exe = self.root / 'alfred-ui'
        exe.touch()
        ui = self.root / 'example.alfredui'
        ui.mkdir()
        with mock.patch.object(window, '_window_running', return_value=False), mock.patch.object(window.subprocess, 'Popen') as launch:
            self.assertTrue(window.ensure_open(self.data, ui, exe))
            self.assertFalse(window.ensure_open(self.data, ui, exe))
            self.assertEqual(launch.call_count, 1)
            window.mark_closed(self.data)
            self.assertTrue(window.ensure_open(self.data, ui, exe))
            self.assertEqual(launch.call_count, 2)

    def test_running_window_is_reused_even_without_heartbeat(self):
        exe = self.root / 'alfred-ui'
        exe.touch()
        ui = self.root / 'example.alfredui'
        ui.mkdir()
        with mock.patch.object(window, '_window_running', return_value=True), mock.patch.object(window.subprocess, 'Popen') as launch:
            self.assertFalse(window.ensure_open(self.data, ui, exe))
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
