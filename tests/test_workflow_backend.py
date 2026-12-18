import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lbocr import queue


class QueueTests(unittest.TestCase):
    def test_cancellation_and_publication_are_mutually_exclusive(self):
        import threading
        import time
        for _ in range(25):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with queue.connect(root) as db:
                    db.execute("INSERT INTO jobs(id,file,engine,proof,state,created) VALUES(?,?,?,?,?,?)", ("job", "/book.pdf", "fraktur", 0, "running", time.time()))
                barrier = threading.Barrier(2)
                outcome = {}
                def publish():
                    barrier.wait()
                    try:
                        queue.begin_publication(root, "job")
                        outcome["published"] = True
                    except KeyboardInterrupt:
                        outcome["published"] = False
                thread = threading.Thread(target=publish)
                thread.start()
                barrier.wait()
                outcome["cancelled"] = queue.cancel(root, "job")
                thread.join()
                self.assertNotEqual(outcome["cancelled"], outcome["published"])

    def test_enqueue_and_cancel_without_starting_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "book.pdf"
            pdf.write_bytes(b"pdf")
            with mock.patch.object(queue.subprocess, "Popen"):
                ident = queue.enqueue(root / "data", root / "cache", [pdf], "fraktur", True)[0]
            self.assertEqual(queue.snapshot(root / "data", root / "cache")[0]["state"], "queued")
            queue.cancel(root / "data", ident)
            self.assertEqual(queue.snapshot(root / "data", root / "cache")[0]["state"], "cancelled")

    def test_rejects_non_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "not-a-pdf.txt"
            path.write_text("x")
            with self.assertRaises(ValueError):
                queue.enqueue(root / "data", root / "cache", [path], "fraktur", False)

class RetentionAndPauseTests(unittest.TestCase):
    def test_cleanup_removes_old_terminal_jobs_and_logs_only(self):
        import datetime
        import uuid
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data'
            cache = Path(tmp) / 'cache'
            cache.mkdir()
            now = datetime.datetime(2026, 12, 17, tzinfo=datetime.timezone.utc).timestamp()
            old = datetime.datetime(2026, 11, 16, tzinfo=datetime.timezone.utc).timestamp()
            recent = datetime.datetime(2026, 12, 16, tzinfo=datetime.timezone.utc).timestamp()
            ids = [uuid.uuid4().hex for _ in range(3)]
            with queue.connect(root) as db:
                for ident, state, finished in zip(ids, ['done', 'failed', 'running'], [old, recent, old]):
                    db.execute('INSERT INTO jobs(id,file,engine,proof,state,created,finished) VALUES(?,?,?,?,?,?,?)', (ident, '/book.pdf', 'fraktur', 0, state, old, finished))
                    (cache / (ident + '.log')).write_text('log')
            queue.cleanup(root, cache, now)
            with queue.connect(root) as db:
                remaining = {row['id'] for row in db.execute('SELECT id FROM jobs')}
            self.assertEqual(remaining, set(ids[1:]))
            self.assertFalse((cache / (ids[0] + '.log')).exists())
            self.assertTrue((cache / (ids[2] + '.log')).exists())

    def test_pause_resume_at_boundary(self):
        import threading
        import time
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queue.set_paused(root, True)
            status = {}
            updated = threading.Event()
            thread = threading.Thread(target=queue.wait_if_paused, args=(root, status, updated.set))
            thread.start()
            self.assertTrue(updated.wait(3))
            self.assertTrue(status['paused'])
            queue.set_paused(root, False)
            thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertNotIn('paused', status)
