import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from lbocr import queue

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / 'alfred/ocr-manager.alfredui'


class UILayoutTests(unittest.TestCase):
    def test_window_does_not_reserve_a_bottom_status_bar(self):
        ui = json.loads((UI / 'ui.json').read_text())
        children = ui['window']['root']['components']
        self.assertFalse(any(c.get('constraints', {}).get('region') == 'bottom' for c in children))
        self.assertTrue(all(b['bordered'] for b in children[0]['components'][1]['components']))

    def test_every_engine_can_be_chosen(self):
        from lbocr import config

        def pickers(node):
            if isinstance(node, dict):
                if node.get('id') == 'engine':
                    yield node
                node = list(node.values())
            if isinstance(node, list):
                for child in node:
                    yield from pickers(child)

        picker, = pickers(json.loads((UI / 'review.json').read_text()))
        self.assertEqual({item['value'] for item in picker['items']}, set(config.ENGINES))

    def test_progress_changes_from_blue_to_green(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, cache = root / 'data', root / 'cache'
            cache.mkdir()
            ident = uuid.uuid4().hex
            with queue.connect(data) as db:
                db.execute('INSERT INTO jobs(id,file,engine,proof,state,created) VALUES(?,?,?,?,?,?)', (ident, '/book.pdf', 'fraktur', 0, 'running', time.time()))
            (cache / (ident + '.status.json')).write_text(json.dumps({'page': 1, 'pages': 3}))
            env = dict(os.environ, alfred_workflow_data=str(data), alfred_workflow_cache=str(cache))
            def row():
                result = json.loads(subprocess.check_output([sys.executable, '-B', str(UI / 'scripts/ui.py'), 'pulse', 'queue', ''], env=env, text=True))
                return result['update']['ids']['job_list']['data']['src'][0]
            running = row()
            self.assertFalse(running['bar_running.hidden'])
            self.assertTrue(running['bar_done.hidden'])
            with queue.connect(data) as db:
                db.execute("UPDATE jobs SET state='done', finished=? WHERE id=?", (time.time(), ident))
            done = row()
            self.assertTrue(done['bar_running.hidden'])
            self.assertFalse(done['bar_done.hidden'])
            self.assertEqual(done['bar_done.progress'], 1)

    def test_history_includes_recent_and_old_finished_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, cache = root / 'data', root / 'cache'
            cache.mkdir()
            ids = [uuid.uuid4().hex for _ in range(3)]
            now = time.time()
            with queue.connect(data) as db:
                for ident, state, finished in zip(ids, ['done', 'done', 'running'], [now - 60, now - 9000, None]):
                    db.execute('INSERT INTO jobs(id,file,engine,proof,state,created,finished) VALUES(?,?,?,?,?,?,?)', (ident, '/book.pdf', 'fraktur', 0, state, now - 10000, finished))
            env = dict(os.environ, alfred_workflow_data=str(data), alfred_workflow_cache=str(cache))
            def ids_for(view):
                result = json.loads(subprocess.check_output([sys.executable, '-B', str(UI / 'scripts/ui.py'), 'pulse', view, ''], env=env, text=True))
                return {item['uid'] for item in result['update']['ids']['job_list']['data']['src']}
            self.assertEqual(ids_for('queue'), {ids[0], ids[2]})
            self.assertEqual(ids_for('history'), {ids[0], ids[1]})

    def test_selected_view_button_is_disabled(self):
        result = json.loads(subprocess.check_output([sys.executable, '-B', str(UI / 'scripts/ui.py'), 'view', 'history'], text=True))
        self.assertTrue(result['update']['ids']['queue_view']['enabled'])
        self.assertFalse(result['update']['ids']['history_view']['enabled'])


if __name__ == '__main__':
    unittest.main()
