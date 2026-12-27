import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

from lbocr.config import SWE19_PROMPT
from lbocr.fenrir.ask import RULE

sys.modules.setdefault("cv2", MagicMock())  # lbocr itself does not install it; nothing below uses it
from lbocr.layout import Line, save_lines
from lbocr.fenrir import server  # noqa: E402


class Fake(BaseHTTPRequestHandler):
    """Answers as vLLM does."""
    text, reason, seen = "Et ord.", "stop", []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append((self.path, body))
        if self.path.endswith("chat/completions"):
            answer = {"choices": [{"message": {"content": Fake.text}, "finish_reason": Fake.reason}]}
        else:
            answer = {"choices": [{"index": i, "prompt_logprobs": [None] + [{"7": {"logprob": -len(p)}}] * 2}
                                  for i, p in reversed(list(enumerate(body["prompt"])))]}
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class ServerTests(unittest.TestCase):
    def setUp(self):
        Fake.text, Fake.reason, Fake.seen = "Et ord.", "stop", []
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def test_one_reading(self):
        im = Image.new("RGB", (300, 400), "white")
        self.assertEqual(server.Server(self.url).read(im, 2048, rule=RULE), ("Et ord.", True))
        picture, words = Fake.seen[0][1]["messages"][0]["content"]
        self.assertTrue(picture["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(words["text"], SWE19_PROMPT + RULE)
        Fake.reason = "length"
        self.assertFalse(server.Server(self.url).read(im, 2048)[1])

    def test_losses_keep_the_order_of_the_strings(self):
        strings = ["a" * n for n in range(2, 72)]  # more than one request
        self.assertEqual(server.Server(self.url).losses(strings), [2 * len(s) for s in strings])
        with self.assertRaises(ValueError):
            server.Server(self.url).losses(["<|im_end|>"])

    def test_echoes_are_not_text(self):
        for text in ("Do not write anything but the actual transcription!", ".", "", "…\n—",
                     "the\nDo not write anything but the actual transcription!" + RULE,  # from a real page
                     "Do not write anything but the actual tranſcription!",
                     "12\nDistinguish it from a curved comma. Preserve ä and", SWE19_PROMPT + "\n" + SWE19_PROMPT):
            self.assertEqual(server.without_echo(text), "", text)
        for text in ("A", "12", "the text", "Et ord.", "Et ord.\n\n  Et till. ", "Do not write"):
            self.assertEqual(server.without_echo(text), text)

    def test_text_beside_an_echo_is_kept(self):
        page = "Hwar och en ſom wil wara wiſ,\nhan läſe thetta med flit."
        self.assertEqual(server.without_echo(f"{page}\n{SWE19_PROMPT}{RULE}"), page)
        first, second = page.split("\n")
        self.assertEqual(server.without_echo(f"{first}\n{SWE19_PROMPT}\n{second}"), page)

    def test_a_folder_can_be_continued(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"), \
                patch.object(server, "ProcessPoolExecutor", ThreadPoolExecutor):
            scans = [Path(d, f"{n}.png") for n in "ab"]
            for s in scans:
                Image.new("RGB", (300, 400), "white").save(s)
            out = Path(d, "texts")
            out.mkdir()
            (out / "a.txt").write_text("done before")
            self.assertEqual(server.read(self.url, scans, out, fast=True, workers=2), [])
            self.assertEqual({p.name: p.read_text() for p in out.iterdir()}, {"a.txt": "done before", "b.txt": "Et ord."})
            self.assertEqual(len(Fake.seen), 1)
            Fake.reason = "length"
            (out / "b.txt").unlink()
            self.assertEqual(server.read(self.url, scans, out, fast=True, workers=2), ["b.png"])
            self.assertFalse((out / "b.txt").exists())

    def test_scans_without_lines_are_not_read(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"), \
                patch.object(server, "ProcessPoolExecutor", ThreadPoolExecutor):
            scans, lines, out = [Path(d, f"{n}.png") for n in "ab"], Path(d, "lines"), Path(d, "texts")
            for s in scans:
                Image.new("RGB", (300, 400), "white").save(s)
            lines.mkdir()
            save_lines(lines / "a.json", [])
            with self.assertRaises(SystemExit):
                server.read(self.url, scans, out, fast=True, workers=2, lines=lines)
            save_lines(lines / "b.json", [Line("Et ord.", 0, 0, 9, 9, [])])
            self.assertEqual(server.read(self.url, scans, out, fast=True, workers=2, lines=lines), [])
            self.assertEqual({p.name: p.read_text() for p in out.iterdir()}, {"a.txt": "", "b.txt": "Et ord."})
            self.assertEqual(len(Fake.seen), 1)


if __name__ == "__main__":
    unittest.main()
