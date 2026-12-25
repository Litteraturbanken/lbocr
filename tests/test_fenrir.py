import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from PIL import Image

from lbocr import config, install, pipeline
from lbocr.layout import Line
from lbocr.pages import Pages
from lbocr.vlm import PageFailed, VLMError, runaway
from lbocr.fenrir import text
from lbocr.fenrir.client import Fenrir


def line(words="Hej alla", y=100.0):
    n = len(words)
    return Line(words, 50, y, 50 + 10 * n, y + 30, [(50.0, y + 22), (50.0 + 10 * n, y + 22)],
                [50 + 10.0 * i for i in range(n)], [60 + 10.0 * i for i in range(n)])


class Home(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name, value in (("HOME", self.dir / "home"), ("CONFIG_FILE", self.dir / "home/config.json")):
            p = patch.object(config, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.book = self.dir / "book.pdf"
        with pymupdf.open() as doc:
            for _ in range(3):
                doc.new_page(width=300, height=400)
            doc.save(self.book)


class ResumeTests(Home):
    def engines(self, *results):
        e = MagicMock(version="fenrir-1 test", crashed=False)
        e.lines.return_value = [line()]
        e.read.side_effect = results
        return e

    def run_book(self, engines, **opts):
        self.log = []
        return pipeline.process(self.book, pipeline.Options(engine="fenrir", txt=True, **opts), engines, self.log.append)

    def test_rerun_continues_after_a_failure_and_then_forgets(self):
        first = self.engines("Ett", "Två", VLMError("stopped"))
        with self.assertRaises(VLMError):
            self.run_book(first)
        self.assertEqual(list(self.dir.glob("*.ocr-*")), [])
        second = self.engines("Tre")
        out = self.run_book(second)
        self.assertEqual((second.lines.call_count, second.read.call_count), (1, 1))
        self.assertEqual(out["txt"].read_text().split("\n\f\n"), ["Ett", "Två", "Tre\n"])
        self.assertEqual(out["txt"].name, "book.ocr-fenrir-1.txt")
        self.assertEqual(sum("already read" in m for m in self.log), 2)
        self.assertEqual(list((config.HOME / "pages").iterdir()), [])

    def test_a_page_that_stopped_the_reader_is_tried_again_in_a_rerun(self):
        first = self.engines()
        first.read.side_effect = self.stops_on_the_second_page(first)
        with self.assertRaises(VLMError):
            self.run_book(first)
        saved = Pages(self.book, "fenrir-1 test")
        self.assertEqual([saved.load(p) is not None for p in range(3)], [True, False, False])

    @staticmethod
    def stops_on_the_second_page(engines):
        def read(*_):
            n = engines.read.call_count
            engines.crashed = n == 2
            if n == 3:
                raise VLMError("stopped")
            return "Ett" if n == 1 else None
        return read

    def test_a_page_without_lines_is_blank(self):
        engines = self.engines("Ett", "Tre")
        engines.lines.side_effect = [[line()], [], [line()]]
        out = self.run_book(engines)
        self.assertEqual(engines.read.call_count, 2)
        self.assertEqual(out["txt"].read_text().split("\n\f\n"), ["Ett", "", "Tre\n"])

    def test_saved_pages_belong_to_their_page_number_file_and_engine(self):
        with self.assertRaises(VLMError):
            self.run_book(self.engines("Tvåan", VLMError("stopped")), pages=[1, 2])
        saved = Pages(self.book, "fenrir-1 test")
        self.assertIsNone(saved.load(0))
        lines, words = saved.load(1)
        self.assertEqual((lines, words), ([line()], "Tvåan"))
        self.assertIsNone(Pages(self.book, "other").load(1))
        self.book.write_bytes(self.book.read_bytes() + b"\n")
        self.assertIsNone(Pages(self.book, "fenrir-1 test").load(1))

    def test_damaged_page_is_read_again(self):
        saved = Pages(self.book, "x")
        saved.save(0, [line()], None)
        self.assertEqual(saved.load(0), ([line()], None))
        (saved.dir / "0.json").write_text('{"lines": [')
        self.assertIsNone(saved.load(0))


class FallbackTests(unittest.TestCase):
    def test_kraken_text_replaces_a_failed_page(self):
        e = pipeline.Engines.__new__(pipeline.Engines)
        e.make, e.reader = MagicMock(), MagicMock(note="")
        e.reader.transcribe.side_effect = [PageFailed("no end"), "Hej"]
        log = []
        self.assertIsNone(e.read(None, [line()], log.append))
        self.assertIn("Kraken", log[0])
        self.assertEqual(e.read(None, [line()], log.append), "Hej")

    def test_a_page_that_stops_the_reader_does_not_stop_the_book(self):
        e = pipeline.Engines.__new__(pipeline.Engines)
        readers, log = [], []
        stop = VLMError("stopped")
        # The first stop is an accident, the page after it stops the reader every time, and the next one works again.
        answers = iter([stop, "Ett", stop, stop, "Tre", stop, stop, stop, stop])

        def make():
            readers.append(MagicMock(note=""))
            readers[-1].transcribe.side_effect = lambda *_: self.answer(next(answers))
            return readers[-1]

        e.make, e.reader = make, None
        read = lambda: (e.read(None, [line()], log.append), e.crashed)
        self.assertEqual([read(), read(), read()], [("Ett", False), (None, True), ("Tre", False)])
        self.assertEqual(len(readers), 4)
        for r in readers[:3]:
            r.__exit__.assert_called_once()
        self.assertEqual(read(), (None, True))
        with self.assertRaises(VLMError):  # two pages in a row: something else is wrong
            read()
        self.assertEqual(sum("Kraken" in m for m in log), 2)

    @staticmethod
    def answer(a):
        if isinstance(a, Exception):
            raise a
        return a

    def test_kraken_and_the_reader_are_never_in_memory_together(self):
        running, order = [], []

        class Reader:
            def __enter__(self):
                running.append(self)

            def __exit__(self, *exc):
                running.remove(self)

            def transcribe(self, im, draft):
                assert draft == "Hej alla"
                order.append("read")
                return "Hej"

        def lines(im):
            self.assertEqual(running, [])
            order.append("lines")
            return [line()]

        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "HOME", Path(tmp) / "home"):
            book = Path(tmp) / "book.pdf"
            with pymupdf.open() as doc:
                for _ in range(3):
                    doc.new_page(width=300, height=400)
                doc.save(book)
            e = pipeline.Engines.__new__(pipeline.Engines)
            e.make, e.reader, e.version, e.kraken = Reader, None, "test", MagicMock()
            e.kraken.lines.side_effect = lines
            with e, patch.object(pipeline, "BATCH", 2):
                pipeline.process(book, pipeline.Options(engine="fenrir"), e, lambda _: None)
        self.assertEqual(running, [])
        self.assertEqual(order, ["lines", "lines", "read", "read", "lines", "read"])

    def test_cut_off_swe19_answer_is_a_failed_page(self):
        from lbocr import vlm

        server = vlm.Swe19(Path("s"), Path("m"), Path("p"))
        server.url = "http://127.0.0.1:1"
        for reason, content, fails in (("stop", "God dag", False), ("length", "." * 4086, True), ("stop", "a " * 40, True)):
            answer = MagicMock()
            answer.__enter__.return_value.read.return_value = json.dumps(
                {"choices": [{"finish_reason": reason, "message": {"content": content}}]}).encode()
            with patch.object(vlm.urllib.request, "urlopen", return_value=answer):
                if fails:
                    self.assertRaises(PageFailed, server.transcribe, Image.new("RGB", (10, 10)))
                else:
                    self.assertEqual(server.transcribe(Image.new("RGB", (10, 10))), content)

    def test_runaway(self):
        self.assertTrue(runaway("och " * 22))
        self.assertFalse(runaway("och det " * 40))


class ClientTests(Home):
    """The real client with a stand-in for the Python that would load the model."""

    def client(self, body):
        script = self.dir / "python"
        script.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(dict(ready=True)), flush=True)\n{body}\n")
        script.chmod(0o755)
        return Fenrir(script, Path("base"), Path("adapter"), fast=True)

    def test_answers_and_failed_pages(self):
        with self.client("""
for n, row in enumerate(sys.stdin):
    r = json.loads(row)
    assert r["fast"] and r["draft"] == ("" if n else "utkast") and open(r["image"], "rb").read(4) == b"\\x89PNG"
    print(json.dumps(dict(failed="no end") if n else dict(text="Å ſ", note="skipped")), flush=True)
""") as w:
            self.assertEqual(w.transcribe(Image.new("L", (9, 9)), "utkast"), "Å ſ")
            self.assertEqual(w.note, "skipped")
            self.assertRaises(PageFailed, w.transcribe, Image.new("L", (9, 9)))
        self.assertIsNotNone(w.proc.poll())

    def test_helper_sees_lbocr_but_not_the_packages_beside_it(self):
        with self.client("""
import os
folder, = os.environ["PYTHONPATH"].split(os.pathsep)
sys.stdin.readline()
print(json.dumps(dict(text=" ".join(os.listdir(folder)), note=os.path.realpath(folder + "/lbocr"))), flush=True)
""") as w:
            self.assertEqual(w.transcribe(Image.new("L", (9, 9))), "lbocr")
            self.assertEqual(Path(w.note), Path(pipeline.__file__).resolve().parent)

    def test_dead_reader_is_an_error_not_a_failed_page(self):
        with self.client("sys.exit(3)") as w:
            with self.assertRaisesRegex(VLMError, "code 3"):
                w.transcribe(Image.new("L", (9, 9)))


class SetupTests(Home):
    def test_only_the_tested_files_are_accepted(self):
        source, target = self.dir / "source", self.dir / "models" / "fenrir"
        (source / "base").mkdir(parents=True)
        (source / "adapter.safetensors").write_bytes(b"adapter")
        (source / "base/config.json").write_bytes(b"{}")
        with self.assertRaisesRegex(SystemExit, "does not hold the model files"):
            install._fenrir_model(source, target)
        files = {n: install._hash(source / n, "sha256") for n in ("adapter.safetensors", "base/config.json")}
        with patch.object(config, "FENRIR_FILES", files), patch.object(install, "_space"):
            install._fenrir_model(source, target)
            install._fenrir_model(None, target)
            self.assertEqual((target / "base/config.json").read_bytes(), b"{}")
            (target / "adapter.safetensors").write_bytes(b"damaged")
            with self.assertRaisesRegex(SystemExit, "Move it aside"):
                install._fenrir_model(source, target)

    def test_download_is_pinned_and_checked(self):
        target = self.dir / "models" / "fenrir"
        content = {"adapter.safetensors": b"good"}

        def download(repo, revision, local_dir, allow_patterns):
            self.assertEqual((repo, revision, allow_patterns), ("org/fenrir-ocr", "abc", ["adapter.safetensors"]))
            local_dir.mkdir()
            (local_dir / "adapter.safetensors").write_bytes(content["adapter.safetensors"])

        good = {"adapter.safetensors": "770e607624d689265ca6c44884d0807d9b054d23c473c106c72be9de08b7376c"}
        with (patch.object(config, "FENRIR_REPO", "org/fenrir-ocr"), patch.object(config, "FENRIR_REVISION", "abc"),
              patch.object(config, "FENRIR_FILES", good), patch.object(install, "_space"),
              patch("huggingface_hub.snapshot_download", download)):
            content["adapter.safetensors"] = b"bad"
            with self.assertRaisesRegex(SystemExit, "failed verification"):
                install._fenrir_model(None, target)
            self.assertFalse(target.exists())
            content["adapter.safetensors"] = b"good"
            install._fenrir_model(None, target)
        self.assertTrue(target.exists())

    def test_installed_engine_starts(self):
        files = {k: str(self.dir) for k in ("python", "base", "adapter")}
        config.save({"fenrir": {"revision": config.FENRIR_REVISION, **files}})
        with (patch.object(pipeline.config, "kraken_model", return_value=self.book),
              patch.object(pipeline, "Kraken"), patch("lbocr.fenrir.client.Fenrir") as reader):
            engines = pipeline.Engines(pipeline.Options(engine="fenrir", fast=True), log=lambda _: None)
            engines.read(None, [], lambda _: None)
        self.assertIn(config.FENRIR_FILES["adapter.safetensors"], engines.version)
        self.assertTrue(reader.called)

    def test_missing_installation_is_explained(self):
        with patch.object(pipeline.config, "kraken_model", return_value=self.book):
            with self.assertRaisesRegex(SystemExit, "--engines fenrir"):
                pipeline.Engines(pipeline.Options(engine="fenrir"), log=lambda _: None)


class DoctorTests(Home):
    def doctor(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = install.doctor()
        return code, out.getvalue()

    def test_optional_engines_are_no_failure_but_an_outdated_one_is(self):
        config.kraken_model().parent.mkdir(parents=True)
        config.kraken_model().touch()
        code, said = self.doctor()
        self.assertEqual(code, 0)
        self.assertIn("lbocr setup", said)
        config.save({"fenrir": {"revision": "older"}})
        code, said = self.doctor()
        self.assertEqual(code, 1)
        self.assertIn("newer version", said)
        files = {k: str(self.dir) for k in ("python", "base", "adapter")}
        config.save({"fenrir": {"revision": config.FENRIR_REVISION, **files}})
        self.assertEqual(self.doctor()[0], 0)


class DefaultTests(Home):
    def chosen(self, *args):
        from lbocr import cli

        with patch.object(pipeline, "Engines") as engines, patch.object(pipeline, "process", return_value={}):
            self.assertEqual(cli.main(["run", str(self.book), *args]), 0)
        return engines.call_args.args[0].engine

    def test_fenrir_is_the_default_only_where_this_version_is_installed(self):
        self.assertEqual(self.chosen(), "fraktur")
        self.assertEqual(self.chosen("--fast"), "fenrir")
        config.save({"fenrir": {"revision": "older"}})
        self.assertEqual(self.chosen(), "fraktur")
        config.save({"fenrir": {"revision": config.FENRIR_REVISION}})
        self.assertEqual(self.chosen(), "fenrir")
        self.assertEqual(self.chosen("--cpu"), "fraktur")
        self.assertEqual(self.chosen("-e", "swe19"), "swe19")


class TextTests(unittest.TestCase):
    def test_merge_changes_the_first_reading_only_where_the_others_agree(self):
        self.assertEqual(text.merge(["Thet är gåt", "Thet är godt", "Thet är godt"]), "Thet är godt")
        self.assertEqual(text.merge(["Thet är gåt", "Thet är gott", "Thet är gåt"]), "Thet är gåt")

    def test_join_on_shared_lines(self):
        a, b = "ett två tre\nfyra fem sex\nsju åtta nio", "sju åtta nio\ntio elva tolv"
        self.assertEqual(text.join(a, b), "ett två tre\nfyra fem sex\nsju åtta nio\ntio elva tolv")
        self.assertIsNone(text.join("helt annan text här", "0123456789 987654321"))

    def test_heading_in_capitals(self):
        page = "Förſta Boken.\nEn rad"
        self.assertEqual(text.heading("Andra Boken.\nEn rad", "ANDRA BOKEN."), "ANDRA BOKEN.\nEn rad")
        self.assertEqual(text.heading(page, "NÅGOT ANNAT"), page)



class ProbeTests(unittest.TestCase):
    def test_hopeless_words_are_not_compared_twice(self):
        from lbocr.fenrir import language

        seen = []

        def losses(strings):
            seen.append(strings)
            return [20 if "fom" in s else 13 if "han" in s else 12 if "mån" in s else 10 for s in strings]

        rows = language.probe("som män", ["som män", "som mån"], losses)
        self.assertEqual([r["votes"] for r in rows], [{"fom": 0}, {"mån": 1}])
        self.assertEqual([len(s) for s in seen], [4, 2])
        self.assertEqual([r["margins"] for r in rows], [[{"fom": -10}, {"fom": -10}], [{"mån": -2}, {"mån": -2}]])


if __name__ == "__main__":
    unittest.main()
