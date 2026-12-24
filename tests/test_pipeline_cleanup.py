import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from lbocr import pipeline


class PipelineCleanupTests(unittest.TestCase):
    def test_interruption_after_staging_directory_is_removed(self):
        temporary_directory = tempfile.TemporaryDirectory

        class InterruptedCleanup(temporary_directory):
            def __exit__(self, *args):
                super().__exit__(*args)
                raise KeyboardInterrupt()

        with temporary_directory() as tmp:
            source = Path(tmp) / "book.pdf"
            source.write_bytes(b"original")
            doc = MagicMock(page_count=0)
            doc.save.side_effect = lambda path, **kwargs: path.write_bytes(b"result")
            with patch.object(pipeline.pymupdf, "open", return_value=doc), patch.object(pipeline.tempfile, "TemporaryDirectory", InterruptedCleanup):
                with self.assertRaises(KeyboardInterrupt):
                    pipeline.process(source, pipeline.Options(), MagicMock(), log=lambda _: None)
            self.assertFalse((Path(tmp) / "book.ocr-fraktur.pdf").exists())
            self.assertEqual(source.read_bytes(), b"original")

    def test_interruption_after_link_removes_only_new_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "book.pdf"
            source.write_bytes(b"original")
            doc = MagicMock(page_count=0)
            doc.save.side_effect = lambda path, **kwargs: path.write_bytes(b"result")
            real_link = pipeline.os.link

            def interrupted_link(src, dst):
                real_link(src, dst)
                raise KeyboardInterrupt()

            with patch.object(pipeline.pymupdf, "open", return_value=doc), patch.object(pipeline.os, "link", side_effect=interrupted_link):
                with self.assertRaises(KeyboardInterrupt):
                    pipeline.process(source, pipeline.Options(), MagicMock(), log=lambda _: None)
            self.assertEqual(source.read_bytes(), b"original")
            self.assertFalse((Path(tmp) / "book.ocr-fraktur.pdf").exists())

    def test_reader_is_stopped_when_the_job_fails(self):
        server = MagicMock()
        server.transcribe.side_effect = RuntimeError("failure")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.touch()
            cfg = {"swe19": {"8b": "q"}, "llama_server": str(path)}
            with patch.object(pipeline.config, "load", return_value=cfg), patch.object(pipeline.config, "kraken_model", return_value=path), patch.object(pipeline.config, "swe19_files", return_value=(path, path)), patch("lbocr.vlm.Swe19", return_value=server), patch.object(pipeline, "Kraken"):
                with self.assertRaises(RuntimeError):
                    with pipeline.Engines(pipeline.Options(engine="swe19"), log=lambda _: None) as engines:
                        engines.read(None, [], lambda _: None)
            server.__exit__.assert_called_once()
