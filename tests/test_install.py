import hashlib
import io
import shutil
import tarfile
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lbocr import install


class ModelDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name)
        self.data = b"model contents"
        checksum = hashlib.sha256(self.data).hexdigest()
        item = types.SimpleNamespace(rfilename="model", size=len(self.data), lfs={"sha256": checksum}, blob_id=None)
        info = types.SimpleNamespace(siblings=[item], sha="revision")
        self.api = types.SimpleNamespace(model_info=lambda *args, **kwargs: info)
        self.hub = types.ModuleType("huggingface_hub")
        self.hub.HfApi = lambda: self.api
        self.hub.hf_hub_download = self.download
        self.patcher = mock.patch.dict(sys.modules, {"huggingface_hub": self.hub})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def download(self, repo, filename, revision, local_dir):
        path = Path(local_dir) / filename
        path.write_bytes(self.data)
        return str(path)

    def test_verified_download_and_existing_file(self):
        target = install._hf("org/model", "model", self.dest, "revision")
        self.assertEqual(target.read_bytes(), self.data)
        self.hub.hf_hub_download = mock.Mock(side_effect=AssertionError("unexpected download"))
        self.assertEqual(install._hf("org/model", "model", self.dest, "revision"), target)

    def test_invalid_download_leaves_no_final_file(self):
        self.hub.hf_hub_download = lambda repo, filename, revision, local_dir: self.bad_file(local_dir)
        with self.assertRaises(SystemExit):
            install._hf("org/model", "model", self.dest, "revision")
        self.assertFalse((self.dest / "model").exists())

    def bad_file(self, local_dir):
        path = Path(local_dir) / "model"
        path.write_bytes(b"corrupt")
        return str(path)

    def test_existing_corrupt_file_is_not_overwritten(self):
        path = self.dest / "model"
        path.write_bytes(b"corrupt")
        with self.assertRaises(SystemExit):
            install._hf("org/model", "model", self.dest, "revision")
        self.assertEqual(path.read_bytes(), b"corrupt")

    def test_insufficient_space_stops_before_download(self):
        usage = types.SimpleNamespace(free=0)
        with mock.patch.object(install.shutil, "disk_usage", return_value=usage):
            with self.assertRaises(SystemExit):
                install._hf("org/model", "model", self.dest, "revision")
        self.assertFalse((self.dest / "model").exists())

    def test_mismatched_revision_is_rejected(self):
        self.api.model_info("x").sha = "different-revision"
        with self.assertRaises(SystemExit):
            install._hf("org/model", "model", self.dest, "revision")
        self.assertFalse((self.dest / "model").exists())

    def test_unknown_size_is_rejected(self):
        self.api.model_info("x").siblings[0].size = None
        with self.assertRaises(SystemExit):
            install._hf("org/model", "model", self.dest, "revision")
        self.assertFalse((self.dest / "model").exists())


class LlamaDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "archive.tar.gz"
        with tarfile.open(self.archive, "w:gz") as tar:
            data = b"#!/bin/sh\nexit 0\n"
            entry = tarfile.TarInfo("bin/llama-server")
            entry.mode = 0o755
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
        self.asset = {
            "name": "llama-bin-macos-arm64.tar.gz",
            "browser_download_url": "https://example.invalid/archive",
            "size": self.archive.stat().st_size,
            "digest": "sha256:" + hashlib.sha256(self.archive.read_bytes()).hexdigest(),
        }
        self.home = mock.patch.object(install.config, "HOME", self.root / "home")
        self.release = mock.patch.object(install, "_llama_asset", return_value=("test", self.asset))
        self.download = mock.patch.object(install.urllib.request, "urlretrieve", side_effect=self.copy_archive)
        for patcher in (self.home, self.release, self.download):
            patcher.start()
            self.addCleanup(patcher.stop)

    def copy_archive(self, url, target):
        shutil.copyfile(self.archive, target)

    def test_verified_archive_can_be_reused(self):
        server = install.install_llama("test")
        self.assertTrue(server.is_file())
        self.download.stop()
        with mock.patch.object(install.urllib.request, "urlretrieve", side_effect=AssertionError("unexpected download")):
            self.assertEqual(install.install_llama("test"), server)

    def test_invalid_archive_leaves_no_final_installation(self):
        self.asset["digest"] = "sha256:" + "0" * 64
        with self.assertRaises(SystemExit):
            install.install_llama("test")
        self.assertFalse((install.config.HOME / "llama.cpp" / "test").exists())

    def test_incomplete_existing_installation_is_not_overwritten(self):
        dest = install.config.HOME / "llama.cpp" / "test"
        dest.mkdir(parents=True)
        with self.assertRaises(SystemExit):
            install.install_llama("test")
        self.assertTrue(dest.is_dir())

    def test_missing_digest_stops_before_download(self):
        self.asset["digest"] = None
        with self.assertRaises(SystemExit):
            install.install_llama("test")
        self.assertFalse((install.config.HOME / "llama.cpp" / "test").exists())


if __name__ == "__main__":
    unittest.main()
