import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lbocr.alfred import build


class AlfredPackageTests(unittest.TestCase):
    def test_packages_workflow_without_personal_or_cache_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alfred"
            source.mkdir()
            (source / "info.plist").write_bytes(b"workflow metadata")
            (source / "prefs.plist").write_text("personal")
            (source / ".DS_Store").write_text("finder")
            (source / "receive").write_text("#!/bin/sh\n")
            (source / "receive").chmod(0o755)
            nested = source / "ui"
            nested.mkdir()
            (nested / "prefs.plist").write_text("personal")
            (nested / "view.py").write_text("pass\n")
            target = root / "workflow.alfredworkflow"
            build(target, source)
            with zipfile.ZipFile(target) as archive:
                self.assertEqual(set(archive.namelist()), {"info.plist", "receive", "ui/view.py"})
                self.assertEqual(archive.read("info.plist"), b"workflow metadata")
                self.assertTrue((archive.getinfo("receive").external_attr >> 16) & 0o111)

    def test_failed_build_preserves_existing_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alfred"
            source.mkdir()
            (source / "info.plist").write_text("metadata")
            os.symlink(root, source / "linked-directory")
            target = root / "workflow.alfredworkflow"
            target.write_bytes(b"previous archive")
            with self.assertRaises(ValueError):
                build(target, source)
            self.assertEqual(target.read_bytes(), b"previous archive")
            self.assertFalse(list(root.glob("*.tmp")))
