import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "install.sh"


class InstallerScriptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.target = self.root / "tools-bin"
        self.tool_dir = self.root / "tools"
        self.log = self.root / "commands.log"
        self.env = {"HOME": str(self.root), "PATH": f"{self.bin}:/usr/bin:/bin", "TEST_ROOT": str(self.root), "SHELL": "/bin/zsh"}
        self.uv_script = '''#!/bin/sh
printf '%s\\n' "uv $*" >> "$TEST_ROOT/commands.log"
if [ "$1 $2 $3" = 'tool dir --bin' ]; then echo "$TEST_ROOT/tools-bin"; exit; fi
if [ "$1 $2" = 'tool dir' ]; then echo "$TEST_ROOT/tools"; exit; fi
if [ "$1 $2" = 'tool install' ]; then
  mkdir -p "$TEST_ROOT/tools-bin"
  cp "$TEST_ROOT/lbocr-stub" "$TEST_ROOT/tools-bin/lbocr"
fi
'''
        self.write(self.root / "uv-stub", self.uv_script)
        self.write(self.root / "lbocr-stub", '''#!/bin/sh
printf '%s\\n' "lbocr $*" >> "$TEST_ROOT/commands.log"
''')

    def write(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def brew(self):
        self.write(self.bin / "brew", '''#!/bin/sh
printf '%s\\n' "brew $*" >> "$TEST_ROOT/commands.log"
cp "$TEST_ROOT/uv-stub" "$TEST_ROOT/bin/uv"
''')

    def run_installer(self, *args):
        return subprocess.run(["/bin/sh", str(SCRIPT), *args], env=self.env, text=True, capture_output=True)

    def test_missing_brew_stops_before_installation(self):
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Homebrew is required", result.stderr)
        self.assertFalse(self.log.exists())

    def test_installs_uv_then_tool_and_forwards_setup_options(self):
        self.brew()
        result = self.run_installer("--engines", "fraktur")
        self.assertEqual(result.returncode, 0, result.stderr)
        log = self.log.read_text()
        self.assertIn("brew install uv", log)
        self.assertIn("uv tool install --python 3.12", log)
        self.assertIn("uv tool update-shell", log)
        self.assertIn("lbocr setup --engines fraktur", log)
        marker = self.root / "Library/Application Support/lbocr/workflow-python-path"
        self.assertEqual(marker.read_text().strip(), str(self.tool_dir / "lbocr/bin/python"))

    def test_existing_uv_is_reused_and_existing_command_is_not_overwritten(self):
        self.brew()
        self.write(self.bin / "uv", self.uv_script)
        self.target.mkdir()
        existing = self.target / "lbocr"
        existing.write_text("existing")
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(existing.read_text(), "existing")
        self.assertNotIn("install", self.log.read_text())

    def test_existing_environment_is_not_replaced(self):
        self.brew()
        self.write(self.bin / "uv", self.uv_script)
        (self.tool_dir / "lbocr").mkdir(parents=True)
        result = self.run_installer()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("install", self.log.read_text())


if __name__ == "__main__":
    unittest.main()
