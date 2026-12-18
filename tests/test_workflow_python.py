import os
import subprocess
import tempfile
import unittest
from pathlib import Path


FINDER = Path(__file__).resolve().parents[1] / "alfred" / "python-path"


class WorkflowPythonTests(unittest.TestCase):
    def test_discovers_custom_tools_using_uv(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            tools = home / "custom tools"
            python = tools / "lbocr/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text("#!/bin/sh\n")
            python.chmod(0o755)
            bin_dir = home / "bin"
            bin_dir.mkdir()
            uv = bin_dir / "uv"
            uv.write_text('#!/bin/sh\nprintf "%s\\n" "$TEST_TOOL_DIR"\n')
            uv.chmod(0o755)
            env = {"HOME": str(home), "PATH": f"{bin_dir}:/usr/bin:/bin", "TEST_TOOL_DIR": str(tools)}
            result = subprocess.run([str(FINDER)], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), str(python))

    def test_recorded_custom_install_works_without_shell_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            python = home / "custom tools" / "lbocr/bin/python"
            python.parent.mkdir(parents=True)
            python.write_text("#!/bin/sh\n")
            python.chmod(0o755)
            marker = home / "Library/Application Support/lbocr/workflow-python-path"
            marker.parent.mkdir(parents=True)
            marker.write_text(str(python) + "\n")
            result = subprocess.run([str(FINDER)], env={"HOME": str(home), "PATH": "/usr/bin:/bin"}, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), str(python))

    def test_custom_uv_tool_dir_and_default_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            tools = home / "tools"
            custom = tools / "lbocr/bin/python"
            custom.parent.mkdir(parents=True)
            custom.write_text("#!/bin/sh\n")
            custom.chmod(0o755)
            env = {"HOME": str(home), "PATH": "/usr/bin:/bin", "UV_TOOL_DIR": str(tools)}
            result = subprocess.run([str(FINDER)], env=env, text=True, capture_output=True)
            self.assertEqual(result.stdout.strip(), str(custom))
            default = home / ".local/share/uv/tools/lbocr/bin/python"
            default.parent.mkdir(parents=True)
            default.write_text("#!/bin/sh\n")
            default.chmod(0o755)
            env.pop("UV_TOOL_DIR")
            result = subprocess.run([str(FINDER)], env=env, text=True, capture_output=True)
            self.assertEqual(result.stdout.strip(), str(default))
