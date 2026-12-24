"""Starts the Fenrir helper process and sends it pages."""

from __future__ import annotations

import json
import os
import select
import subprocess
import tempfile
from pathlib import Path

from .. import config
from ..vlm import PageFailed, VLMError


class Fenrir:
    def __init__(self, python: Path, base: Path, adapter: Path, fast: bool = False, timeout: int = 3600):
        self.cmd = [str(python), "-m", "lbocr.fenrir.worker", str(base), str(adapter)]
        self.fast = fast
        self.timeout = timeout
        self.proc = None
        self.note = ""
        self.log_path = config.HOME / "fenrir.log"

    def __enter__(self) -> "Fenrir":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # The helper has its own packages. It must see lbocr itself, but not what is installed next to it.
        self.path = tempfile.TemporaryDirectory(prefix="lbocr-fenrir-")
        (Path(self.path.name) / "lbocr").symlink_to(Path(__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": self.path.name, "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=log, env=env, text=True, encoding="utf-8")
        try:
            self._answer(600)
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.proc:
            self.proc.stdout.close()
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        self.path.cleanup()

    def _answer(self, timeout: int) -> dict:
        if not select.select([self.proc.stdout], [], [], timeout)[0]:
            raise VLMError(f"The Fenrir reader did not answer within {timeout} s; see {self.log_path}")
        line = self.proc.stdout.readline()
        if not line:
            raise VLMError(f"The Fenrir reader stopped (code {self.proc.wait()}); see {self.log_path}")
        return json.loads(line)

    def transcribe(self, im, draft: str = "") -> str:
        """The text of the page. A rough draft of it, such as Kraken's, saves time."""
        with tempfile.NamedTemporaryFile(prefix="lbocr-page-", suffix=".png") as f:
            im.convert("RGB").save(f, "PNG", compress_level=1)
            f.flush()
            try:
                self.proc.stdin.write(json.dumps({"image": f.name, "fast": self.fast, "draft": draft}) + "\n")
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass  # _answer reports why the process stopped
            answer = self._answer(self.timeout)
        if "failed" in answer:
            raise PageFailed(answer["failed"])
        self.note = answer["note"]
        return answer["text"]
