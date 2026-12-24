"""Swe19centOCR through a private llama-server process (llama.cpp, Metal on Apple Silicon)."""

from __future__ import annotations

import base64
import io
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from itertools import groupby
from pathlib import Path

from . import config


class VLMError(RuntimeError):
    pass


class PageFailed(Exception):
    """The model ran, but did not produce a usable transcription of this page."""


def runaway(text: str, limit: int = 22) -> bool:
    """One word repeated over and over."""
    return any(sum(1 for _ in g) >= limit for _, g in groupby(text.split()))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Swe19:
    """Starts llama-server once and keeps the model loaded for all pages."""

    def __init__(self, server_bin: Path, model: Path, mmproj: Path, gpu: bool = True,
                 ctx: int = 8192, max_side: int = 1400, timeout: int = 900):
        self.cmd_base = [str(server_bin), "-m", str(model), "--mmproj", str(mmproj),
                         # The model's own context is 262k tokens; llama.cpp would size the
                         # KV cache for all of it and run out of memory. A page needs < 4k.
                         "-c", str(ctx), "-np", "1", "--no-webui", "--host", "127.0.0.1",
                         "-ngl", "99" if gpu else "0"]
        if not gpu:
            self.cmd_base.append("--no-mmproj-offload")
        self.max_side = max_side
        self.timeout = timeout
        self.proc = None
        self.log_path = config.HOME / "llama-server.log"

    def __enter__(self) -> "Swe19":
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd_base + ["--port", str(self.port)],
                                     stdout=log, stderr=subprocess.STDOUT)
        deadline = time.time() + 600
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise VLMError(f"llama-server exited (code {self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)
        self.__exit__()
        raise VLMError(f"llama-server did not start within 10 minutes; see {self.log_path}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def transcribe(self, im, draft: str = "") -> str:  # makes no use of a draft
        im = im.convert("RGB")
        scale = self.max_side / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": config.SWE19_PROMPT},
            ]}],
            "temperature": 0,
            "max_tokens": 4096,
        }
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.load(r)
        except urllib.error.HTTPError as e:
            raise VLMError(f"llama-server: {e.code} {e.read()[:500]!r}") from e
        except OSError as e:
            raise VLMError(f"llama-server did not answer ({e}); see {self.log_path}") from e
        choice = out["choices"][0]
        text = choice["message"]["content"] or ""
        if choice.get("finish_reason") == "length" or runaway(text):
            raise PageFailed("the transcription did not end normally")
        return text
