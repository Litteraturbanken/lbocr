"""Finished pages of an unfinished job, so that a rerun continues where the last one stopped."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from . import config
from .layout import Line

KEEP_DAYS = 30


class Pages:
    """One folder per input file and engine. The name depends on the contents of both."""

    def __init__(self, src: Path, engine: str):
        with src.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256")
        digest.update(engine.encode())
        self.root = config.HOME / "pages"
        self.dir = self.root / digest.hexdigest()[:32]

    def load(self, page: int) -> tuple[list[Line], str | None] | None:
        try:
            data = json.loads((self.dir / f"{page}.json").read_text(encoding="utf-8"))
            lines = [Line(**{**d, "baseline_pts": [tuple(p) for p in d["baseline_pts"]]}) for d in data["lines"]]
            return lines, data["text"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def save(self, page: int, lines: list[Line], text: str | None) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{page}.tmp"
        tmp.write_text(json.dumps({"lines": [asdict(line) for line in lines], "text": text}, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, self.dir / f"{page}.json")

    def discard(self) -> None:
        """The job is done: forget its pages, and those of jobs abandoned long ago."""
        shutil.rmtree(self.dir, ignore_errors=True)
        if self.root.is_dir():
            for old in self.root.iterdir():
                if old.is_dir() and old.stat().st_mtime < time.time() - KEEP_DAYS * 86400:
                    shutil.rmtree(old, ignore_errors=True)
