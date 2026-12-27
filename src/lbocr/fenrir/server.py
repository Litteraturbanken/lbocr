"""Read many pages at once with Fenrir on a GPU server that runs vLLM. See server/README.md.

    python -m lbocr.fenrir.server http://localhost:8000 SCANS TEXTS [--lines LINES] [--fast] [--workers 64]

Writes one text file per scan. Pages that already have one are skipped, so the command can be repeated.
LINES are Kraken's, from lbocr.scans: scans without any are blank and not read.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image

from ..align import clean_vlm_text
from ..config import SWE19_PROMPT
from ..layout import load_lines
from .ask import RULE, TITLE, jpeg
from .reader import PageFailed, read_page
from .text import runaway

NAME = "fenrir"
SCANS = {".jpeg", ".jpg", ".png", ".tif", ".tiff"}


class Server:
    """Answers as model.Model does, but the work is done elsewhere."""

    def __init__(self, url: str, timeout: int = 900):
        self.url, self.timeout = url.rstrip("/"), timeout

    def _ask(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(f"{self.url}/v1/{path}", json.dumps({"model": NAME, **body}).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"the server answered {e.code}: {e.read()[:500]!r}") from e

    def read(self, im, size: int, limit: int = 1536, rule: str = "", draft: str = "") -> tuple[str, bool]:
        """Transcribe one image. The flag tells whether the reading ended normally. Makes no use of a draft."""
        picture = "data:image/jpeg;base64," + base64.b64encode(jpeg(im, size)).decode()
        choice = self._ask("chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": picture}},
                {"type": "text", "text": SWE19_PROMPT + rule},
            ]}],
            "temperature": 0,
            "max_tokens": limit,
        })["choices"][0]
        text = clean_vlm_text(choice["message"]["content"] or "")
        return text, choice["finish_reason"] == "stop" and not runaway(text)

    def losses(self, strings: list[str]) -> list[float]:
        """How unlikely the language layers find each string."""
        if any("<|" in s for s in strings):
            raise ValueError("unreliable tokenization")
        result = []
        for k in range(0, len(strings), 32):
            part = strings[k : k + 32]
            answer = self._ask("completions", {"prompt": part, "max_tokens": 1, "temperature": 0,
                                               "prompt_logprobs": 0, "add_special_tokens": False})
            for choice in sorted(answer["choices"], key=lambda c: c["index"]):
                tokens = choice["prompt_logprobs"][1:]  # nothing comes before the first token
                if not 1 <= len(tokens) <= 255:
                    raise ValueError("unreliable tokenization")
                result.append(-sum(next(iter(t.values()))["logprob"] for t in tokens))
        return result


INSTRUCTIONS = SWE19_PROMPT + RULE + TITLE
SHARED = 25  # characters in a row that no real page has in common with the instructions
STRAY = 20  # letters and digits


def without_echo(text: str) -> str:
    """On covers and blank pages the model may repeat its instructions, or write a lone full stop.

    The instructions are taken out, whole or cut short. The few words that may stand around them are no more to be
    trusted, and go too. Longer text stays.
    """
    flat = re.sub(r"\s", " ", text).replace("ſ", "s")  # as long as the text itself
    kept, echoed = text, False
    while True:
        m = SequenceMatcher(None, flat, INSTRUCTIONS, autojunk=False).find_longest_match()
        if m.size < SHARED:
            break
        echoed = True
        flat, kept = (s[: m.a] + "\n" + s[m.a + m.size :] for s in (flat, kept))
    if sum(c.isalnum() for c in kept) <= (STRAY if echoed else 0):
        return ""
    return re.sub(r"\s*\n\s*", "\n", kept).strip() if echoed else text


def _page(url: str, scan: Path, target: Path, fast: bool, lines: Path | None) -> tuple[str, float, float]:
    start, busy = time.monotonic(), time.process_time()
    text, note = "", ""
    if lines is None or load_lines(lines / f"{scan.stem}.json"):
        with Image.open(scan) as raw:
            im = raw.convert("RGB")
        text, note = read_page(Server(url), im, fast)
    found, text = text, without_echo(text)
    if not text:
        note = "no text"
    elif text != found:
        note = "; ".join(filter(None, (note, "repeated instructions removed")))
    part = target.with_name(f".{target.name}.{os.getpid()}")
    part.write_text(text, encoding="utf-8")
    part.replace(target)
    return note, time.monotonic() - start, time.process_time() - busy


def read(url: str, scans: list[Path], out: Path, fast: bool = False, workers: int = 64,
         lines: Path | None = None) -> list[str]:
    """Read the scans that have no text yet. Returns the names of those that failed."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [(s, out / f"{s.stem}.txt") for s in scans]
    if len({t for _, t in todo}) < len(todo):
        raise ValueError("two scans have the same name")
    todo = [(s, t) for s, t in todo if not t.exists()]
    if lines and (missing := [s.name for s, _ in todo if not (lines / f"{s.stem}.json").exists()]):
        raise SystemExit(f"{len(missing)} scans have no lines yet: {', '.join(missing[:10])}")
    start, busy, failed = time.monotonic(), 0.0, []
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(_page, url, s, t, fast, lines): s.name for s, t in todo}
        for job in as_completed(jobs):
            try:
                note, seconds, cpu = job.result()
                busy += cpu
                print(jobs[job], f"{seconds:.1f} s", note, flush=True)
            except PageFailed as e:
                failed.append(jobs[job])
                print(jobs[job], f"failed: {e}", flush=True)
    seconds, n = time.monotonic() - start, max(1, len(todo))
    print(f"{len(todo)} pages in {seconds:.0f} s, {seconds / n:.2f} s per page; {busy / n:.2f} s of processor time "
          f"per page; {len(failed)} failed", flush=True)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("scans", type=Path)
    parser.add_argument("texts", type=Path)
    parser.add_argument("--lines", type=Path, help="the folder with Kraken's lines")
    parser.add_argument("--fast", action="store_true", help="one reading per page")
    parser.add_argument("--workers", type=int, default=64, help="pages at a time")
    a = parser.parse_args()
    scans = sorted(p for p in a.scans.iterdir() if p.suffix.lower() in SCANS and not p.name.startswith("."))
    if read(a.url, scans, a.texts, a.fast, a.workers, a.lines):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
