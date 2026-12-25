"""Run one PDF through layout + OCR and write the new PDF(s)."""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Callable

import pymupdf

from . import align, config, pdfio
from .layout import Kraken, Line
from .pages import Pages
from .vlm import PageFailed, VLMError

BATCH = 20  # pages that Kraken prepares before the reader starts


@dataclass
class Options:
    engine: str = "fraktur"          # "fraktur" (Kraken), "swe19" (Swe19centOCR) or "fenrir" (our adapter)
    fast: bool = False               # fenrir: one reading per page
    proof: bool = False
    txt: bool = False
    long_s: str = "keep"             # keep (as printed) | normalize (ſ→s)
    pages: list[int] | None = None   # 0-based
    out_dir: Path | None = None
    gpu: bool = True


def parse_pages(spec: str | None, n: int) -> list[int] | None:
    if not spec:
        return None
    pages = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo = int(a) if a else 1
        hi = int(b) if b else (n if _ else lo)
        pages.extend(range(lo - 1, min(hi, n)))
    return sorted(set(p for p in pages if 0 <= p < n))


def tag(opts: Options) -> str:
    if opts.engine == "fenrir":
        return f"fenrir-{config.FENRIR_VERSION}" + ("-fast" if opts.fast else "")
    return "fraktur" if opts.engine == "fraktur" else "swe19-8b"


def output_paths(src: Path, opts: Options, suffix: str = "") -> dict[str, Path]:
    d = opts.out_dir or src.parent
    t = tag(opts)
    paths = {"pdf": d / f"{src.stem}.ocr-{t}{suffix}.pdf"}
    if opts.proof:
        paths["proof"] = d / f"{src.stem}.proof-{t}{suffix}.pdf"
    if opts.txt:
        paths["txt"] = d / f"{src.stem}.ocr-{t}{suffix}.txt"
    return paths


class Engines(contextlib.AbstractContextManager):
    """Kraken (always: it also provides the line positions) and the process that reads for swe19 or fenrir.

    Kraken needs about 4 GB while it works and the reader 7 GB or more even when idle, so they take turns:
    `lines` stops the reader, `read` starts it again.
    """

    crashed = False  # the last page stopped the reader, twice

    def __init__(self, opts: Options, log: Callable[[str], None] = print):
        cfg = config.load()
        km = config.kraken_model()
        if not km.exists():
            raise SystemExit("The Kraken model is not installed. Run: lbocr setup")
        self.reader = self.make = None
        # What the saved pages of an unfinished job depend on.
        self.version = f"{tag(opts)} {config.KRAKEN_REVISION}"
        if opts.engine == "swe19":
            quant = cfg.get("swe19", {}).get("8b")
            server = cfg.get("llama_server")
            if not quant or not server or not Path(server).exists():
                raise SystemExit("Swe19centOCR-8B is not installed. Run: lbocr setup --engines swe19")
            model, mmproj = config.swe19_files("8b", quant)
            from .vlm import Swe19
            self.version += f" {config.SWE19['8b']['revision']} {quant}"
            self.make = lambda: Swe19(Path(server), model, mmproj, gpu=opts.gpu)
        elif opts.engine == "fenrir":
            fenrir = cfg.get("fenrir", {})
            files = [Path(fenrir.get(k, "")) for k in ("python", "base", "adapter")]
            if fenrir.get("revision") != config.FENRIR_REVISION or not all(p.exists() for p in files):
                raise SystemExit("Fenrir is not installed. Run: lbocr setup --engines fenrir")
            from .fenrir.client import Fenrir
            self.version += f" {config.FENRIR_FILES['adapter.safetensors']}"
            self.make = lambda: Fenrir(*files, fast=opts.fast)
        log("Loading Kraken …")
        self.kraken = Kraken(km)

    def __exit__(self, *exc):
        reader, self.reader = self.reader, None
        if reader:
            reader.__exit__(*exc)

    def lines(self, im) -> list[Line]:
        self.__exit__(None, None, None)
        return self.kraken.lines(im)

    def read(self, im, lines: list[Line], log: Callable[[str], None]) -> str | None:
        """The reader's text, or None if Kraken's own, that of `lines`, is to be used."""
        if not self.make:
            return None
        for again in (False, True):
            if not self.reader:
                self.reader = self.make()
                self.reader.__enter__()
            try:
                text = self.reader.transcribe(im, "\n".join(line.text for line in lines))
                break
            except PageFailed as e:
                self.crashed = False
                log(f"  ! {e}; using Kraken's text for this page")
                return None
            except VLMError as e:
                self.__exit__(None, None, None)
                if again and self.crashed:  # the page before this one too, so the pages are not to blame
                    raise
                log(f"  ! {e}; " + ("using Kraken's text for this page" if again else "starting it again"))
        else:
            self.crashed = True
            return None
        self.crashed = False
        if note := getattr(self.reader, "note", ""):
            log(f"  ! {note}")
        return text


def process(src: Path, opts: Options, engines: Engines, log: Callable[[str], None] = print,
            progress: Callable[[int, int], None] | None = None,
            before_publish: Callable[[], None] | None = None) -> dict[str, Path]:
    paths = output_paths(src, opts)
    doc = pymupdf.open(src)
    pages = opts.pages if opts.pages is not None else list(range(doc.page_count))
    numbers = pages  # as in the input
    if opts.pages is not None:
        doc.select(pages)
        pages = list(range(doc.page_count))
    proof = pymupdf.open() if opts.proof else None
    texts = []
    saved = Pages(src, str(engines.version))
    found: dict[int, list[Line]] = {}  # Kraken's lines of the pages to be read next

    def image(pno: int):
        pdfio.prepare(doc[pno])
        return pdfio.render(doc[pno], pdfio.page_dpi(doc[pno]))

    def find_lines(first: int) -> None:
        unread = (p for p in pages[first:] if saved.load(numbers[p]) is None)
        todo = list(islice(unread, BATCH if engines.make else 1))
        if len(todo) > 1:
            log(f"  finding the lines of {len(todo)} pages …")
        for p in todo:
            found[p] = engines.lines(image(p))
            if progress:
                progress(first, len(pages))  # also lets a paused job wait here

    t_start = time.time()
    for n, pno in enumerate(pages, 1):
        page_result = saved.load(numbers[pno])
        reused = page_result is not None
        if not reused and pno not in found:
            find_lines(n - 1)
        t0 = time.time()
        page, im = doc[pno], image(pno)
        if not reused:
            lines = found.pop(pno)
            # A page where Kraken finds no lines is blank or a cover. Models tend to make up text for those.
            page_result = lines, engines.read(im, lines, log) if lines else None
            if not engines.crashed:  # otherwise a rerun tries this page once more
                saved.save(numbers[pno], *page_result)
        lines, text = page_result
        if text is not None:
            if opts.long_s == "keep":
                text = align.long_s(text, lines)
            words = align.align(text, lines) or align.fallback_lines(text, *im.size)
        else:
            words = [w for line in lines for w in line.words()]
            text = "\n".join(line.text for line in lines)
        if opts.long_s == "normalize":
            text = text.replace("ſ", "s")
            for w in words:
                w.text = w.text.replace("ſ", "s")
        pdfio.put_words(page, words, im.size, visible=False)
        if proof is not None:
            pp = proof.new_page(width=page.rect.width, height=page.rect.height)
            pdfio.put_words(pp, words, im.size, visible=True)
        texts.append(align.clean_vlm_text(text))
        log(f"  page {n}/{len(pages)}: {len(words)} words, "
            + ("already read" if reused else f"{time.time() - t0:.0f} s"))
        if progress:
            progress(n, len(pages))

    paths["pdf"].parent.mkdir(parents=True, exist_ok=True)
    linked = []
    try:
        with tempfile.TemporaryDirectory(prefix=".lbocr-output-", dir=paths["pdf"].parent) as tmp:
            staging = Path(tmp)
            staged = {key: staging / path.name for key, path in paths.items()}
            doc.subset_fonts()
            # garbage=3 would also look for duplicates, which takes many minutes for a thousand pages.
            doc.save(staged["pdf"], garbage=2, deflate=True)
            if proof is not None:
                proof.subset_fonts()
                proof.save(staged["proof"], garbage=2, deflate=True)
            if opts.txt:
                staged["txt"].write_text("\n\f\n".join(texts) + "\n", encoding="utf-8")
            if before_publish:
                before_publish()
            identities = {key: (path.stat().st_dev, path.stat().st_ino) for key, path in staged.items()}
            number = 1
            while True:
                suffix = "" if number == 1 else f"-{number}"
                paths = output_paths(src, opts, suffix)
                linked = []
                try:
                    for key, target in paths.items():
                        linked.append((target, identities[key]))
                        os.link(staged[key], target)
                    break
                except FileExistsError:
                    _remove_published(linked)
                    linked = []
                    number += 1
            log(f"Done in {time.time() - t_start:.0f} s: " + ", ".join(p.name for p in paths.values()))
    except BaseException:
        _remove_published(linked)
        raise
    saved.discard()
    return paths


def _remove_published(linked: list[tuple[Path, tuple[int, int]]]) -> None:
    """Remove only files that still refer to our staged inodes."""
    for target, identity in linked:
        try:
            stat = target.stat()
            if (stat.st_dev, stat.st_ino) == identity:
                target.unlink()
        except FileNotFoundError:
            pass
