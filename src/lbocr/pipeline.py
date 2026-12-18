"""Run one PDF through layout + OCR and write the new PDF(s)."""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pymupdf

from . import align, config, pdfio
from .layout import Kraken


@dataclass
class Options:
    engine: str = "fraktur"          # "fraktur" (Kraken) or "swe19" (Swe19centOCR)
    proof: bool = False
    txt: bool = False
    long_s: str = "keep"             # keep | normalize (ſ→s) | restore (s→ſ, for swe19)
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
    """Loads Kraken (always: it also provides the line positions) and, for swe19, llama-server."""

    def __init__(self, opts: Options, log: Callable[[str], None] = print):
        cfg = config.load()
        km = config.kraken_model()
        if not km.exists():
            raise SystemExit("The Kraken model is not installed. Run: lbocr setup")
        self.swe19 = None
        try:
            if opts.engine == "swe19":
                quant = cfg.get("swe19", {}).get("8b")
                server = cfg.get("llama_server")
                if not quant or not server or not Path(server).exists():
                    raise SystemExit("Swe19centOCR-8B is not installed. Run: lbocr setup")
                model, mmproj = config.swe19_files("8b", quant)
                from .vlm import Swe19
                log(f"Starting Swe19centOCR-8B ({quant}) …")
                self.swe19 = Swe19(Path(server), model, mmproj, gpu=opts.gpu)
                self.swe19.__enter__()
            log("Loading Kraken …")
            self.kraken = Kraken(km)
        except BaseException:
            if self.swe19:
                self.swe19.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self.swe19:
            self.swe19.__exit__(*exc)


def process(src: Path, opts: Options, engines: Engines, log: Callable[[str], None] = print,
            progress: Callable[[int, int], None] | None = None,
            before_publish: Callable[[], None] | None = None) -> dict[str, Path]:
    paths = output_paths(src, opts)
    doc = pymupdf.open(src)
    pages = opts.pages if opts.pages is not None else list(range(doc.page_count))
    if opts.pages is not None:
        doc.select(pages)
        pages = list(range(doc.page_count))
    proof = pymupdf.open() if opts.proof else None
    texts = []
    t_start = time.time()
    for n, pno in enumerate(pages, 1):
        t0 = time.time()
        page = doc[pno]
        pdfio.prepare(page)
        dpi = pdfio.page_dpi(page)
        im = pdfio.render(page, dpi)
        lines = engines.kraken.lines(im)
        if engines.swe19:
            text = engines.swe19.transcribe(im)
            if opts.long_s == "restore":
                text = align.long_s(text)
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
        log(f"  page {n}/{len(pages)}: {len(words)} words, {time.time() - t0:.0f} s")
        if progress:
            progress(n, len(pages))

    paths["pdf"].parent.mkdir(parents=True, exist_ok=True)
    linked = []
    try:
        with tempfile.TemporaryDirectory(prefix=".lbocr-output-", dir=paths["pdf"].parent) as tmp:
            staging = Path(tmp)
            staged = {key: staging / path.name for key, path in paths.items()}
            doc.subset_fonts()
            doc.save(staged["pdf"], garbage=3, deflate=True)
            if proof is not None:
                proof.subset_fonts()
                proof.save(staged["proof"], garbage=3, deflate=True)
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
