"""Give the texts from a GPU server their word positions. See server/README.md.

    python -m lbocr.scans lines SCANS LINES [--workers 8]     find the lines of every scan with Kraken
    python -m lbocr.scans pdf SCANS LINES TEXTS BOOK.pdf      write one searchable PDF

SCANS is a folder with one image per page, in the order of their names. The lines, the texts and the pages of the PDF
belong together by the name of the scan. Scans that already have their lines are skipped.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from . import align, config
from .layout import Kraken, load_lines, save_lines

SCANS = {".jpeg", ".jpg", ".png", ".tif", ".tiff"}
_kraken = None


def images(folder: Path) -> list[Path]:
    scans = sorted(p for p in folder.iterdir() if p.suffix.lower() in SCANS and not p.name.startswith("."))
    if len({p.stem for p in scans}) < len(scans):
        raise SystemExit("Two scans have the same name.")
    return scans


def _start(model: Path, threads: int) -> None:
    global _kraken
    import torch

    torch.set_num_threads(threads)
    _kraken = Kraken(model)


def _find(scan: Path, target: Path) -> int:
    with Image.open(scan) as im:
        lines = _kraken.lines(im.convert("RGB"))
    save_lines(target, lines)
    return len(lines)


def find_lines(scans: list[Path], out: Path, model: Path, workers: int = 1) -> list[str]:
    """Save the lines of the scans that have none yet. Returns the names of those that failed."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in scans if not (out / f"{s.stem}.json").exists()]
    if not todo:
        return []
    failed, threads = [], max(1, (os.cpu_count() or 1) // workers)
    with ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), _start, (model, threads)) as pool:
        jobs = {pool.submit(_find, s, out / f"{s.stem}.json"): s.name for s in todo}
        for job in as_completed(jobs):
            try:
                print(jobs[job], job.result(), "lines", flush=True)
            except (OSError, ValueError, RuntimeError) as e:
                failed.append(jobs[job])
                print(jobs[job], f"failed: {e}", flush=True)
    return failed


def write_pdf(scans: list[Path], lines: Path, texts: Path, target: Path, long_s: str = "keep") -> int:
    """One page per scan, with the words invisible in their places. Returns the number of words."""
    import pymupdf

    from . import pdfio

    missing = [s.name for s in scans if not ((lines / f"{s.stem}.json").exists() and (texts / f"{s.stem}.txt").exists())]
    if missing or not scans:
        raise SystemExit(f"{len(missing)} scans have no lines or no text: {', '.join(missing[:10])}")
    doc, count = pymupdf.open(), 0
    for scan in scans:
        with Image.open(scan) as im:
            size, dpi = im.size, im.info.get("dpi", (0, 0))[0]
            text = (texts / f"{scan.stem}.txt").read_text(encoding="utf-8")
            words, _ = align.place(text, load_lines(lines / f"{scan.stem}.json"), im, long_s)
        dpi = dpi if 100 <= dpi <= 1200 else 300
        page = doc.new_page(width=size[0] * 72 / dpi, height=size[1] * 72 / dpi)
        page.insert_image(page.rect, filename=scan)
        pdfio.put_words(page, words, size, visible=False)
        count += len(words)
    doc.subset_fonts()
    part = target.with_name(f".{target.name}.{os.getpid()}")
    doc.save(part, garbage=2, deflate=True)
    part.replace(target)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("lines")
    a.add_argument("scans", type=Path)
    a.add_argument("lines", type=Path)
    a.add_argument("--workers", type=int, default=1, help="pages at a time; each needs up to 4 GB of memory")
    a.add_argument("--model", type=Path, default=config.kraken_model(), help=f"{config.KRAKEN_FILE}")
    b = commands.add_parser("pdf")
    for name in ("scans", "lines", "texts", "pdf"):
        b.add_argument(name, type=Path)
    b.add_argument("--long-s", choices=("keep", "normalize"), default="keep")
    args = parser.parse_args()
    if args.command == "pdf":
        n = write_pdf(images(args.scans), args.lines, args.texts, args.pdf, args.long_s)
        print(f"{args.pdf}: {n} words")
    else:
        if not args.model.is_file():
            raise SystemExit(f"The Kraken model is not at {args.model}. See server/README.md.")
        if find_lines(images(args.scans), args.lines, args.model, args.workers):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
