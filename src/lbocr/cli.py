"""Command line interface: lbocr setup | run | doctor | alfred."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import tempfile
import subprocess
import sys
import time
import traceback
from pathlib import Path

from . import __version__, config


def notify(title: str, msg: str) -> None:
    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
    subprocess.run(["osascript", "-e", f'display notification "{esc(msg)}" with title "{esc(title)}"'],
                   capture_output=True)


def _inputs(raw: list[str]) -> list[Path]:
    # Alfred hands over several files as one tab-separated argument.
    out = []
    for item in raw:
        for part in item.replace("\n", "\t").split("\t"):
            if part.strip():
                out.append(Path(part.strip()).expanduser())
    return out


def cmd_run(a: argparse.Namespace) -> int:
    from .pipeline import Engines, Options, parse_pages, process
    import pymupdf

    files = _inputs(a.inputs)
    missing = [f for f in files if not f.is_file()]
    if missing:
        sys.exit(f"Not found: {', '.join(map(str, missing))}")
    engine = a.engine or ("fenrir" if a.fast else ("fraktur" if a.cpu else config.default_engine()))
    opts = Options(engine=engine, proof=a.proof, txt=a.txt,
                   long_s=a.long_s, out_dir=Path(a.out_dir).expanduser() if a.out_dir else None,
                   gpu=not a.cpu, fast=a.fast)

    if a.fast and engine != "fenrir":
        sys.exit("--fast only works with --engine fenrir")
    if a.cpu and engine == "fenrir":
        sys.exit("--engine fenrir needs the GPU")

    def log(msg: str) -> None:
        print(msg, flush=True)

    # One job at a time: two models loaded at once would not fit in 16 GB.
    config.HOME.mkdir(parents=True, exist_ok=True)
    lock = open(config.HOME / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("Another lbocr job is running; waiting for it to finish …")
        if a.notify:
            notify("lbocr", "Queued behind another OCR job")
        fcntl.flock(lock, fcntl.LOCK_EX)

    state = {}

    def write_status() -> None:
        if a.status_file:
            path = Path(a.status_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".status-", dir=path.parent)
            try:
                with os.fdopen(fd, "w") as stream:
                    json.dump(state, stream)
                os.replace(name, path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)

    def progress(page: int, total: int) -> None:
        state.update(page=page, pages=total)
        write_status()
        if a.queue_root:
            from .queue import wait_if_paused
            wait_if_paused(Path(a.queue_root), state, write_status)

    def before_publish() -> None:
        if a.queue_root and a.queue_job:
            from .queue import begin_publication
            begin_publication(Path(a.queue_root), a.queue_job)

    started = time.time()
    names = ", ".join(f.name for f in files)
    if a.notify:
        notify("lbocr", f"Started ({opts.engine}): {names}")
    results = []
    try:
        with Engines(opts, log) as engines:
            for f in files:
                log(f"{f}  [{opts.engine}]")
                with pymupdf.open(f) as d:
                    opts.pages = parse_pages(a.pages, d.page_count)
                results.append(process(f, opts, engines, log, progress, before_publish))
                state["results"] = {key: str(value) for key, value in results[-1].items()}
                write_status()
    except BaseException as e:
        if a.notify and not isinstance(e, KeyboardInterrupt):
            notify("lbocr failed", f"{names}: {e}"[:200])
        if isinstance(e, SystemExit):
            raise
        traceback.print_exc()
        return 1
    if a.notify:
        mins = (time.time() - started) / 60
        notify("lbocr done", f"{names} ({mins:.1f} min)")
        if results:
            subprocess.run(["open", "-R", str(results[-1]["pdf"])])
    return 0


def cmd_preview(a: argparse.Namespace) -> int:
    import json
    from .preview import render

    try:
        result = render(Path(a.pdf).expanduser(), a.page, Path(a.output).expanduser())
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"Preview failed: {exc}")
    print(json.dumps(result, ensure_ascii=False))
    return 0


def cmd_setup(a: argparse.Namespace) -> int:
    from . import install

    engines = [e.strip() for e in a.engines.split(",")]
    folder = Path(a.fenrir_dir).expanduser().resolve() if a.fenrir_dir else None
    install.run(engines, a.quant, a.llama_build, folder)
    return 0


def cmd_doctor(a: argparse.Namespace) -> int:
    from . import install

    return install.doctor()


def cmd_alfred(a: argparse.Namespace) -> int:
    from . import alfred

    path = alfred.build(Path(a.out).expanduser() if a.out else None)
    print(f"Wrote {path}")
    if not a.no_open:
        subprocess.run(["open", str(path)])
        print("Alfred should now ask to import the workflow.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lbocr", description=__doc__)
    p.add_argument("--version", action="version", version=f"lbocr {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="OCR one or more PDFs")
    r.add_argument("inputs", nargs="+", help="PDF files (each page an image)")
    r.add_argument("-e", "--engine", choices=["fraktur", "swe19", "fenrir"],
                   help="fenrir = our adapted Swe19centOCR, for all print (most accurate, slowest; default if "
                        "installed); fraktur = Kraken, for blackletter (default otherwise); swe19 = "
                        "Swe19centOCR, for roman type")
    r.add_argument("--fast", action="store_true",
                   help="fenrir only: read each page once instead of combining several close-ups")
    r.add_argument("-p", "--proof", action="store_true", help="also write a proof PDF: the text in black on white")
    r.add_argument("--txt", action="store_true", help="also write the plain text")
    r.add_argument("--pages", help="only these pages, e.g. 1-3,7 (the output then holds only them)")
    r.add_argument("-o", "--out-dir", help="output folder (default: next to the input)")
    r.add_argument("--long-s", choices=["keep", "normalize", "restore"], default="keep",
                   help="keep the model's ſ/s as is (default); normalize: write ſ as s, so the PDF can be "
                        "searched with modern spelling; restore: turn s into ſ except at word end (swe19, fenrir)")
    r.add_argument("--cpu", action="store_true", help="do not use the GPU for Swe19centOCR (very slow)")
    r.add_argument("--status-file", help=argparse.SUPPRESS)
    r.add_argument("--queue-root", help=argparse.SUPPRESS)
    r.add_argument("--queue-job", help=argparse.SUPPRESS)
    r.add_argument("--notify", action="store_true", help="macOS notifications (used by Alfred)")
    r.set_defaults(func=cmd_run)

    preview = sub.add_parser("preview", help="render up to three PDF pages")
    preview.add_argument("pdf", help="PDF to preview")
    preview.add_argument("--output", required=True, help="directory for preview images")
    preview.add_argument("--page", type=int, help="first page to show (default: near the middle)")
    preview.set_defaults(func=cmd_preview)

    s = sub.add_parser("setup", help="download models and llama.cpp")
    s.add_argument("--engines", default="fraktur,fenrir", help="any of fraktur,swe19,fenrir (default: fraktur,fenrir)")
    s.add_argument("--fenrir-dir", help="folder with Fenrir's files, instead of downloading them")
    s.add_argument("--quant", help="GGUF quantization (default: Q4_K_M with ≤24 GB RAM, else Q8_0)")
    s.add_argument("--llama-build", default=config.LLAMA_BUILD, help="llama.cpp release tag, or 'latest'")
    s.set_defaults(func=cmd_setup)

    d = sub.add_parser("doctor", help="show what is installed")
    d.set_defaults(func=cmd_doctor)

    al = sub.add_parser("alfred", help="build and import the Alfred workflow")
    al.add_argument("--out", help="where to write lbocr.alfredworkflow")
    al.add_argument("--no-open", action="store_true", help="only write the file")
    al.set_defaults(func=cmd_alfred)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
