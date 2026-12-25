"""Try the vLLM version of Fenrir on a rented GPU at https://modal.com. See README.md.

    modal run server/modal_app.py::merge
    modal run server/modal_app.py::test --out FOLDER --parts public/benchmark,public/validation [--fast] [--repeat 5]
    modal run server/modal_app.py::positions --out FOLDER [--limit 16]
"""

import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
GPU = os.environ.get("FENRIR_GPU", "A100-40GB")

app = modal.App("fenrir-server")
volume = modal.Volume.from_name("fenrir", create_if_missing=True)
cache = modal.Volume.from_name("fenrir-vllm-cache", create_if_missing=True)
small = (
    modal.Image.debian_slim(python_version="3.12").uv_pip_install("mlx[cpu]==0.33.0")
    .add_local_file(ROOT / "server/merge.py", "/code/merge.py")
)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("vllm==0.36.0", "opencv-python-headless==5.1.0.95", "rapidfuzz==3.14.7")
    .env({"VLLM_CACHE_ROOT": "/cache", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"})
    .add_local_dir(ROOT / "src/lbocr", "/code/lbocr", ignore=["**/__pycache__"])
    .add_local_file(ROOT / "server/serve.sh", "/code/serve.sh")
)

kraken = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libvips42")
    .uv_pip_install("kraken>=7.3,<8", "pymupdf==1.26.7", "pymupdf-fonts>=1.0.5", "rapidfuzz>=3.0", "huggingface_hub>=0.24")
    .run_commands("python -c \"from huggingface_hub import hf_hub_download as get; "
                  "get('MagnusKolsjo/svensk-fraktur-kraken', 'svensk_fraktur.mlmodel', local_dir='/model', "
                  "revision='d0b838733818208fea6323ebe46079a819f46c58')\"")
    .add_local_dir(ROOT / "src/lbocr", "/code/lbocr", ignore=["**/__pycache__"])
)


@app.function(image=small, volumes={"/data": volume}, cpu=4, memory=24576, timeout=1200)
def merge():
    subprocess.run(["python", "/code/merge.py", "/data/model", "/data/vllm"], check=True)
    volume.commit()


@app.function(image=image, volumes={"/data": volume, "/cache": cache}, gpu=GPU, cpu=16, memory=49152, timeout=1200)
def run(parts: list[str], fast: bool, repeat: int, workers: int):
    import sys

    sys.path.insert(0, "/code")
    os.environ["PYTHONPATH"] = "/code"
    from lbocr.fenrir.server import SCANS, read

    start, texts = time.monotonic(), {}
    server = subprocess.Popen(["bash", "/code/serve.sh", "/data/vllm"], stdout=open("/tmp/log", "w"), stderr=subprocess.STDOUT)
    try:
        while True:
            try:
                urllib.request.urlopen("http://localhost:8000/health", timeout=2).close()
                break
            except OSError:
                if server.poll() is not None or time.monotonic() - start > 600:
                    raise RuntimeError(Path("/tmp/log").read_text()[-6000:])
                time.sleep(2)
        print(f"{GPU}: ready after {time.monotonic() - start:.0f} s", flush=True)
        cache.commit()
        for part in parts:
            scans = sorted(p for p in Path("/data/sets", part, "images").iterdir() if p.suffix.lower() in SCANS)
            for n in range(repeat):  # the same scans again only to measure the speed: the server keeps nothing
                here = Path("/tmp/scans", part, str(n))
                here.mkdir(parents=True)
                for p in scans:
                    (here / f"{p.stem}__{n}{p.suffix}").symlink_to(p)
            print(part, "fast" if fast else "normal", flush=True)
            out = Path("/tmp/texts", part)
            read("http://localhost:8000", sorted(Path("/tmp/scans", part).glob("*/*")), out, fast, workers)
            texts[part] = {p.name.replace("__0.txt", ".txt"): p.read_text() for p in out.glob("*__0.txt")}
    finally:
        print("\n".join(x for x in Path("/tmp/log").read_text().splitlines() if "throughput" in x or "ERROR" in x)[-3000:])
        server.terminate()
    return texts


@app.function(image=kraken, volumes={"/data": volume}, cpu=8, memory=24576, timeout=900)
def find_lines(part: str, limit: int, workers: int):
    scans = Path("/tmp/scans")
    scans.mkdir()
    for p in sorted(Path("/data/sets", part, "images").iterdir())[:limit]:
        (scans / p.name).symlink_to(p)
    start = time.monotonic()
    subprocess.run(["python", "-m", "lbocr.scans", "lines", scans, "/tmp/lines", "--workers", str(workers),
                    "--model", "/model/svensk_fraktur.mlmodel"], check=True, cwd="/code")
    print(f"{limit} pages in {time.monotonic() - start:.0f} s, {workers} at a time on 8 cores")
    return {p.name: p.read_text() for p in Path("/tmp/lines").iterdir()}


@app.local_entrypoint()
def positions(out: str, part: str = "public/benchmark", limit: int = 16, workers: int = 4):
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, lines in find_lines.remote(part, limit, workers).items():
        Path(out, name).write_text(lines, encoding="utf-8")


@app.local_entrypoint()
def test(out: str, parts: str = "public/benchmark", fast: bool = False, repeat: int = 1, workers: int = 64):
    for part, texts in run.remote(parts.split(","), fast, repeat, workers).items():
        folder = Path(out, part)
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            (folder / name).write_text(text, encoding="utf-8")
        print(len(texts), "texts in", folder)
