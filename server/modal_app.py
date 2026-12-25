"""Try the vLLM version of Fenrir on a rented GPU at https://modal.com. See README.md.

    modal run server/modal_app.py::merge
    modal run server/modal_app.py::test --out FOLDER --parts public/benchmark,public/validation [--fast] [--repeat 5]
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


@app.local_entrypoint()
def test(out: str, parts: str = "public/benchmark", fast: bool = False, repeat: int = 1, workers: int = 64):
    for part, texts in run.remote(parts.split(","), fast, repeat, workers).items():
        folder = Path(out, part)
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in texts.items():
            (folder / name).write_text(text, encoding="utf-8")
        print(len(texts), "texts in", folder)
