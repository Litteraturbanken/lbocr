"""Train Fenrir and read pages with it on rented GPUs at https://modal.com. See README.md.

    modal run training/modal_app.py::fetch                              # the base model, from Hugging Face
    modal run training/modal_app.py::fetch --what data                  # the pages, from Hugging Face
    modal run --detach training/modal_app.py::train --name first
    modal run training/modal_app.py::read --adapter first/5511 --part validation --out FOLDER [--fast]

`read` writes one text file per page to FOLDER, ready for score.py in the data repository.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
MODEL, DATA = "litteraturbanken/fenrir-ocr", "litteraturbanken/fenrir-ocr-data"
GPU, CONTAINERS = "A10G", 8
TRAIN_GPU = "H100"  # training needs about 50 GB

app = modal.App("fenrir")
volume = modal.Volume.from_name("fenrir", create_if_missing=True)
# MLX compiles its kernels on the first pages, which takes minutes. Keep them for the next container.
kernels = modal.Volume.from_name("fenrir-kernels", create_if_missing=True)
image = (
    modal.Image.from_registry("python:3.12-slim-trixie")
    .apt_install("libgl1", "libglib2.0-0t64", "libgomp1")
    .pip_install("uv==0.13.6")
    .run_commands(
        "uv pip install --system --no-cache 'mlx[cuda12]==0.33.0' mlx-vlm==0.8.5 transformers==5.27.1 numpy==2.5.5"
        " opencv-python-headless==5.1.0.95 pillow==13.0.0 rapidfuzz==3.14.7 safetensors==0.8.0",
        # MLX compiles some kernels when it runs, and needs the CUDA headers for that.
        "uv pip install --system nvidia-cuda-runtime-cu12==12.9.79 nvidia-cuda-nvcc-cu12==12.9.86"
        " nvidia-cuda-cccl-cu12==12.9.27",
        "set -eu; cd /usr/local/lib/python3.12/site-packages/nvidia; mkdir -p /opt/cuda/include;"
        " for d in cuda_runtime cuda_nvcc cuda_cccl; do cp -R $d/include/. /opt/cuda/include/; done;"
        " test -f /opt/cuda/include/cuda.h",
    )
    .env({"MLX_USE_CUDA_GRAPHS": "0", "CUDA_HOME": "/opt/cuda", "CUDA_PATH": "/opt/cuda",
          "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(ROOT / "src/lbocr", "/code/lbocr", ignore=["**/__pycache__"])
    .add_local_file(ROOT / "training/train.py", "/code/training/train.py")
)


@app.function(image=image, volumes={"/data": volume}, timeout=1200, cpu=4, memory=8192)
def fetch(what: str = "model", revision: str = "main", name: str = "public"):
    """The base model, or the pages (what="data") as /sets/NAME."""
    from huggingface_hub import snapshot_download

    if what == "model":
        path = snapshot_download(MODEL, revision=revision, allow_patterns=["base/*"], local_dir="/data/model")
    else:
        path = snapshot_download(DATA, repo_type="dataset", revision=revision, local_dir=f"/data/sets/{name}")
    volume.commit()
    print(what, "in", path, sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) // 2**20, "MB")
    if what != "model":
        check.local(name)


@app.function(image=image, volumes={"/data": volume}, timeout=1200, cpu=4)
def check(name: str = "public"):
    """Compare the pages in /sets/NAME with their checksums."""
    import hashlib
    from concurrent.futures import ThreadPoolExecutor

    root = Path("/data/sets") / name
    sums = [line.split("  ", 1) for line in (root / "SHA256SUMS").read_text().splitlines()]
    sums = [(digest, file) for digest, file in sums if "/" in file]
    with ThreadPoolExecutor(16) as pool:
        same = list(pool.map(lambda x: hashlib.sha256((root / x[1]).read_bytes()).hexdigest() == x[0], sums))
    if not all(same):
        raise SystemExit(f"{same.count(False)} files differ, such as {sums[same.index(False)][1]}")
    print(len(same), "files have the right checksum")


@app.function(image=image, volumes={"/data": volume, "/kernels": kernels}, gpu=TRAIN_GPU, cpu=4, memory=32768,
              timeout=6 * 3600, max_containers=2, single_use_containers=True,
              retries=3)  # a new container continues from the last checkpoint
def train(name: str, data: str = "public", steps: int = 0, peak: float = 0):
    """Train on /sets/DATA into /runs/NAME. Start it again to continue a run that stopped."""
    import os
    import sys

    os.environ["MLX_PTX_CACHE_DIR"] = f"/kernels/{TRAIN_GPU}"
    sys.path[:0] = ["/code", "/code/training"]
    import train as script

    script.main("/data/model/base", f"/data/sets/{data}", f"/data/runs/{name}", steps, peak or script.PEAK, volume.commit)
    kernels.commit()


@app.cls(image=image, volumes={"/data": volume.read_only(), "/kernels": kernels}, gpu=GPU, cpu=4, memory=16384, timeout=900,
         max_containers=CONTAINERS, scaledown_window=30)
class Reader:
    adapter: str = modal.parameter()

    @modal.enter()
    def start(self):
        import os
        import sys

        os.environ["MLX_PTX_CACHE_DIR"] = f"/kernels/{GPU}"
        sys.path.insert(0, "/code")
        from lbocr.fenrir.model import Model

        self.model = Model(Path("/data/model/base"), Path(f"/data/runs/{self.adapter}.safetensors"))

    @modal.exit()
    def stop(self):
        kernels.commit()

    @modal.method()
    def page(self, path: str, fast: bool):
        from lbocr.fenrir.reader import PageFailed, read_page
        from PIL import Image

        start = time.monotonic()
        with Image.open(f"/data/sets/{path}") as raw:
            im = raw.convert("RGB")
        try:
            text, note = read_page(self.model, im, fast)
        except PageFailed as e:
            text, note = "", f"failed: {e}"
        return {"page": path, "text": text, "note": note, "seconds": round(time.monotonic() - start, 1)}


@app.local_entrypoint()
def read(adapter: str, out: str, part: str = "benchmark", data: str = "public", fast: bool = False, limit: int = 0):
    folder, start = Path(out), time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    listing = b"".join(volume.read_file(f"sets/{data}/{part}/metadata.jsonl")).decode()
    pages = {f"{data}/{part}/{r['file_name']}": r["id"] for r in map(json.loads, listing.splitlines())}
    todo = [p for p, i in pages.items() if not (folder / f"{i}.txt").exists()][: limit or None]
    seconds = 0
    for r in Reader(adapter=adapter).page.map(todo, kwargs={"fast": fast}, order_outputs=False):
        (folder / f"{pages[r['page']]}.txt").write_text(r["text"], encoding="utf-8")
        seconds += r["seconds"]
        print(pages[r["page"]], f"{r['seconds']} s", r["note"], flush=True)
    print(f"{len(todo)} pages in {time.monotonic() - start:.0f} s, {seconds:.0f} s of reading")
