"""`lbocr setup`: download models and a prebuilt llama.cpp into ~/Library/Application Support/lbocr."""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from . import config

GB = 1024**3


def _hf(repo: str, filename: str, dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    target = dest / filename
    if target.exists():
        print(f"  ✓ {filename} (already downloaded)")
        return target
    print(f"  ↓ {filename} from huggingface.co/{repo}")
    return Path(hf_hub_download(repo, filename, local_dir=dest))


def _hf_size(repo: str, filename: str) -> int:
    from huggingface_hub import HfApi

    try:
        info = HfApi().model_info(repo, files_metadata=True)
        return next(f.size or 0 for f in info.siblings if f.rfilename == filename)
    except Exception:
        return 0


def _github_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "lbocr"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _llama_asset(build: str) -> tuple[str, str]:
    base = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
    releases = _github_json(f"{base}?per_page=30") if build == "latest" else [_github_json(f"{base}/tags/{build}")]
    for rel in releases:
        for a in rel["assets"]:
            if re.search(r"bin-macos-arm64\.(tar\.gz|zip)$", a["name"]):
                return rel["tag_name"], a["browser_download_url"]
    raise SystemExit(f"No macOS arm64 build of llama.cpp found for {build!r}")


def install_llama(build: str) -> Path:
    tag, url = _llama_asset(build)
    dest = config.HOME / "llama.cpp" / tag
    found = list(dest.rglob("llama-server")) if dest.exists() else []
    if found:
        print(f"  ✓ llama.cpp {tag} (already installed)")
        return found[0]
    print(f"  ↓ llama.cpp {tag} (prebuilt for Apple Silicon)")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / url.rsplit("/", 1)[-1]
        urllib.request.urlretrieve(url, archive)
        dest.mkdir(parents=True, exist_ok=True)
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(dest)
        else:
            with tarfile.open(archive) as t:
                t.extractall(dest, filter="data")
    server = next(dest.rglob("llama-server"))
    for f in server.parent.iterdir():
        if f.is_file() and not f.suffix:
            f.chmod(0o755)
    # Files fetched by a browser get a quarantine flag; ours shouldn't, but clear it to be sure.
    subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(dest)], capture_output=True)
    out = subprocess.run([str(server), "--version"], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"llama-server does not run:\n{out.stdout}{out.stderr}")
    return server


def run(engines: list[str], swe19_sizes: list[str], quant: str | None, llama_build: str) -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        print("Warning: lbocr is made for Macs with Apple Silicon (M1 or later). "
              "Kraken will work elsewhere; Swe19centOCR setup will not.")
    cfg = config.load()
    ram = config.total_ram_gb()
    quant = quant or config.default_quant()
    config.HOME.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(config.HOME).free / GB
    print(f"Installing into {config.HOME}  (RAM {ram:.0f} GB, free disk {free:.0f} GB)")

    if "fraktur" in engines:
        print("Kraken, Swedish fraktur model (MagnusKolsjo/svensk-fraktur-kraken, CC-BY-4.0):")
        _hf(config.KRAKEN_REPO, config.KRAKEN_FILE, config.kraken_model().parent)
    if "swe19" in engines:
        if "fraktur" not in engines and not config.kraken_model().exists():
            print("Kraken model (needed for line positions):")
            _hf(config.KRAKEN_REPO, config.KRAKEN_FILE, config.kraken_model().parent)
        cfg["llama_server"] = str(install_llama(llama_build))
        cfg.setdefault("swe19", {})
        for size in swe19_sizes:
            if size == "8b" and ram <= 8:
                print("  ! 8 GB of RAM is too little for the 8B model; use --swe19 2b")
            m = config.SWE19[size]
            model, mmproj = config.swe19_files(size, quant)
            missing = [f.name for f in (model, mmproj) if not f.exists()]
            need = sum(_hf_size(m["repo"], name) for name in missing) / GB + 0.5 if missing else 0
            if free < need:
                raise SystemExit(f"Not enough disk space for Swe19centOCR-{size} {quant}: "
                                 f"needs {need:.1f} GB, {free:.1f} GB free.")
            print(f"Swe19centOCR-{size.upper()} {quant} (J0hanski, Apache-2.0; GGUF by mradermacher):")
            _hf(m["repo"], model.name, model.parent)
            _hf(m["repo"], mmproj.name, mmproj.parent)
            cfg["swe19"][size] = quant
    config.save(cfg)
    print("\nSetup complete. Try:  lbocr run --proof --pages 1-2 some.pdf")


def doctor() -> int:
    cfg = config.load()
    ok = True

    def line(good: bool, label: str, detail: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"  {'✓' if good else '✗'} {label}{(': ' + detail) if detail else ''}")

    print(f"lbocr home: {config.HOME}")
    print(f"RAM: {config.total_ram_gb():.0f} GB, machine: {platform.machine()}, macOS {platform.mac_ver()[0]}")
    line(config.kraken_model().exists(), "Kraken fraktur model", str(config.kraken_model()))
    server = cfg.get("llama_server")
    line(bool(server and Path(server).exists()), "llama-server", server or "not installed (only needed for swe19)")
    for size, quant in cfg.get("swe19", {}).items():
        model, mmproj = config.swe19_files(size, quant)
        line(model.exists() and mmproj.exists(), f"Swe19centOCR-{size.upper()} {quant}", str(model.parent))
    return 0 if ok else 1
