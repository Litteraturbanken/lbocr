"""`lbocr setup`: download models and a prebuilt llama.cpp into ~/Library/Application Support/lbocr."""

from __future__ import annotations

import hashlib
import json
import os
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


def _space(path: Path, needed: int, description: str) -> None:
    free = shutil.disk_usage(path).free
    required = needed + 512 * 1024**2
    if free < required:
        raise SystemExit(f"Not enough disk space for {description}: needs {required / GB:.2f} GiB including margin, {free / GB:.2f} GiB free")


def _hash(path: Path, algorithm: str, prefix: bytes = b"") -> str:
    digest = hashlib.new(algorithm)
    digest.update(prefix)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hf(repo: str, filename: str, dest: Path, revision: str) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    item = next((f for f in info.siblings if f.rfilename == filename), None)
    if item is None or item.size is None or info.sha != revision:
        raise SystemExit(f"Cannot determine the size or revision of {repo}/{filename}; no download started")
    lfs = item.lfs or {}
    sha256 = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    blob_id = getattr(item, "blob_id", None)
    if not sha256 and not blob_id:
        raise SystemExit(f"No checksum available for {repo}/{filename}; no download started")

    def valid(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size != item.size:
            return False
        if sha256:
            return _hash(path, "sha256") == sha256
        return _hash(path, "sha1", f"blob {item.size}\0".encode()) == blob_id

    dest.mkdir(parents=True, exist_ok=True)
    target = dest / filename
    if target.exists():
        if not valid(target):
            raise SystemExit(f"Existing file failed verification: {target}. Move it aside and retry.")
        print(f"  ✓ {filename} (verified)")
        return target
    _space(dest, item.size, filename)
    print(f"  ↓ {filename} from huggingface.co/{repo} at {info.sha}")
    with tempfile.TemporaryDirectory(prefix=".lbocr-download-", dir=dest) as tmp:
        downloaded = Path(hf_hub_download(repo, filename, revision=info.sha, local_dir=tmp))
        if not valid(downloaded):
            raise SystemExit(f"Verification failed for {repo}/{filename}")
        os.replace(downloaded, target)
    return target


def _github_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "lbocr"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _llama_asset(build: str) -> tuple[str, dict]:
    base = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
    releases = _github_json(f"{base}?per_page=30") if build == "latest" else [_github_json(f"{base}/tags/{build}")]
    for rel in releases:
        for asset in rel["assets"]:
            if re.search(r"bin-macos-arm64\.(tar\.gz|zip)$", asset["name"]):
                return rel["tag_name"], asset
    raise SystemExit(f"No macOS arm64 build of llama.cpp found for {build!r}")


def install_llama(build: str) -> Path:
    tag, asset = _llama_asset(build)
    parent = config.HOME / "llama.cpp"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / tag
    marker = dest / ".lbocr-complete"
    if dest.exists():
        servers = list(dest.rglob("llama-server"))
        if marker.is_file() and len(servers) == 1 and marker.read_text().strip() == asset.get("digest"):
            print(f"  ✓ llama.cpp {tag} (previously verified)")
            return servers[0]
        raise SystemExit(f"Existing llama.cpp installation cannot be verified: {dest}. Move it aside and retry.")
    size = asset.get("size")
    digest = asset.get("digest")
    if not isinstance(size, int) or size <= 0 or not digest or not digest.startswith("sha256:"):
        raise SystemExit(f"Missing size or SHA-256 for llama.cpp {tag}; no download started")
    _space(parent, size, f"llama.cpp {tag} archive")
    print(f"  ↓ llama.cpp {tag} (prebuilt for Apple Silicon)")
    with tempfile.TemporaryDirectory(prefix=".lbocr-llama-", dir=parent) as tmp:
        tmpdir = Path(tmp)
        archive = tmpdir / asset["name"]
        urllib.request.urlretrieve(asset["browser_download_url"], archive)
        if archive.stat().st_size != size or _hash(archive, "sha256") != digest[7:]:
            raise SystemExit("llama.cpp archive failed size or SHA-256 verification")
        staged = tmpdir / "unpacked"
        staged.mkdir()
        if archive.name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                _space(parent, sum(item.file_size for item in z.infolist()), "llama.cpp extraction")
                if any(Path(item.filename).is_absolute() or ".." in Path(item.filename).parts for item in z.infolist()):
                    raise SystemExit("Unsafe path in llama.cpp archive")
                z.extractall(staged)
        else:
            with tarfile.open(archive) as t:
                _space(parent, sum(item.size for item in t.getmembers() if item.isfile()), "llama.cpp extraction")
                t.extractall(staged, filter="data")
        servers = list(staged.rglob("llama-server"))
        if len(servers) != 1 or not servers[0].is_file():
            raise SystemExit("llama.cpp archive must contain one llama-server")
        server = servers[0]
        for f in server.parent.iterdir():
            if f.is_file() and not f.suffix:
                f.chmod(0o755)
        out = subprocess.run([str(server), "--version"], capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(f"llama-server does not run:\n{out.stdout}{out.stderr}")
        relative = server.relative_to(staged)
        (staged / marker.name).write_text(digest + "\n")
        os.rename(staged, dest)
    return dest / relative


def _python_env(dest: Path) -> Path:
    """The separate environment for Fenrir."""
    python = dest / "bin" / "python"
    marker = dest / ".lbocr-complete"
    wanted = "\n".join(config.FENRIR_PACKAGES) + "\n"
    if marker.is_file() and python.exists() and marker.read_text() == wanted:
        print("  ✓ Python environment for Fenrir")
        return python
    uv = shutil.which("uv") or shutil.which("uv", path="/opt/homebrew/bin:" + str(Path("~/.local/bin").expanduser()))
    if not uv:
        raise SystemExit("uv is needed to install Fenrir: brew install uv")
    print("  ↓ Python packages for Fenrir")
    subprocess.run([uv, "venv", "--quiet", "--clear", "--python", "3.12", str(dest)], check=True)
    subprocess.run([uv, "pip", "install", "--quiet", "--python", str(python), *config.FENRIR_PACKAGES], check=True)
    marker.write_text(wanted)
    return python


def _fenrir_ok(folder: Path) -> bool:
    return all((folder / name).is_file() and _hash(folder / name, "sha256") == digest
               for name, digest in config.FENRIR_FILES.items())


def _fenrir_model(source: Path | None, target: Path) -> None:
    """The adapter and its base model (6 GB), from Hugging Face or from a folder with the same files."""
    if target.exists():
        if not _fenrir_ok(target):
            raise SystemExit(f"Existing model failed verification: {target}. Move it aside and retry.")
        print("  ✓ Fenrir model (verified)")
        return
    if source is not None and not _fenrir_ok(source):
        raise SystemExit(f"{source} does not hold the model files this version of lbocr was tested with")
    target.parent.mkdir(parents=True, exist_ok=True)
    _space(target.parent, 6 * GB, "the Fenrir model")
    with tempfile.TemporaryDirectory(prefix=".lbocr-fenrir-", dir=target.parent) as tmp:
        staged = Path(tmp) / "model"
        if source is not None:
            for name in config.FENRIR_FILES:
                (staged / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, staged / name)
        else:
            from huggingface_hub import snapshot_download

            print(f"  ↓ huggingface.co/{config.FENRIR_REPO} at {config.FENRIR_REVISION}")
            snapshot_download(config.FENRIR_REPO, revision=config.FENRIR_REVISION, local_dir=staged,
                              allow_patterns=list(config.FENRIR_FILES))
        if not _fenrir_ok(staged):
            raise SystemExit("The Fenrir model failed verification")
        os.rename(staged, target)
    print("  ✓ Fenrir model (verified)")


def install_fenrir(source: Path | None) -> dict:
    home = config.fenrir_home()
    _fenrir_model(source, home)
    python = _python_env(config.HOME / "fenrir-python")
    return {"revision": config.FENRIR_REVISION, "python": str(python), "base": str(home / "base"),
            "adapter": str(home / "adapter.safetensors")}


def run(engines: list[str], quant: str | None, llama_build: str, fenrir_dir: Path | None = None) -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("lbocr setup requires a Mac with Apple Silicon")
    if not engines or any(engine not in {"fraktur", "swe19", "fenrir"} for engine in engines):
        raise SystemExit("Invalid engines; choose one or more of fraktur,swe19,fenrir")
    cfg = config.load()
    quant = quant or config.default_quant()
    config.HOME.mkdir(parents=True, exist_ok=True)
    print(f"Installing into {config.HOME}  (RAM {config.total_ram_gb():.0f} GiB)")
    print("Kraken, Swedish fraktur model:")
    _hf(config.KRAKEN_REPO, config.KRAKEN_FILE, config.kraken_model().parent, config.KRAKEN_REVISION)
    if "swe19" in engines:
        cfg["llama_server"] = str(install_llama(llama_build))
        model, mmproj = config.swe19_files("8b", quant)
        print(f"Swe19centOCR-8B {quant}:")
        _hf(config.SWE19["8b"]["repo"], model.name, model.parent, config.SWE19["8b"]["revision"])
        _hf(config.SWE19["8b"]["repo"], mmproj.name, mmproj.parent, config.SWE19["8b"]["revision"])
        cfg.setdefault("swe19", {})["8b"] = quant
    if "fenrir" in engines:
        print(f"Fenrir {config.FENRIR_VERSION}:")
        cfg["fenrir"] = install_fenrir(fenrir_dir)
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
    fenrir = cfg.get("fenrir")
    if not fenrir:
        print("  – Fenrir: not installed. To install it, run: lbocr setup")
    elif fenrir.get("revision") != config.FENRIR_REVISION:
        line(False, "Fenrir", "this lbocr needs a newer version. Run: lbocr setup")
    else:
        line(all(Path(fenrir[k]).exists() for k in ("python", "base", "adapter")), "Fenrir",
             str(Path(fenrir["base"]).parent))
    quant = cfg.get("swe19", {}).get("8b")
    if quant:
        server = cfg.get("llama_server")
        line(bool(server and Path(server).exists()), "llama-server", server or "")
        model, mmproj = config.swe19_files("8b", quant)
        line(model.exists() and mmproj.exists(), f"Swe19centOCR-8B {quant}", str(model.parent))
    else:
        print("  – Swe19centOCR: not installed (optional)")
    return 0 if ok else 1
