"""Paths, model registry and the small JSON config written by `lbocr setup`."""

from __future__ import annotations

import json
import os
from pathlib import Path

HOME = Path(os.environ.get("LBOCR_HOME", "~/Library/Application Support/lbocr")).expanduser()
CONFIG_FILE = HOME / "config.json"
LOG_FILE = Path("~/Library/Logs/lbocr.log").expanduser()

KRAKEN_REPO = "MagnusKolsjo/svensk-fraktur-kraken"
KRAKEN_FILE = "svensk_fraktur.mlmodel"
KRAKEN_REVISION = "d0b838733818208fea6323ebe46079a819f46c58"

# Swe19centOCR (J0hanski, Apache-2.0), GGUF conversions by mradermacher.
SWE19 = {
    "8b": {"repo": "mradermacher/Swe19centOCR-8B-GGUF", "stem": "Swe19centOCR-8B",
           "revision": "18b5bad07d4caaf54446360d244b4114858a3b91"},
}
SWE19_PROMPT = (
    "Transcribe the text exactly as it appears in the image. "
    "Do not write anything but the actual transcription!"
)

# llama.cpp build that has been tested with Swe19centOCR. `lbocr setup --llama-build latest` overrides.
LLAMA_BUILD = "b13373"


def load() -> dict:
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text())
    return {}


def save(cfg: dict) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2) + "\n")


def kraken_model() -> Path:
    return HOME / "models" / "kraken" / KRAKEN_FILE


def swe19_files(size: str, quant: str) -> tuple[Path, Path]:
    m = SWE19[size]
    d = HOME / "models" / m["stem"]
    return d / f"{m['stem']}.{quant}.gguf", d / f"{m['stem']}.mmproj-f16.gguf"


def total_ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError):
        return 16.0


def default_quant() -> str:
    return "Q8_0" if total_ram_gb() > 24 else "Q4_K_M"
