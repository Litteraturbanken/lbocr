"""Paths, model registry and the small JSON config written by `lbocr setup`."""

from __future__ import annotations

import json
import os
from pathlib import Path

HOME = Path(os.environ.get("LBOCR_HOME", "~/Library/Application Support/lbocr")).expanduser()
ENGINES = ("fenrir", "fraktur", "swe19")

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

# Fenrir: Swe19centOCR-8B in 4 bits for MLX, with our own adapter. Setup accepts only these exact files.
FENRIR_VERSION = "1"
FENRIR_REPO = "litteraturbanken/fenrir-ocr"
FENRIR_REVISION = "13f35b4bbd292ffbe3dc37bd997555aee69c8b8f"
FENRIR_FILES = {  # SHA-256
    "adapter.safetensors":
        "c018de201bdd226559a3d2dffc65df2fd21539522e654c2e8985832acc59be3d",
    "base/added_tokens.json":
        "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680",
    "base/chat_template.jinja":
        "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    "base/config.json":
        "f7c93d2d069d4840a4a3a45247664600f69e437061767da6a0808542d57943a8",
    "base/generation_config.json":
        "4d9818c3d27895c0058828a5f68bc7a4de80c3ae1bcdac90936ce24178063f59",
    "base/model-00001-of-00002.safetensors":
        "d08a4524999aaa02a26fd14376228f41549095e02a2c7a090829835b762c5537",
    "base/model-00002-of-00002.safetensors":
        "8bc1c14f68350e3411dd3598ad9ecc179a56dab62ffb6758a48ccec7fa68190d",
    "base/model.safetensors.index.json":
        "de9cc6098a689947e8717e61e5930f9ee18af87862b06cb5946477363d95a515",
    "base/preprocessor_config.json":
        "93585062a80db5e8ca038efc7726a3e6411d9db948472d81d63c6303993be8c5",
    "base/processor_config.json":
        "b31626a4a5e6e465416e7c8736563ba16c487662f9db4bf378a931a404001f65",
    "base/special_tokens_map.json":
        "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd",
    "base/tokenizer.json":
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "base/tokenizer_config.json":
        "15d9c5ecb9cfd3c63e5be36629d00b7e21f32ce7c54037fc7fdb02033bca1d13",
    "base/video_preprocessor_config.json":
        "59c5c9eb52182eb14c06ffb10ca9effd29adce5f238a95de23ca14a38dbd2cb1",
    "base/vocab.json":
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
# Its own environment: mlx-vlm and Kraken need different versions of safetensors.
FENRIR_PACKAGES = ["mlx==0.33.0", "mlx-vlm==0.8.5", "transformers==5.27.1", "numpy==2.5.5",
                 "opencv-python==5.1.0.95", "pillow==13.0.0", "rapidfuzz==3.14.7"]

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


def fenrir_home() -> Path:
    return HOME / "models" / f"fenrir-{FENRIR_REVISION[:8]}"


def default_engine() -> str:
    """Fenrir reads best, so it is the default wherever setup has installed it."""
    return "fenrir" if (load().get("fenrir") or {}).get("revision") == FENRIR_REVISION else "fraktur"


def total_ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    except (ValueError, OSError):
        return 16.0


def default_quant() -> str:
    return "Q8_0" if total_ram_gb() > 24 else "Q4_K_M"
