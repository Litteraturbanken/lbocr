"""Package the Alfred workflow maintained in the source checkout."""

from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path


def build(out: Path | None = None, source: Path | None = None) -> Path:
    source = source or Path.cwd() / "alfred"
    out = out or Path.cwd() / "lbocr.alfredworkflow"
    if not (source / "info.plist").is_file():
        raise FileNotFoundError(f"Alfred workflow not found at {source}; run from the project directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, suffix=".alfredworkflow.tmp", delete=False) as file:
            temporary = Path(file.name)
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for root, dirs, files in os.walk(source, followlinks=False):
                dirs[:] = sorted(d for d in dirs if d not in {"__pycache__", ".git"})
                for directory in dirs:
                    path = Path(root) / directory
                    if path.is_symlink():
                        raise ValueError(f"Workflow contains a symbolic link: {path}")
                for name in sorted(files):
                    path = Path(root) / name
                    if name in {"prefs.plist", ".DS_Store"} or name.endswith(".pyc"):
                        continue
                    if path.is_symlink():
                        raise ValueError(f"Workflow contains a symbolic link: {path}")
                    archive.write(path, path.relative_to(source))
        os.replace(temporary, out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return out
