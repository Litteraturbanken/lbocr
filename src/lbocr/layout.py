"""Kraken layout + recognition, and the Line/Word geometry the PDF writer uses.

All coordinates are pixels in the page image that was given to the engine.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    line: "Line"

    @property
    def y0(self) -> float:
        return self.line.y0

    @property
    def y1(self) -> float:
        return self.line.y1

    @property
    def baseline(self) -> float:
        return self.line.baseline_at((self.x0 + self.x1) / 2)


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    baseline_pts: list[tuple[float, float]]
    # Per character: left and right edge (from Kraken's character positions).
    lefts: list[float] = field(default_factory=list)
    rights: list[float] = field(default_factory=list)

    @property
    def ascent(self) -> float:
        """Distance from the top of the line to its baseline (median along the line)."""
        if not self.baseline_pts:
            return 0.78 * (self.y1 - self.y0)
        ys = sorted(y for _, y in self.baseline_pts)
        return ys[len(ys) // 2] - self.y0

    def baseline_at(self, x: float) -> float:
        pts = self.baseline_pts
        if not pts:
            return self.y0 + 0.78 * (self.y1 - self.y0)
        if x <= pts[0][0]:
            return pts[0][1]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            if xa <= x <= xb:
                return ya if xb == xa else ya + (yb - ya) * (x - xa) / (xb - xa)
        return pts[-1][1]

    def words(self) -> list[Word]:
        out, start = [], None
        for i, ch in enumerate(self.text + " "):
            if ch.isspace():
                if start is not None:
                    out.append(Word(self.text[start:i], self.lefts[start], self.rights[i - 1], self))
                    start = None
            elif start is None:
                start = i
        return out


def load_lines(path: Path) -> list[Line]:
    return [from_dict(d) for d in json.loads(path.read_text(encoding="utf-8"))]


def from_dict(d: dict) -> Line:
    return Line(**{**d, "baseline_pts": [tuple(p) for p in d["baseline_pts"]]})


def save_lines(path: Path, lines: list[Line]) -> None:
    part = path.with_name(f".{path.name}.{os.getpid()}")
    part.write_text(json.dumps([asdict(line) for line in lines], ensure_ascii=False), encoding="utf-8")
    part.replace(path)


def _free_gpu_memory() -> None:
    """PyTorch keeps the graphics memory of every page size it has seen: tens of GB in a long book."""
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _line_from_record(rec) -> Line | None:
    text = rec.prediction
    if not text.strip():
        return None
    poly = rec.boundary or []
    base = [tuple(map(float, p)) for p in (rec.baseline or [])]
    xs = [p[0] for p in poly] or [p[0] for p in base]
    ys = [p[1] for p in poly] or [p[1] for p in base]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    # Kraken gives each character a position (a degenerate polygon at the CTC peak; spaces span
    # a short range). Character edges are the midpoints between neighbouring positions.
    centers = []
    for cut in rec.cuts:
        cx = [p[0] for p in cut]
        centers.append((min(cx) + max(cx)) / 2)
    if len(centers) != len(text):
        n = len(text)
        centers = [x0 + (x1 - x0) * (i + 0.5) / n for i in range(n)]
    lefts, rights = [], []
    for i, c in enumerate(centers):
        lefts.append(x0 if i == 0 else (centers[i - 1] + c) / 2)
        rights.append(x1 if i == len(centers) - 1 else (c + centers[i + 1]) / 2)
    return Line(text, x0, y0, x1, y1, sorted(base), lefts, rights)


class Kraken:
    """Baseline segmentation (Kraken's default model) + the Swedish fraktur recognition model."""

    def __init__(self, model_path: Path):
        warnings.filterwarnings("ignore")
        logging.getLogger("kraken").setLevel(logging.ERROR)
        from kraken.tasks import RecognitionTaskModel, SegmentationTaskModel
        from kraken.configs import RecognitionInferenceConfig, SegmentationInferenceConfig

        self.seg_model = SegmentationTaskModel.load_model()
        self.rec_model = RecognitionTaskModel.load_model(str(model_path))
        self.seg_cfg = SegmentationInferenceConfig()
        # Kraken's worker processes each load PyTorch once more (0.6 GB in all) and make it no faster.
        self.rec_cfg = RecognitionInferenceConfig(num_line_workers=0)

    def lines(self, im) -> list[Line]:
        try:
            seg = self.seg_model.predict(im, self.seg_cfg)
            _free_gpu_memory()
            if not seg.lines:
                return []
            records = self.rec_model.predict(im, seg, self.rec_cfg)
            return [line for line in map(_line_from_record, records) if line]
        finally:
            _free_gpu_memory()
