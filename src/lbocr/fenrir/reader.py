"""Read one page: three views of it combined, or a single view with `fast`."""

from __future__ import annotations

from PIL import Image
from rapidfuzz.distance import Levenshtein

from . import geometry, language, marks
from .ask import RULE, TITLE
from .text import (
    clean,
    differences,
    fill,
    heading,
    inline,
    join,
    merge,
    restore,
    round_s,
    short_heading,
    spacing,
    tidy,
)

LANCZOS = Image.Resampling.LANCZOS
FEW = 2  # characters
SLACK = 0.04  # of the text, around each place where the readings differ


class PageFailed(ValueError):
    """The model did not produce a usable transcription of the page."""


def _whole(model, im, size, rule="", draft=""):
    """The full page in one go, or in two halves when that does not end normally."""
    text, ok = model.read(im, size, rule=rule, draft=draft)
    if ok:
        return text, True
    parts = [model.read(crop, size, rule=rule, draft=draft) for crop in geometry.divide(im)]
    return "\n".join(t for t, _ in parts), all(ok for _, ok in parts)


def _bands(model, im, size, draft):
    """Two overlapping, enlarged bands, or the full page when they cannot be joined."""
    parts = []
    for crop in geometry.halves(im):
        scale = min(1.6, size / max(crop.size))
        if scale > 1:
            crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), LANCZOS)
        parts.append(model.read(crop, size, draft=draft))
    if all(ok for _, ok in parts):
        joined = join(*(t for t, _ in parts))
        if joined:
            return joined, True
    return _whole(model, im, size, draft=draft)


def _close(model, paper, whole, halves):
    """The page in magnified strips, or enhanced bands when a strip fails or the text differs too much.

    The third reading matters most where the first two differ. When they hardly do, it covers only those places and
    is taken to be as the others elsewhere. With more differences that would cost some accuracy: even where the first
    two agree, the third helps the letter checks. And a missing note in the margin may be anywhere on the page.
    """
    places = differences(clean(tidy(whole)), clean(tidy(halves)))
    narrow = len(places) <= FEW
    texts, ok = [], True
    for tile in geometry.bands(paper, places, SLACK) if narrow else geometry.quarters(paper):
        text, ok = model.read(tile, 2048, 640, draft=whole)
        texts.append(text)
        if not ok:
            break
    text = "\n".join(texts)
    if narrow and ok:
        text = fill(clean(tidy(whole)), clean(text))
    if not ok or Levenshtein.normalized_distance(whole, text) > 0.20:
        text, _ = _bands(model, geometry.enhance(paper), 1600, whole)
    return text


def views(model, im, draft=""):
    paper = geometry.isolate(im)
    whole, _ = _whole(model, paper, 2048, RULE, draft)
    halves, ok = _bands(model, paper, 1600, whole)
    if not ok:
        raise PageFailed("no reading of the page ended normally")
    return [halves, whole, _close(model, paper, whole, halves)]


def settle(im, readings, losses):
    """Combine the readings and check doubtful letters against the scan and the context."""
    printed = merge(readings)
    # The checks know one s, and judge words best that way too. The ſ of the readings goes back in at the end.
    draft = round_s(printed)
    sites = language.probe(draft, [round_s(r) for r in readings], losses)
    text = marks.check_type(im, marks.check_marks(im, draft, sites))
    text = language.prose(language.pairs(text, draft, sites), losses)
    return inline(spacing(restore(printed, text), readings))


def read_page(model, im, fast: bool = False, draft: str = "") -> tuple[str, str]:
    """The text, and a remark when something was skipped. A draft of the text only makes it faster."""
    im = im.convert("RGB")
    if fast:
        text, ok = _whole(model, geometry.isolate(im), 2048, RULE, draft)
        if not ok:
            raise PageFailed("the reading did not end normally")
        return text, ""
    readings = views(model, im, draft)
    try:
        text = settle(im, readings, model.losses)
    except ValueError as e:
        return merge(readings), f"letter checks skipped: {e}"
    if short_heading(text):
        paper = geometry.isolate(im)
        top, ok = model.read(paper.crop((0, 0, paper.width, round(0.19 * paper.height))), 1600, 256, TITLE)
        text = heading(text, top if ok else "")
    return text, ""
