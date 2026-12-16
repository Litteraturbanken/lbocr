"""Render PDF pages, strip their old text layer and write a new one (plus an optional proof PDF)."""

from __future__ import annotations

import pymupdf
from PIL import Image

from .layout import Word

FONT_NAME = "lbocrnoto"
_font = None


def font() -> pymupdf.Font:
    # Noto Sans covers ſ, ꝛ, ß, combining superscript e (U+0364) and the rest of Latin Extended.
    global _font
    if _font is None:
        _font = pymupdf.Font("notos")
    return _font


def page_dpi(page: pymupdf.Page, lo: int = 200, hi: int = 400) -> int:
    """Resolution of the largest image on the page, clamped to what Kraken handles well."""
    best = None
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.width <= 1 or r.height <= 1:
            continue
        dpi = (info["width"] / (r.width / 72) + info["height"] / (r.height / 72)) / 2
        if best is None or r.get_area() > best[0]:
            best = (r.get_area(), dpi)
    dpi = best[1] if best else 300
    return int(min(max(dpi, lo), hi))


def render(page: pymupdf.Page, dpi: int) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def prepare(page: pymupdf.Page) -> None:
    """Make the page unrotated and remove every existing text object, keeping images and graphics."""
    if page.rotation:
        page.remove_rotation()
    if page.get_text("text").strip():
        page.add_redact_annot(page.rect, fill=False)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                              graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                              text=pymupdf.PDF_REDACT_TEXT_REMOVE)


def put_words(page: pymupdf.Page, words: list[Word], img_size: tuple[int, int], visible: bool) -> None:
    """Write words at their image positions: invisible (render mode 3) or as black proof text."""
    if not words:
        return
    f = font()
    page.insert_font(fontname=FONT_NAME, fontbuffer=f.buffer)
    sx = page.rect.width / img_size[0]
    sy = page.rect.height / img_size[1]
    asc = f.ascender or 1.0
    # Kraken sometimes splits a printed line into pieces whose boxes differ in height; keep
    # every line's type size near the page's typical size.
    ascents = sorted({id(w.line): w.line.ascent for w in words}.values())
    med = ascents[len(ascents) // 2]
    for i, w in enumerate(words):
        base = w.baseline * sy
        line_h = (w.y1 - w.y0) * sy
        fs = min(max(w.line.ascent, 0.85 * med), 1.2 * med) * sy / asc
        fs = min(fs, 1.2 * line_h, 200)
        if fs < 1:
            continue
        x0, x1 = w.x0 * sx, w.x1 * sx
        nxt = words[i + 1] if i + 1 < len(words) else None
        text = w.text + (" " if nxt is not None and nxt.line is w.line else "")
        tl = f.text_length(w.text, fontsize=fs)
        if tl <= 0:
            continue
        hs = min(max((x1 - x0) / tl, 0.1), 10)
        if visible:
            hs = min(hs, 1.0)  # proof: squeeze words that would overrun, never stretch them
        page.insert_text((x0, base), text, fontsize=fs, fontname=FONT_NAME,
                         render_mode=0 if visible else 3, color=(0, 0, 0),
                         morph=(pymupdf.Point(x0, base), pymupdf.Matrix(hs, 1)))
