"""Crops of a page image: without the facing page, and in overlapping or magnified bands."""

from __future__ import annotations

import itertools

import numpy as np
from PIL import Image, ImageFilter


def ink_mask(im):
    gray = im.convert("L").resize((768, 1000))
    x = np.asarray(gray, dtype=np.float32)
    bg = np.asarray(gray.filter(ImageFilter.GaussianBlur(5)), dtype=np.float32)
    return (bg - x > 32) & (x < 165)


def _margin(mask) -> int:
    """Column of a nearly ink-free gutter near the left edge, with ink on both sides, or 0."""
    n = mask.shape[1]
    d = mask.mean(axis=0)
    cost = np.convolve(d, np.ones(9) / 9, mode="same")
    found = []
    for i in range(int(0.035 * n), int(0.26 * n)):
        if cost[i] > 0.008:
            continue
        if d[: i - 5].mean() < 0.015 or d[i + 5 : i + 95].mean() < 0.024:
            continue
        if not (d[i - 5 : i + 6] < 0.025).all():
            continue
        found.append((cost[i] + abs(i / n - 0.12) * 0.008, i))
    return min(found)[1] if found else 0


def isolate(im):
    """Cut off a sliver of the facing page."""
    mask = ink_mask(im)
    left, right = _margin(mask), _margin(mask[:, ::-1])
    return im.crop((round(im.width * left / 768), 0, round(im.width * (1 - right / 768)), im.height))


def divide(im):
    """Two halves, cut between lines near the middle."""
    density = ink_mask(im)[:, 65:-65].mean(axis=1)
    cost = np.convolve(density, np.ones(5) / 5, mode="same")
    line = min(range(345, 655), key=lambda i: cost[i] + 0.00004 * abs(i - 500))
    y = round(line * im.height / 1000)
    return [im.crop((0, 0, im.width, y)), im.crop((0, y, im.width, im.height))]


def halves(im):
    """Two bands that overlap, cut at the line gaps nearest to 44% and 56%."""
    density = ink_mask(im)[:, 50:-50].mean(axis=1)
    cost = np.convolve(density, np.ones(4) / 4, mode="same")

    def gap(y):
        i = min(range(y - 35, y + 36), key=lambda j: cost[j] + 0.00012 * abs(j - y))
        return round(i * im.height / 1000)

    return im.crop((0, 0, im.width, gap(560))), im.crop((0, gap(440), im.width, im.height))


def _gap(cost, y: int, reach: int) -> int:
    """The row with the least ink near row `y`."""
    near = range(max(0, y - reach), min(len(cost), y + reach + 1))
    return min(near, key=lambda j: cost[j] + 0.00008 * abs(j - y))


def _magnified(paper, cuts):
    for top, bottom in itertools.pairwise(round(y * paper.height / 1000) for y in cuts):
        crop = paper.crop((0, top, paper.width, bottom))
        scale = min(2.2, 2048 / max(crop.width, crop.height))
        size = max(1, round(scale * crop.width)), max(1, round(scale * crop.height))
        yield crop.resize(size, Image.Resampling.LANCZOS)


def _density(paper):
    density = ink_mask(paper)[:, 50:-50].mean(axis=1)
    return density, np.convolve(density, np.ones(4) / 4, mode="same")


def quarters(paper):
    """Four magnified bands, cut between lines."""
    _, cost = _density(paper)
    yield from _magnified(paper, [0, *(_gap(cost, y, 43) for y in (250, 500, 750)), 1000])


def bands(paper, places, slack: float):
    """Magnified bands around some places in the text, cut between lines, or nothing without places.

    A place is the share of the text before it. The share of the ink above a line is about the same.
    """
    density, cost = _density(paper)
    ink = np.cumsum(density) / max(density.sum(), 1e-9)

    def cut(share):
        if not 0 < share < 1:
            return 0 if share <= 0 else 1000
        return _gap(cost, int(np.searchsorted(ink, share)), 12)

    spans = []
    for p in sorted(places):
        top, bottom = cut(p - slack), cut(p + slack)
        if spans and top - spans[-1][1] < 30:  # a narrow gap costs less to read than another picture
            spans[-1][1] = max(bottom, spans[-1][1])
        else:
            spans.append([top, bottom])
    for top, bottom in spans:
        n = max(1, round((bottom - top) / 250))  # the lines should stay as large as in a quarter of the page
        inner = (_gap(cost, round(top + (bottom - top) * k / n), 43) for k in range(1, n))
        yield from _magnified(paper, [top, *inner, bottom])


def enhance(im):
    """Even out the paper and sharpen slightly."""
    x = im.convert("L")
    gray = np.asarray(x, dtype=np.float32)
    bg = np.asarray(x.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(9)), dtype=np.float32)
    ratio = gray / np.maximum(bg, 80)
    adjusted = np.clip((ratio - 0.08) * 277, 0, 255).astype(np.uint8)
    sharp = ImageFilter.UnsharpMask(radius=1, percent=60, threshold=5)
    return Image.fromarray(adjusted).filter(sharp).convert("RGB")
