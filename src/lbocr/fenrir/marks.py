"""Check ä against å by looking at the scan: the ring or dots above the letter, and its neighbours."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .geometry import isolate


def width(c):
    if c in "ilIij!.,:;’'|":
        return 0.5
    if c in "mwMW":
        return 1.48
    if c.isupper():
        return 1.22
    if c == " ":
        return 0.68
    return 1.0


def bands(image, count):
    gray = ImageOps.grayscale(isolate(image))
    x = np.asarray(gray, dtype=float)
    bg = np.asarray(gray.filter(ImageFilter.GaussianBlur(12)), dtype=float)
    mask = np.minimum(bg - 26, 176) - x > 0
    h, w = mask.shape
    # Deskew the dominant text with the sharpest horizontal projection.
    small = cv2.resize(mask.astype(np.float32), (800, 1100))

    def score(theta):
        mat = cv2.getRotationMatrix2D((400, 550), theta * 1100 * w / (800 * h), 1)
        return cv2.warpAffine(small, mat, (800, 1100)).sum(1).std()

    theta = max(np.arange(-2, 2.1, 0.2), key=score)
    if abs(theta) > 0.1:
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), float(theta), 1)
        gray = Image.fromarray(
            cv2.warpAffine(np.asarray(gray), mat, (w, h), borderValue=255)
        )
        mask = cv2.warpAffine(mask.astype(np.uint8), mat, (w, h)).astype(bool)
    mask[:, : w // 80] = False
    mask[:, w - w // 80 :] = False
    scale = h / max(count, 12)
    kernel = np.hanning(max(5, round(0.56 * scale)))
    sm = np.convolve(mask.sum(1), kernel / kernel.sum(), "same")
    peaks = (
        np.flatnonzero(
            (sm[1:-1] >= sm[:-2])
            & (sm[1:-1] > sm[2:])
            & (sm[1:-1] > max(12, 0.065 * sm.max()))
        )
        + 1
    )
    chosen = []
    for p in sorted(peaks, key=lambda p: -sm[p]):
        if all(abs(p - q) > 0.52 * scale for q in chosen):
            chosen.append(p)
    chosen.sort()
    if len(chosen) < 4:
        return []
    pitch = np.median(np.diff(chosen))
    output = []
    for p in chosen:
        a = max(0, p - round(0.62 * pitch))
        z = min(h, p + round(0.54 * pitch))
        line = mask[a:z]
        mid = line[max(0, p - a - round(0.13 * pitch)) : p - a + round(0.13 * pitch)]
        cols = np.flatnonzero(mid.sum(0) >= max(2, 0.08 * pitch))
        if len(cols) < 8:
            continue
        chunks = np.split(cols, np.where(np.diff(cols) > pitch * 0.9)[0] + 1)
        good = [g for g in chunks if len(g) >= max(8, pitch * 0.2)]
        if not good:
            continue
        cols = np.concatenate(good)
        left, right = int(cols[0]), int(cols[-1] + 1)
        output.append((left, right, int(p), float(pitch), line, a, gray))
    return output


def match(lines, boxes):
    if not boxes or not lines:
        return []
    widths = np.array([sum(map(width, s)) for s in lines])
    actual = np.array([b[1] - b[0] for b in boxes])
    unit = np.percentile(actual, 75) / max(1, np.percentile(widths, 75))
    n, m = len(lines), len(boxes)
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0
    prev = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if i < n and dp[i, j] + 0.53 < dp[i + 1, j]:
                dp[i + 1, j] = dp[i, j] + 0.53
                prev[i + 1, j] = (i, j)
            if j < m and dp[i, j] + 0.53 < dp[i, j + 1]:
                dp[i, j + 1] = dp[i, j] + 0.53
                prev[i, j + 1] = (i, j)
            if i < n and j < m:
                err = abs(np.log((actual[j] + 4 * unit) / ((widths[i] + 4) * unit)))
                if dp[i, j] + err < dp[i + 1, j + 1]:
                    dp[i + 1, j + 1] = dp[i, j] + err
                    prev[i + 1, j + 1] = (i, j)
    pairs = []
    while n or m:
        i, j = prev[n, m]
        if i < n and j < m:
            pairs.append((i, j))
        n, m = i, j
    return pairs[::-1]


def align(line, left, right, s, unit):
    # Dynamic programming over word and letter boundaries in the ink profile.
    n = right - left
    density = line[:, left:right].sum(0).astype(float)
    smooth = np.convolve(density, np.ones(3) / 3, mode="same")
    cost = np.r_[np.clip(smooth / max(1, np.percentile(smooth, 80)), 0, 1.3), 0.0]
    sums = np.r_[0.0, np.cumsum(cost[:-1])]
    at = np.arange(n + 1)
    prev = np.full(n + 1, np.inf)
    prev[0] = 0
    links = []
    for c in s:
        want = unit * width(c)
        steps = np.arange(max(1, round(want * 0.4)), round(want * 1.9) + 1)
        src = at[None, :] - steps[:, None]
        valid = src >= 0
        src = np.maximum(0, src)
        grid = prev[src] + ((steps[:, None] - want) / max(1, 0.4 * unit)) ** 2
        if c == " ":
            grid += 13 * (sums[None, :] - sums[src]) / steps[:, None]
        else:
            grid += 2 * np.maximum(
                0, 0.15 - (sums[None, :] - sums[src]) / steps[:, None]
            )
        grid[~valid] = np.inf
        pick = np.argmin(grid, axis=0)
        links.append(steps[pick])
        prev = grid[pick, at] + 1.6 * cost
    if not np.isfinite(prev[n]):
        return None
    ptr = n
    edges = [right]
    for link in reversed(links):
        ptr -= link[ptr]
        edges.append(left + ptr)
    return edges[::-1]


def extract(image, text):
    lines = text.split("\n")
    starts = np.cumsum([0] + [len(s) + 1 for s in lines])
    boxes = bands(image, len(lines))
    for i, j in match(lines, boxes):
        s = lines[i]
        left, right, p, pitch, line, a, gray = boxes[j]
        unit = (right - left) / max(1, sum(map(width, s)))
        if not 0.18 * pitch < unit < 0.75 * pitch:
            continue
        if not any(c in "åäö" for c in s):
            continue
        edges = align(line, left, right, s, unit)
        if not edges:
            continue
        dark = np.asarray(gray)[a : a + len(line)] < 130
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            (line & dark).astype(np.uint8)
        )
        # A detached mark should be above body height and narrower than the vowel.
        dots = []
        for x, y, w, h, area in stats[1:].tolist():
            if not (
                0.045 * pitch < h < 0.29 * pitch
                and 0.04 * pitch < w < 0.37 * pitch
                and area > 0.002 * pitch * pitch
            ):
                continue
            if not 0.085 * pitch < p - (a + y + h / 2) < 0.54 * pitch:
                continue
            if not line[y + h : y + h + round(0.32 * pitch), x : x + w].any():
                continue
            dots.append((x, a + y, w, h))
        if not dots:
            continue
        for k, c in enumerate(s):
            if c not in "äåö":
                continue
            predicted = (edges[k] + edges[k + 1]) / 2
            near = sorted(dots, key=lambda b: abs(b[0] + b[2] / 2 - predicted))
            x, y, w, h = near[0]
            if abs(x + w / 2 - predicted) > 0.65 * unit:
                continue
            if len(near) > 1:
                u, v, b, d = near[1]
                if (
                    abs(u + b / 2 - x - w / 2) < 0.32 * pitch
                    and abs(v + d / 2 - y - h / 2) < 0.06 * pitch
                ):
                    w, h = max(x + w, u + b) - min(x, u), max(y + h, v + d) - min(y, v)
                    x, y = min(x, u), min(y, v)
            pad = round(pitch * 0.05)
            tile = gray.crop((x - pad, y - pad, x + w + pad, y + h + pad))
            yield int(starts[i] + k), c, (x, y, w, h), pitch, tile


def shape(tile, box, pitch):
    # Compare topology of the mark across three thresholds. The two
    # connected dots must be separated by a continuous background column.
    _, _, w, h = box
    pad = round(pitch * 0.05)
    if w < 5 or h < 4 or h < 0.05 * pitch:
        return None
    mark = tile.crop((pad, pad, pad + w, pad + h))
    values = np.asarray(mark.resize((24, 24), Image.Resampling.BILINEAR), dtype=float)
    lo, hi = np.percentile(values, [8, 92])
    if hi - lo < 55:
        return None
    signals = []
    for threshold in (0.4, 0.55, 0.7):
        ink = values < (lo + (hi - lo) * threshold)
        if (
            w >= 1.55 * h
            and ink[:, :9].mean() > 0.3
            and ink[:, 15:].mean() > 0.3
            and ink[:, 8:16].sum(0).min() < 2
        ):
            signals.append("dots")
            continue
        if not 0.78 <= w / h <= 1.55:
            continue
        _, _labels, stats, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8))
        if any(
            x > 0 and y > 0 and x + a < 24 and y + b < 24 and area >= 43
            for x, y, a, b, area in stats[1:].tolist()
        ):
            signals.append("ring")
        elif (
            ink[8:21, 16:].mean() < 0.35
            and ink[5:20, :8].mean() > 0.55
            and ink[:7, 6:17].mean() > 0.45
            and ink[-6:, 6:17].mean() > 0.4
        ):
            signals.append("open")
    if len(signals) >= 2 and len(set(signals)) == 1:
        return signals[0]
    return None


def evidence(image, text):
    rows = []
    for i, c, box, pitch, tile in extract(image, text):
        typ = shape(tile, box, pitch)
        if typ:
            rows.append((i, c, typ))
    return rows


def select(text, sites):
    """Take an alternative word when both contexts prefer it clearly and no other does."""
    last = 0
    pieces = []
    for site in sites:
        i, j = site["start"], site["end"]
        if text[i:j] != site["word"] or i < last:
            raise ValueError("span")
        options = [w for w in site["votes"] if min(s[w] for s in site["margins"]) >= 4]
        pieces.extend([text[last:i], options[0] if len(options) == 1 else text[i:j]])
        last = j
    return "".join(pieces) + text[last:]


def apply(text, sites, marks):
    cues = {i: kind for i, c, kind in marks if c in "äå" and text[i] == c}
    revised = []
    last = 0
    for site in sites:
        i, j = site["start"], site["end"]
        if i < last:
            raise ValueError("overlapping sites")
        revised.append(text[last:i])
        last = j
        word = text[i:j]
        # Never reverse an accepted change. Require a single definite
        # contrast in an unchanged word, skipping consecutive vowels.
        baseline = select(word, [{**site, "start": 0, "end": len(word)}])
        if baseline != word:
            revised.append(baseline)
            continue
        options = []
        for k, c in enumerate(word):
            kind = cues.get(i + k)
            if not kind or (c == "å") == (kind == "ring"):
                continue
            if (k and word[k - 1] in "äåö") or (
                k + 1 < len(word) and word[k + 1] in "äåö"
            ):
                continue
            alt = word[:k] + ("å" if c == "ä" else "ä") + word[k + 1 :]
            if alt not in site["votes"]:
                continue
            margin = min(p[alt] for p in site["margins"])
            if margin >= (-6 if site["votes"][alt] else -2):
                options.append(alt)
        revised.append(options[0] if len(options) == 1 else word)
    return "".join(revised) + text[last:]


def descriptor(box, pitch, tile):
    _, _, w, h = box
    if w < 4 or h < 4:
        return None
    size = max(w, h)
    pad = round(pitch * 0.05)
    x, y = pad - (size - w) // 2, pad - (size - h) // 2
    crop = tile.crop(
        (max(x, 0), max(y, 0), min(x + size, tile.width), min(y + size, tile.height))
    )
    square = Image.new("L", (size, size), 255)
    square.paste(crop, (max(0, -x), max(0, -y)))
    values = np.asarray(square.resize((16, 16), Image.Resampling.BILINEAR), dtype=float)
    lo, hi = np.percentile(values, [8, 92])
    if hi - lo < 55:
        return None
    ink = np.clip((hi - values) / (hi - lo), 0, 1)
    centered = ink.ravel() - ink.mean()
    return centered / max(np.linalg.norm(centered), 1e-6)


def support(samples):
    counts = Counter(b for _, _, b, _, _ in samples)
    items = []
    for i, c, box, pitch, tile in samples:
        if counts[box] != 1:
            continue
        v = descriptor(box, pitch, tile)
        if v is not None:
            items.append((i, c, box, v))
    for i, c, box, v in items:
        if c == "ö":
            continue
        near = sorted(
            (
                (float(v @ u), "ä" if other == "ö" else other)
                for j, other, b, u in items
                if b != box and abs(j - i) > 1
            ),
            reverse=True,
        )
        if len(near) >= 3:
            yield i, near


def distinct(current, near):
    # Require two examples of each shape for a meaningful contrast.
    same = [v for v, c in near if c == current]
    opposite = [v for v, c in near if c != current]
    return (
        len(same) >= 2
        and len(opposite) >= 2
        and opposite[1] >= 0.7
        and opposite[1] - same[0] >= 0.15
    )


def check_marks(im, text, sites):
    """Settle ä or å by the shape of the mark above the letter."""
    samples = list(extract(im, text))
    marks = [
        (i, c, kind) for i, c, b, p, tile in samples if (kind := shape(tile, b, p))
    ]
    # A two-dot umlaut can split into two separate candidate components.
    if any(t == "dots" for _, _, t in marks):
        return apply(text, sites, marks)
    hints = {i for i, near in support(samples) if distinct(text[i], near)}
    result = []
    last = 0
    for site in sites:
        i, j = site["start"], site["end"]
        word = text[i:j]
        cues = [(k - i, c, t) for k, c, t in marks if i <= k < j]
        value = apply(word, [{**site, "start": 0, "end": j - i}], cues)
        result.append(text[last:i])
        last = j
        alternatives = []
        if word == value:
            for k in range(i, j):
                if k not in hints:
                    continue
                other = "ä" if text[k] == "å" else "å"
                alt = text[i:k] + other + text[k + 1 : j]
                if alt in site["votes"] and min(m[alt] for m in site["margins"]) >= -3:
                    alternatives.append(alt)
        result.append(alternatives[0] if len(alternatives) == 1 else value)
    return "".join(result) + text[last:]


def letters(image, text):
    lines = text.split("\n")
    starts = np.cumsum([0] + [len(s) + 1 for s in lines])
    boxes = bands(image, len(lines))
    for i, j in match(lines, boxes):
        s = lines[i]
        if not any(c in "äå" for c in s):
            continue
        left, right, p, pitch, line, _a, gray = boxes[j]
        unit = (right - left) / max(1, sum(map(width, s)))
        if not 0.18 * pitch < unit < 0.75 * pitch:
            continue
        edges = align(line, left, right, s, unit)
        if not edges:
            continue
        for k, c in enumerate(s):
            if c not in "äå":
                continue
            if not 0.38 * unit <= edges[k + 1] - edges[k] <= 1.65 * unit:
                continue
            x = (edges[k + 1] + edges[k]) / 2
            tile = gray.crop(
                (
                    round(x - 0.36 * pitch),
                    round(p - 0.62 * pitch),
                    round(x + 0.36 * pitch),
                    round(p + 0.52 * pitch),
                )
            )
            patch = cv2.resize(
                np.asarray(tile), (48, 76), interpolation=cv2.INTER_LINEAR
            )
            yield int(starts[i] + k), c, patch


def votes(image, text):
    samples = list(letters(image, text))
    for i, c, tile in samples:
        model = tile[10:43, 13:35]
        if model.std() < 30:
            continue
        near = []
        for j, d, other in samples:
            if abs(i - j) <= 2:
                continue
            value = cv2.matchTemplate(other[2:51, 7:41], model, cv2.TM_CCOEFF_NORMED)
            near.append((float(value.max()), d))
        own = sorted((v for v, d in near if c == d), reverse=True)
        other = sorted((v for v, d in near if c != d), reverse=True)
        if len(own) >= 3 and len(other) >= 3:
            yield i, c, "äå".replace(c, ""), own[:3], other[:3]


def choose(text, marks, matches):
    if any(kind == "dots" for i, c, kind in marks):
        return text
    current = list(text)
    for i, c, d, own, other in matches:
        if c not in "äå" or d not in "äå" or c == d:
            continue
        if text[i] != c or len(own) < 3 or len(other) < 3:
            raise ValueError("invalid match")
        if other[1] >= 0.83 and other[1] - own[0] >= 0.05:
            current[i] = d
    return "".join(current)


def check_type(im, text):
    """Settle ä or å by comparing the letter with others printed on the same page."""
    if not all(text.count(c) >= 3 for c in "äå"):
        return text
    return choose(text, evidence(im, text), votes(im, text))
