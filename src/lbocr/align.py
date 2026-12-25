"""Place text that has no coordinates (from a vision-language model) on Kraken's lines.

The VLM transcription is aligned character by character against Kraken's own reading of the
page (which carries a position for every character). Each VLM word then takes the position of
the Kraken characters it aligned with. Kraken's reading only needs to be roughly right for this
to work: on roman type its character error rate is a few percent, which is plenty.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .layout import Line, Word

_FOLD = {"ſ": "s", "ꝛ": "r", "ß": "s", "w": "v", "æ": "a", "ø": "o",
         "=": "-", "⸗": "-", "—": "-", "–": "-", "¬": "-"}


def _key(ch: str) -> str:
    if ch.isspace():
        return " "
    c = ch.lower()
    c = _FOLD.get(c, c)
    d = unicodedata.normalize("NFD", c)
    return d[0] if d and not unicodedata.combining(d[0]) else c


def clean_vlm_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text.strip())
    return text


def _match(text: str, lines: list[Line]) -> list[tuple[int, int] | None]:
    """For each character of the transcription, the Kraken character it corresponds to: (line, index)."""
    # Line breaks are kept as their own symbol on both sides, so the alignment lines them up.
    kkey, kmeta = [], []
    for li, line in enumerate(lines):
        for ci, ch in enumerate(line.text):
            kkey.append(_key(ch))
            kmeta.append((li, ci))
        kkey.append("\n")
        kmeta.append(None)
    vkey = ["\n" if ch == "\n" else _key(ch) for ch in text]

    vmap: list[tuple[int, int] | None] = [None] * len(text)
    for op in Levenshtein.opcodes(kkey, vkey):
        if op.tag in ("equal", "replace"):
            for d in range(min(op.src_end - op.src_start, op.dest_end - op.dest_start)):
                vmap[op.dest_start + d] = kmeta[op.src_start + d]
    return vmap


def _reordered(text: str, lines: list[Line], vmap: list[tuple[int, int] | None]) -> None:
    """Match the Kraken lines that stand elsewhere in the transcription, such as page numbers and notes."""
    def same(j: int) -> bool:
        m = vmap[j]
        return m is not None and _key(text[j]) == _key(lines[m[0]].text[m[1]])

    free = [_key(ch) if ch != "\n" else "\n" for ch in text]
    used = Counter()
    for w in re.finditer(r"\S+", text):
        hits = [j for j in range(*w.span()) if same(j)]
        if len(hits) * 2 >= len(w.group()):
            used.update(vmap[j][0] for j in hits)
            free[w.start() : w.end()] = "\0" * len(w.group())
    rest = [li for li, ln in enumerate(lines) if used[li] * 2 < len(ln.text.replace(" ", ""))]
    for li in sorted(rest, key=lambda li: -len(lines[li].text)):
        key = "".join(map(_key, lines[li].text))
        found = fuzz.partial_ratio_alignment(key, "".join(free), score_cutoff=80)
        if not found or found.dest_end - found.dest_start < len(key.strip()):
            continue
        a, z = found.dest_start, found.dest_end
        part = "".join(free[a:z])
        if len(key) < 5 and not re.search(rf"(?<!\S){re.escape(key.strip())}(?!\S)", "".join(free[max(0, a - 1) : z + 1])):
            continue  # a few letters are found anywhere: ask for the whole word
        for j in range(a, z):
            if free[j] != "\0":
                vmap[j] = None
        for op in Levenshtein.opcodes(key, part):
            if op.tag in ("equal", "replace"):
                for d in range(min(op.src_end - op.src_start, op.dest_end - op.dest_start)):
                    if free[op.dest_start + a + d] != "\0":
                        vmap[op.dest_start + a + d] = (li, op.src_start + d)
        free[a:z] = "\0" * (z - a)


def _runs(marks) -> list[tuple[int, int]]:
    """Where a row of yes and no says yes: (start, end)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(marks, dtype=np.int8), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _ink(gray, x0: float, y0: float, x1: float, y1: float):
    """The dark pixels of a part of the page, and its corner."""
    x, y = max(0, round(x0)), max(0, round(y0))
    part = gray[y : max(y, round(y1)), x : max(x, round(x1))]
    return (part < 0.65 * np.percentile(part, 80) if part.size else part.astype(bool)), x, y


def _places(texts: list[str], gray, x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]] | None:
    """Left and right edges of words that Kraken did not find, from the ink in the part of the page they are in."""
    if gray is None:
        return None
    ink, left, _ = _ink(gray, x0, y0, x1, y1)
    runs = _runs(ink.sum(axis=0) >= max(2, 0.04 * len(ink))) if ink.size else []
    size = 0.45 * len(ink) * sum(map(len, texts))  # roughly, for ordinary letters of this height
    if not runs or not 0.3 * size <= runs[-1][1] - runs[0][0] <= 5 * size:
        return None
    start, end = left + runs[0][0], left + runs[-1][1]
    unit = (end - start) / (sum(map(len, texts)) + len(texts) - 1)
    gaps = sorted(range(len(runs) - 1), key=lambda k: runs[k][1] - runs[k + 1][0])[: len(texts) - 1]
    cuts = [-1, *sorted(gaps), len(runs) - 1]
    spots = [(left + runs[a + 1][0], left + runs[z][1]) for a, z in zip(cuts, cuts[1:])]
    if len(spots) == len(texts) and all(0.5 <= (b - a) / (unit * len(t)) <= 2 for t, (a, b) in zip(texts, spots)):
        return spots
    spots, x = [], start  # the widest gaps are not those between the words
    for text in texts:
        spots.append((x, x + unit * len(text)))
        x = spots[-1][1] + unit
    return spots


def _between(rows: list[str], above: Line | None, below: Line | None, lines: list[Line], gray) -> list[list[Word]] | None:
    """Rows of text that Kraken did not find, in the space between two of its lines: on the ink, or else spread."""
    heights = sorted(ln.y1 - ln.y0 for ln in lines)
    height = heights[len(heights) // 2]
    top = above.y1 if above else below.y0 - 1.5 * height * len(rows)
    bottom = below.y0 if below else above.y1 + 1.5 * height * len(rows)
    each = (bottom - top) / len(rows)
    if each < 0.6 * height:
        return None  # no room: they stand beside the others
    left, right = min(ln.x0 for ln in lines), max(ln.x1 for ln in lines)
    tall = min(each, 1.5 * height)
    bands = [(top + (n + 0.5) * each - tall / 2, top + (n + 0.5) * each + tall / 2) for n in range(len(rows))]
    if gray is not None:
        ink, _, y = _ink(gray, left, top, right, bottom)
        found: list[list[int]] = []
        for a, z in _runs(ink.mean(axis=1) >= 0.01) if ink.size else []:
            if found and a - found[-1][1] < 0.15 * height:  # the dots over ä and ö
                found[-1][1] = z
            else:
                found.append([a, z])
        found = [f for f in found if f[1] - f[0] >= 0.3 * height]  # neither rules nor dirt
        if len(found) >= len(rows):
            keep = sorted(sorted(range(len(found)), key=lambda k: found[k][0] - found[k][1])[: len(rows)])
            bands = [(y + found[k][0], y + found[k][1]) for k in keep]
    out = []
    for row, (y0, y1) in zip(rows, bands):
        texts, margin = row.split(), 0.1 * (right - left)
        spots = _places(texts, gray, left - margin, y0, right + margin, y1)
        if not spots:
            wide = min(right - left, 0.45 * (y1 - y0) * len(row))
            x, cw = (left + right - wide) / 2, wide / len(row)
            spots = [(x + m.start() * cw, x + m.end() * cw) for m in re.finditer(r"\S+", row)]
        line = Line(row, spots[0][0], y0, spots[-1][1], y1, [])
        out.append([Word(text, x0, x1, line) for text, (x0, x1) in zip(texts, spots)])
    return out


def align(vlm_text: str, lines: list[Line], im=None) -> list[Word]:
    """The words of a text with their places. The image `im` helps where Kraken found nothing."""
    vlm_text = clean_vlm_text(vlm_text)
    if not lines or not vlm_text.strip():
        return []
    gray = None if im is None else np.asarray(im.convert("L"))
    vmap = _match(vlm_text, lines)
    _reordered(vlm_text, lines, vmap)

    # Typical character width on the page (a single line's estimate is unreliable when Kraken
    # misread it, e.g. next to a decorated initial).
    widths = sorted((ln.x1 - ln.x0) / len(ln.text) for ln in lines if len(ln.text) >= 8) or \
        sorted((ln.x1 - ln.x0) / max(len(ln.text), 1) for ln in lines)
    cw = widths[len(widths) // 2]

    words: list[Word | None] = []
    items: list[tuple[str, int]] = []  # (text, VLM line number)
    for m in re.finditer(r"\S+", vlm_text):
        text = m.group()
        items.append((text, vlm_text.count("\n", 0, m.start())))
        hits = [vmap[j] for j in range(m.start(), m.end()) if vmap[j] is not None]
        word = None
        if len(hits) * 2 >= len(text):
            li = Counter(h[0] for h in hits).most_common(1)[0][0]
            line = lines[li]
            cis = [h[1] for h in hits if h[0] == li]
            x0, x1 = min(line.lefts[c] for c in cis), max(line.rights[c] for c in cis)
            expected = cw * len(text)
            if 0.35 * expected <= x1 - x0 <= 3 * expected:
                word = Word(text, x0, x1, line)
        words.append(word)

    # Whole rows without a position: Kraken overlooks large titles, for example.
    rows: dict[int, list[int]] = {}
    for i, (_, n) in enumerate(items):
        rows.setdefault(n, []).append(i)
    numbers = sorted(rows)
    lost = [all(words[i] is None for i in rows[n]) for n in numbers]
    k = 0
    while k < len(numbers):
        z = k
        while z < len(numbers) and lost[z]:
            z += 1
        if z > k:
            first, last = rows[numbers[k]][0], rows[numbers[z - 1]][-1]
            above = words[first - 1].line if first and words[first - 1] else None
            below = next((w.line for w in words[last + 1 :] if w), None)
            texts = [" ".join(items[i][0] for i in rows[n]) for n in numbers[k:z]]
            if (above or below) and (placed := _between(texts, above, below, lines, gray)):
                words[first : last + 1] = [w for row in placed for w in row]
        k = z + 1

    # Other words without a trustworthy position (Kraken misread or missed them) share the space next to
    # their neighbours in the row, or stand beside the row before or after.
    left, right = min(ln.x0 for ln in lines), max(ln.x1 for ln in lines)
    i = 0
    while i < len(words):
        if words[i] is not None:
            i += 1
            continue
        z = i
        while z < len(words) and words[z] is None and items[z][1] == items[i][1]:
            z += 1
        prev = words[i - 1] if i and items[i - 1][1] == items[i][1] else None
        nxt = words[z] if z < len(words) and items[z][1] == items[i][1] else None
        if not prev and not nxt:
            prev = words[i - 1] if i else None
            nxt = None if prev else next((w for w in words[z:] if w), None)
        texts = [items[k][0] for k in range(i, z)]
        need = cw * (sum(map(len, texts)) + len(texts) + 1)  # with a space around each word
        if prev and nxt and prev.line is nxt.line and nxt.x0 > prev.x1:
            x0, x1 = prev.x1, nxt.x0
        elif prev:
            x0, x1 = prev.x1, prev.x1 + need
            x1 = right if x1 > right >= x0 + 0.4 * need else x1
        elif nxt:
            x0, x1 = nxt.x0 - need, nxt.x0
            x0 = left if x0 < left <= x1 - 0.4 * need else x0
        else:
            break  # no word on the page has a position
        line = (prev or nxt).line
        spots = None
        if (prev or nxt) and items[i][1] in (items[i - 1][1] if i else -1, items[z][1] if z < len(items) else -1):
            free = (prev.x1 if prev else left, nxt.x0 if nxt and nxt.line is line else right)
            spots = _places(texts, gray, free[0], line.y0, free[1], line.y1)
        if not spots:
            unit, x, spots = (x1 - x0) / (need / cw), x0, []
            for text in texts:
                x += unit
                spots.append((x, x + unit * len(text)))
                x = spots[-1][1]
        words[i:z] = [Word(text, a, b, line) for text, (a, b) in zip(texts, spots)]
        i = z
    return [w for w in words if w is not None]


def fallback_lines(text: str, width: float, height: float) -> list[Word]:
    """No lines detected: stack the transcription evenly down the page."""
    rows = [r for r in clean_vlm_text(text).splitlines() if r.strip()]
    out = []
    if not rows:
        return out
    top, bottom, left, right = 0.08 * height, 0.92 * height, 0.08 * width, 0.92 * width
    h = (bottom - top) / len(rows)
    for i, row in enumerate(rows):
        y0 = top + i * h
        line = Line(row, left, y0, right, y0 + h * 0.9, [])
        cw = (right - left) / max(len(row), 1)
        for m in re.finditer(r"\S+", row):
            out.append(Word(m.group(), left + m.start() * cw, left + m.end() * cw, line))
    return out


def long_s(text: str, lines: list[Line]) -> str:
    """Write ſ where the page has it. Swe19 and Fenrir write s for both letters, but Kraken tells them apart.

    Where Kraken did not see the letter, a page that uses ſ gets it everywhere except at the end of a word.
    """
    text = clean_vlm_text(text)
    chars = list(text)
    seen = {i: lines[m[0]].text[m[1]] for i, m in enumerate(_match(text, lines)) if m and text[i] == "s"}
    inside = {i for i, ch in enumerate(text) if ch == "s" and text[i + 1 : i + 2].isalpha()}
    known = [seen[i] for i in inside if seen.get(i) in ("s", "ſ")]
    used = known.count("ſ") * 2 > len(known)
    for i, ch in enumerate(text):
        # On such a page an f inside a word is a misread ſ.
        if ch == "s" and (seen.get(i) == "ſ" or used and i in inside and seen.get(i) != "s"):
            chars[i] = "ſ"
    return "".join(chars)


def place(text: str, lines: list[Line], im, long_s_rule: str = "keep") -> tuple[list[Word], str]:
    """A page's words in their places, and its text. `im` is the image the lines were found in."""
    if long_s_rule == "keep":
        text = long_s(text, lines)
    words = align(text, lines, im) or fallback_lines(text, *im.size)
    for w in words:  # a word outside the page would be lost
        width = min(w.x1 - w.x0, im.width)
        w.x0 = min(max(w.x0, 0), im.width - width)
        w.x1 = w.x0 + width
    if long_s_rule == "normalize":
        text = text.replace("ſ", "s")
        for w in words:
            w.text = w.text.replace("ſ", "s")
    return words, text
