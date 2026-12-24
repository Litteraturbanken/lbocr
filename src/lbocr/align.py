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


def align(vlm_text: str, lines: list[Line]) -> list[Word]:
    vlm_text = clean_vlm_text(vlm_text)
    if not lines or not vlm_text.strip():
        return []
    vmap = _match(vlm_text, lines)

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

    # Words without a trustworthy position (Kraken misread or missed them) go next to their
    # neighbours, preferring neighbours from the same line of the transcription.
    def neighbour(i: int, step: int, same_line: bool) -> Word | None:
        k = i + step
        while 0 <= k < len(words):
            if same_line and items[k][1] != items[i][1]:
                return None
            if words[k] is not None:
                return words[k]
            k += step
        return None

    for i, w in enumerate(words):
        if w is not None:
            continue
        prev = neighbour(i, -1, True)
        nxt = None if prev else neighbour(i, 1, True)
        if not prev and not nxt:
            prev = neighbour(i, -1, False)
            nxt = None if prev else neighbour(i, 1, False)
        if not prev and not nxt:
            continue
        anchor = prev or nxt
        line = anchor.line
        width = cw * len(items[i][0])
        x0 = prev.x1 + cw if prev else max(nxt.x0 - cw - width, line.x0)
        words[i] = Word(items[i][0], x0, x0 + width, line)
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
