"""Combine several readings of one page. Only the readings themselves enter a decision."""

from __future__ import annotations

import re
import unicodedata
from itertools import groupby

from rapidfuzz.distance import Levenshtein

LETTER = r"[^\W\d_]"
_INLINE = re.compile(rf"(?<={LETTER})[ \t]*([-⸗])[ \t]*(?={LETTER})")
_BRACKETS = re.compile(r"(?<=[(\[])[ \t]+|[ \t]+(?=[)\]])")


def runaway(text: str, limit: int = 22) -> bool:
    """Nothing at all, or one word repeated over and over."""
    return not text.strip() or any(sum(1 for _ in g) >= limit for _, g in groupby(text.split()))


def tidy(text: str) -> str:
    text = re.sub(r"(?<=\w)'", "’", text)
    text = re.sub(r"(?<=\w)[ \t]+(?=[/.,:;?!])", "", text)
    text = re.sub(r"\.[ \t]+\.[ \t]+\.", "...", text)
    text = re.sub(r"\( *(\d+) *\)", r"(\1)", text)
    lines = text.splitlines()
    if lines:
        # Keep page numbers, drop the ornaments around them in the running head.
        m = re.fullmatch(r"(\d+) +[-0-9* ]*\) *[oO0°] *\( *[-0-9* ]*", lines[0])
        right = re.fullmatch(r"[-0-9* ]*\) *[oO0°] *\( *[-0-9* ]* +(\d+)", lines[0])
        if m or right:
            lines[0] = (m or right)[1]
    return "\n".join(lines)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("⸗", "-").replace("=", "-")
    for letter, umlaut in zip("aouAOU", "äöüÄÖÜ"):
        text = text.replace(letter + "\u0364", umlaut)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def project(pivot: str, reading: str) -> list[str]:
    """`reading` laid out on `pivot`: insertions at even positions, characters at odd ones."""
    cells = [""] * (2 * len(pivot) + 1)
    for op, i, j, a, z in Levenshtein.opcodes(pivot.replace("\n", " "), reading.replace("\n", " ")):
        if op == "insert":
            cells[2 * i] = reading[a:z]
        elif op != "delete":
            cells[2 * i + 1 : 2 * j : 2] = reading[a:z]
    return cells


def merge(views: list[str]) -> str:
    """The first reading, changed where the two others agree with each other."""
    pivot, left, right = (clean(tidy(t)) for t in views)
    x, y, original = project(pivot, left), project(pivot, right), project(pivot, pivot)
    return tidy("".join(a if a == b else c for a, b, c in zip(x, y, original)))


def differences(text: str, other: str) -> list[float]:
    """The characters that differ between two readings, each as the share of `text` before it."""
    found = []
    for op, i, j, a, z in Levenshtein.opcodes(text.replace("\n", " "), other.replace("\n", " ")):
        if op != "equal":
            found += [min(i + k, max(i, j - 1)) / len(text) for k in range(max(j - i, z - a))]
    return found


def fill(text: str, parts: str) -> str:
    """`parts` is a reading of some stretches of `text`: put the text in where it has nothing."""
    out = []
    for op, i, j, a, z in Levenshtein.opcodes(text.replace("\n", " "), parts.replace("\n", " ")):
        out.append(text[i:j] if op == "delete" and j - i >= 25 else parts[a:z])
    return "".join(out)


def round_s(text: str) -> str:
    return text.replace("ſ", "s")


def restore(draft: str, text: str) -> str:
    """Put the draft's ſ back into `text`, which was worked out from the draft with every ſ written s."""
    inside = re.findall(rf"[sſ](?={LETTER})", draft)
    # A page that uses ſ has it everywhere except at the end of a word.
    guess = re.sub(rf"s(?={LETTER})", "ſ", text) if inside.count("ſ") * 2 > len(inside) else text
    out = []
    for op, i, j, a, z in Levenshtein.opcodes(round_s(draft), text):
        out.append(draft[i:j] if op == "equal" else guess[a:z])
    return "".join(out)


def join(first: str, second: str) -> str | None:
    """Join two overlapping bands on the lines they share, or None when they share none."""
    top, bottom = first.strip().splitlines(), second.strip().splitlines()
    best = (0.38, 0, 0)
    for i in range(1, min(11, len(top)) + 1):
        a = " ".join(top[-i:])
        for j in range(1, min(11, len(bottom)) + 1):
            z = " ".join(bottom[:j])
            if not min(len(a), len(z)):
                continue
            score = (Levenshtein.distance(a, z) + 3) / max(len(a), len(z))
            if score < best[0]:
                best = (score, i, j)
    if not best[1]:
        return None
    _, i, j = best
    # Keep one whole reading of the overlap, from the side that lost less of it.
    if len(" ".join(top[-i:])) >= len(" ".join(bottom[:j])):
        return "\n".join(top + bottom[j:])
    return "\n".join(top[:-i] + bottom)


def spacing(text: str, views: list[str]) -> str:
    """Add or remove a space between letters where all three readings agree."""
    center = project(text, text)
    votes = [project(text, clean(tidy(t))) for t in views]
    out = center.copy()
    for i, c in enumerate(center):
        if c not in ("", " ") or i < 10 or i + 10 >= len(center):
            continue
        k = i // 2
        if not (text[k - 1].isalpha() and text[k + len(c)].isalpha()):
            continue
        alt = "" if c else " "
        n = sum(
            g[i] == alt
            and g[i - 10 : i] == center[i - 10 : i]
            and g[i + 1 : i + 11] == center[i + 1 : i + 11]
            for g in votes
        )
        if n >= 3:
            out[i] = alt
    return "".join(out)


def inline(text: str) -> str:
    return _BRACKETS.sub("", _INLINE.sub(r"\1", text))


def short_heading(text: str) -> bool:
    first = text.partition("\n")[0]
    return (
        len(first) <= 36
        and sum(c.isalpha() for c in first) >= 4
        and any(c.islower() for c in first)
        and any(c.isupper() for c in first)
    )


def heading(text: str, top: str) -> str:
    """Write the running title in capitals when a separate look at the top of the page reads it so."""
    first, line, rest = text.partition("\n")

    def key(s):
        return round_s(re.sub(r"\s+", "", s).lower())

    target = first.upper()
    if len(target) != len(first) or key(first) != key(target):
        return text
    if any(s.isupper() and key(s) == key(first) for s in top.strip().splitlines()[:2]):
        return target + line + rest
    return text
