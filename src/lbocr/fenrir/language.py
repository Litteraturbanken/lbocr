"""Compare spellings with the model's own language layers, without the image."""

from __future__ import annotations

import re
from collections import Counter

from rapidfuzz.distance import Levenshtein

from .text import clean, project, tidy

WORDS = re.compile(r"[^\W\d_]+")
FLIP = str.maketrans("äåÄÅfsFS", "åäÅÄsfSF")
CAPITALS = ("HN", "KR", "WV", "VF", "CE", "BD", "FP", "MN", "TG", "WU", "GS", "AR")
HOPELESS = {True: -6, False: -3}  # below this no check accepts a word, with or without a reading that has it
THRESHOLDS = {"stem": 6, "capital": 6}


def proposals(text, views):
    """Words that a reading spells differently by one letter, or that differ only in ä/å or f/s."""
    grids = [project(text, clean(tidy(t))) for t in views]
    for m in WORDS.finditer(text):
        w = m[0]
        if len(w) < 2 or len(w) > 24:
            continue
        i, j = m.span()
        opts = Counter()
        for grid in grids:
            v = "".join(grid[2 * i : 2 * j + 1])
            if v != w and v.isalpha() and Levenshtein.distance(v, w) == 1:
                opts[v] += 1
        for k, c in enumerate(w):
            if c.translate(FLIP) != c:
                opts[w[:k] + c.translate(FLIP) + w[k + 1 :]] += 0
        if opts:
            yield i, j, opts


def probe(text, views, losses):
    """How much better (or worse, below 0) each proposal fits a short and a longer context than the word itself."""
    rows = [
        {"start": i, "end": j, "word": text[i:j], "votes": dict(opts), "margins": []}
        for i, j, opts in proposals(text, views)
    ]
    for width in (32, 80):
        todo, strings = [], []
        for row in rows:
            i, j = row["start"], row["end"]
            opts = [w for w, n in row["votes"].items() if not row["margins"] or row["margins"][0][w] >= HOPELESS[n > 0]]
            if opts:
                todo.append((row, opts))
                strings += ["\n" + text[max(0, i - width) : i] + w + text[j : j + 20] for w in [row["word"], *opts]]
            # The lower of the two margins counts, so a hopeless one can stand for both.
            row["margins"].append(dict(row["margins"][0]) if row["margins"] else {})
        values = iter(losses(strings))
        for row, opts in todo:
            base = next(values)
            row["margins"][-1].update({w: base - next(values) for w in opts})
    return rows


def pairs(text, draft, sites):
    """Swap one ä/å or f/s where a reading has it and both contexts prefer it."""
    mapped = project(draft, text)
    if "".join(mapped) != text:
        raise ValueError("unreliable projection")
    for row in sites:
        i, j, word = row["start"], row["end"], row["word"]
        if "".join(mapped[2 * i : 2 * j + 1]) != word:
            continue
        options = []
        for alt, n in row["votes"].items():
            if not n or len(alt) != len(word):
                continue
            diff = [k for k in range(len(word)) if word[k] != alt[k]]
            if len(diff) != 1:
                continue
            k = diff[0]
            if {word[k], alt[k]} not in ({"ä", "å"}, {"f", "s"}):
                continue
            if all(m[alt] > 0 for m in row["margins"]):
                options.append((k, alt[k]))
        if len(options) == 1:
            k, c = options[0]
            if mapped[2 * (i + k) + 1] == word[k]:
                mapped[2 * (i + k) + 1] = c
    return "".join(mapped)


def _flowing(s):
    s = re.sub(r"(?<=\w)[-=]\s*\n *(?=\w)", "", s)
    return " ".join(s.replace("/", ",").split())


def _contrasts(text):
    for m in WORDS.finditer(text):
        w = m[0]
        if not 2 <= len(w) <= 24:
            continue
        options = {}
        for i, c in enumerate(w):
            if c.translate(FLIP) != c:
                kind = "vowel" if c in "äåÄÅ" else "stem"
                options[w[:i] + c.translate(FLIP) + w[i + 1 :]] = kind
            if c.isupper() and len(w) >= 4:
                for pair in CAPITALS:
                    if c in pair:
                        options[w[:i] + pair.replace(c, "") + w[i + 1 :]] = "capital"
        if options:
            yield {"i": m.start(), "j": m.end(), "word": w, "options": options, "scores": []}


def prose(text, losses):
    """Swap f/s, or two similar capitals, where the running text strongly prefers it."""
    sites = list(_contrasts(text))
    for width in (48, 96):
        todo, strings = [], []
        for site in sites:
            i, j = site["i"], site["j"]
            opts = [w for w in site["options"] if not site["scores"] or site["scores"][0][w] >= 1]
            if not opts:
                continue
            todo.append((site, opts))
            for w in [site["word"], *opts]:
                span = _flowing(text[max(0, i - width) : i] + w + text[j : j + 24])
                strings.append("\n" + (span.lower() if width == 48 else span))
        scores = iter(losses(strings))
        for site, opts in todo:
            base = next(scores)
            site["scores"].append({w: base - next(scores) for w in opts})
    out = list(text)
    for s in sites:
        if len(s["scores"]) != 2:
            continue
        choices = [
            w
            for w, gain in s["scores"][1].items()
            if s["options"][w] in THRESHOLDS
            and min(s["scores"][0][w], gain) >= THRESHOLDS[s["options"][w]]
        ]
        if len(choices) == 1:
            out[s["i"] : s["j"]] = choices[0]
    return "".join(out)
