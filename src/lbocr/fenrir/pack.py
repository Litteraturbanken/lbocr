"""Lay out many short strings so that what they have in common is computed once."""

from __future__ import annotations

import numpy as np

ROW = 512  # tokens computed together


def rows(strings: list[list[int]], size: int = ROW):
    """Yield (tokens, positions, mask, asked) for one pass each.

    A string that begins like an earlier one continues from there instead of repeating it: `mask` lets each token
    see only the string it belongs to. `asked` lists (string, place, token): the loss of `string` is the sum of the
    losses of its tokens, each predicted at its place.
    """
    groups: list[list[int]] = []
    for i, ids in enumerate(strings):
        if groups and ids[0] == strings[groups[-1][0]][0] and _common(strings[groups[-1][0]], ids) > 3:
            groups[-1].append(i)
        else:
            groups.append([i])
    tokens, positions, spans, asked = [], [], [], []

    def row():
        mask = np.zeros((len(tokens), len(tokens)), dtype=bool)
        for a, z, first, shared in spans:
            mask[a:z, a:z] = np.tri(z - a, dtype=bool)
            mask[a:z, first : first + shared] = True
        return tokens, positions, mask, asked

    for group in groups:
        head = strings[group[0]]
        shared = [0, *(min(_common(head, strings[i]), len(strings[i]) - 1) for i in group[1:])]
        if tokens and len(tokens) + sum(len(strings[i]) - k for i, k in zip(group, shared)) > size:
            yield row()
            tokens, positions, spans, asked = [], [], [], []
        first = len(tokens)
        for i, k in zip(group, shared):
            ids, a = strings[i], len(tokens)
            # The last token predicts nothing that is asked for, but keeps the count simple.
            tokens += ids[k:]
            positions += range(k, len(ids))
            spans.append((a, len(tokens), first, k))
            asked += [(i, first + t - 1 if t <= k else a + t - k - 1, ids[t]) for t in range(1, len(ids))]
    if tokens:
        yield row()


def _common(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n
