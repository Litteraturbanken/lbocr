"""Read faster with the help of a draft, without letting the draft decide anything."""

from __future__ import annotations

GUESSES = 12  # tokens of the draft that are checked in one step
CLOSE = 1.5  # computing several tokens together shifts the scores by up to 0.5, so closer calls are made alone


def guess(done: list[int], draft: list[int], at: int) -> int | None:
    """Where the draft goes on after the last tokens: of the places with the longest match, the nearest to `at`."""
    for n in (4, 3, 2, 1):
        tail = done[-n:]
        first = 0 if n > 2 else max(0, at - 60)  # one or two tokens recur too often to look far
        ends = [i + n for i in range(first, len(draft) - n) if draft[i : i + n] == tail]
        if len(tail) == n and ends:
            return min(ends, key=lambda i: abs(i - at))
    return None


def follow(step, trim, token: int, draft: list[int], stop, limit: int) -> tuple[list[int], bool]:
    """Greedy decoding from `token` that checks the draft's next tokens together instead of one at a time.

    `step(tokens)` returns the best next token after each of them, and its lead over the second best. `trim(n)`
    makes the model forget the last n. The model decides every token: where the draft is wrong, or the choice
    close, it is asked again for that token alone.
    """
    done, at, size, alone = [], 0, GUESSES, False
    while not stop(token) and len(done) < limit:
        done.append(token)
        found = None if alone else guess(done, draft, at)
        ahead = draft[found : found + min(size, limit - len(done))] if found is not None else []
        best, lead = step([token, *ahead])
        kept = 0
        while kept < len(ahead) and lead[kept] >= CLOSE and ahead[kept] == best[kept] and not stop(best[kept]):
            kept += 1
        alone = bool(ahead) and lead[kept] < CLOSE
        done += ahead[:kept]
        if found is not None:
            at = found + kept
            size = GUESSES if kept == len(ahead) else max(4, kept + 2)
        if alone:  # forget the token before the close choice as well, and give it again on its own
            trim(len(ahead) - kept + 1)
            token = done.pop()
        else:
            trim(len(ahead) - kept)
            token = best[kept]
    return done, stop(token)
