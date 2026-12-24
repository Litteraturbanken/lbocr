"""The helper process: one JSON request per line on stdin, one JSON answer per line on stdout."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    # Libraries print to stdout; keep the real one for answers only.
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    def answer(**fields) -> None:
        answers.write(json.dumps(fields, ensure_ascii=False) + "\n")
        answers.flush()

    import mlx.core as mx
    from PIL import Image

    from .model import Model
    from .reader import PageFailed, read_page

    model = Model(Path(sys.argv[1]), Path(sys.argv[2]))
    answer(ready=True)
    for line in sys.stdin:
        request = json.loads(line)
        with Image.open(request["image"]) as raw:
            im = raw.convert("RGB")
        try:
            text, note = read_page(model, im, request["fast"], request["draft"])
            answer(text=text, note=note)
        except PageFailed as e:
            answer(failed=str(e))
        print(f"{im.size}: peak memory {mx.get_peak_memory() / 2**30:.1f} GiB", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
