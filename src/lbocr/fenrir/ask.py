"""What the model is shown and asked, the same for every program that runs it."""

from __future__ import annotations

import io

from PIL import Image

RULE = (
    " In blackletter, preserve every printed virgule as / even when short or nearly vertical. "
    "Distinguish it from a curved comma. Preserve ä and å, J and I, and s and f exactly."
)
TITLE = (
    " Transcribe the running title, page number and other printed text in the crop. "
    "Preserve UPPERCASE, including small capitals. Do not expand or modernize."
)


def jpeg(im, size: int) -> bytes:
    """An image as the model sees it in training and in use: the training images were JPEGs too."""
    im = im.convert("RGB")
    scale = min(1, size / max(im.size))
    im = im.resize((round(im.width * scale), round(im.height * scale)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def prepare(im, size: int):
    return Image.open(io.BytesIO(jpeg(im, size))).convert("RGB")
