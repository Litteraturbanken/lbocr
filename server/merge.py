"""Turn the published Fenrir model into one that vLLM can load.

    python server/merge.py FENRIR TARGET

FENRIR is a copy of https://huggingface.co/litteraturbanken/fenrir-ocr. Its base is packed in 4 bits for MLX, and
the adapter was trained on exactly those numbers. This unpacks them, adds the adapter and writes about 17 GB.
Needs only mlx, which on Linux is `pip install 'mlx[cpu]'`.
"""

import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

PACKED = {"group_size": 64, "bits": 4, "mode": "affine"}


def rename(key):
    for old, new in (("language_model.lm_head.", "lm_head."), ("language_model.model.", "model.language_model."),
                     ("vision_tower.", "model.visual.")):
        if key.startswith(old):
            return new + key[len(old):]
    raise ValueError(f"unknown weight {key}")


def main(source, target):
    source, target = Path(source), Path(target)
    config = json.loads((source / "base/config.json").read_text())
    if config.pop("quantization") != PACKED:
        raise ValueError("the base is packed in an unknown way")
    config.pop("quantization_config", None)
    target.mkdir(parents=True, exist_ok=True)
    adapter = mx.load(str(source / "adapter.safetensors"))
    weights = {}
    for f in sorted((source / "base").glob("*.safetensors")):
        weights.update(mx.load(str(f)))
    names = sorted(k for k in weights if not k.endswith((".scales", ".biases")))
    index, part, size, count = {}, {}, 0, 0

    def save():
        nonlocal part, size, count
        count += 1
        name = f"model-{count:05d}.safetensors"
        mx.save_safetensors(str(target / name), part, metadata={"format": "pt"})
        index.update(dict.fromkeys(part, name))
        part, size = {}, 0

    for key in names:
        w, stem = weights.pop(key), key.removesuffix(".weight")
        if f"{stem}.scales" in weights:
            scales, biases = (weights.pop(f"{stem}.{x}").astype(mx.float32) for x in ("scales", "biases"))
            w = mx.dequantize(w, scales, biases, group_size=64, bits=4)
        if f"{stem}.a" in adapter:
            a, b = adapter.pop(f"{stem}.a"), adapter.pop(f"{stem}.b")
            w = w.astype(mx.float32) + 2 * (a @ b).T
        if key == "vision_tower.patch_embed.proj.weight":
            w = w.transpose(0, 4, 1, 2, 3)  # MLX has the colours last
        w = mx.contiguous(w.astype(mx.bfloat16))
        mx.eval(w)
        part[rename(key)] = w
        size += w.nbytes
        if size > 4e9:
            save()
    save()
    if adapter:
        raise ValueError(f"{len(adapter)} parts of the adapter fit nowhere")
    (target / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
    (target / "config.json").write_text(json.dumps(config, indent=2))
    for f in (source / "base").iterdir():
        if f.name == "processor_config.json":
            continue  # only MLX understands it, and preprocessor_config.json says the same
        if f.is_file() and f.suffix != ".safetensors" and not (target / f.name).exists():
            shutil.copy(f, target / f.name)
    print(len(index), "weights in", target)


if __name__ == "__main__":
    main(*sys.argv[1:])
