"""Train Fenrir's adapter in one run, from the public base model on the public pages.

    python training/train.py --base fenrir-ocr/base --data fenrir-ocr-data --out run [--steps 5]

Every page is one step. A run that stopped continues from its last checkpoint when started again.
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SEED = 1846
EPOCHS = 3
ROMAN = 4  # times each roman page is used per epoch, so that roman type makes up a fifth of the steps
SIZE = 1800  # longest side of the page in pixels
PEAK, FLOOR, WARMUP = 1.2e-4, 0.1, 50  # learning rate: linear warmup, then cosine down to a tenth
SAVE = 250


def order(pages):
    """The pages in training order. It depends only on their ids and SEED."""
    steps = []
    for epoch in range(EPOCHS):
        part = [p for p in sorted(pages, key=lambda p: p["id"]) for _ in range(ROMAN if p["script"] == "roman" else 1)]
        random.Random(f"{SEED}-{epoch}").shuffle(part)
        steps += part
    return steps


def rate(step, steps):
    curve = 0.5 + 0.5 * math.cos(math.pi * max(0, step - WARMUP) / max(1, steps - WARMUP))
    return min(1, step / WARMUP) * (FLOOR + (1 - FLOOR) * curve)


def targets(tokenizer, lines):
    """Token ids for the page and the closing token, and which of them count: only whole tokens on checked lines."""
    text = "\n".join(x["text"] for x in lines)
    flags = [x["checked"] for x in lines]
    use = []
    for i, x in enumerate(lines):
        if i:
            use.append(flags[i - 1] and flags[i])
        use += [flags[i]] * len(x["text"])
    out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, spans = out["input_ids"], out["offset_mapping"]
    if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text or set(ids) & set(tokenizer.all_special_ids):
        raise ValueError("the text does not survive tokenization")
    keep = [int(a < z and all(use[a:z])) for a, z in spans]
    return ids + [tokenizer.eos_token_id], keep + [int(flags[-1])]


def main(base, data, out, stop=0, peak=PEAK, commit=lambda: None):
    import mlx.core as mx
    import mlx.optimizers as optim
    from lbocr.config import SWE19_PROMPT
    from lbocr.fenrir import geometry
    from lbocr.fenrir.ask import RULE, prepare
    from lbocr.fenrir.model import attach
    from mlx import nn
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
    from mlx_vlm import load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import prepare_inputs
    from PIL import Image

    base, data, out = Path(base), Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    listing = (data / "training/metadata.jsonl").read_bytes()
    steps = order([json.loads(line) for line in listing.decode().splitlines()])
    settings = dict(seed=SEED, epochs=EPOCHS, roman=ROMAN, size=SIZE, peak=peak, floor=FLOOR, warmup=WARMUP,
                    steps=len(steps), pages=hashlib.sha256(listing).hexdigest())
    record = out / "settings.json"
    if record.exists() and json.loads(record.read_text()) != settings:
        sys.exit(f"{out} holds a run with other settings or pages")
    record.write_text(json.dumps(settings, indent=1))

    mx.set_memory_limit(20 * 2**30)  # keeps the peak near 50 GB instead of 70
    mx.set_cache_limit(512 * 2**20)
    mx.random.seed(SEED)
    net, processor = load(str(base))
    prompt = apply_chat_template(processor, net.config, SWE19_PROMPT, num_images=1)
    prompt = prompt.replace("<|im_end|>", RULE + "<|im_end|>", 1)
    attach(net)
    # One half of each adapter layer starts as small noise, the other as zeros, so the first step equals the base model.
    noise = [(k, mx.random.normal(v.shape) * 0.01) for k, v in tree_flatten(net.trainable_parameters()) if k.endswith(".a")]
    net.load_weights(noise, strict=False)
    optimizer = optim.AdamW(learning_rate=peak, weight_decay=0)
    done = max((int(p.stem) for p in out.glob("[0-9]*.safetensors") if (out / f"optimizer-{p.stem}.safetensors").exists()),
               default=0)
    if done:
        net.load_weights(str(out / f"{done}.safetensors"), strict=False)
        optimizer.state = tree_unflatten(list(mx.load(str(out / f"optimizer-{done}.safetensors")).items()))
        print("continuing after step", done, flush=True)
    net.train()
    mx.eval(net.parameters())

    def scan(page):
        with Image.open(data / "training" / page["file_name"]) as raw:
            return prepare(geometry.isolate(raw.convert("RGB")), SIZE)

    def example(page, im):
        x = prepare_inputs(processor, images=[im], prompts=prompt, image_token_index=net.config.image_token_index)
        ids, keep = targets(processor.tokenizer, page["lines"])
        y = mx.array([ids])
        return (mx.concatenate([x["input_ids"], y[:, :-1]], axis=1), x["pixel_values"], x["image_grid_thw"], y,
                mx.array([keep], dtype=mx.float32))

    def loss(net, x, pixels, grid, y, keep):
        logits = net(x, pixel_values=pixels, image_grid_thw=grid, logits_to_keep=y.shape[1]).logits
        each = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")
        return (each * keep).sum() / keep.sum()

    step_grad = nn.value_and_grad(net, loss)
    log = (out / "log.jsonl").open("a")
    last = min(stop or len(steps), len(steps))
    pool, ahead = ThreadPoolExecutor(3), deque()  # prepares the next scans while the model works
    for i, page in enumerate(steps[done:last], done + 1):
        start = time.monotonic()
        while len(ahead) < 6 and i - 1 + len(ahead) < last:
            ahead.append(pool.submit(scan, steps[i - 1 + len(ahead)]))
        optimizer.learning_rate = peak * rate(i, len(steps))
        value, grads = step_grad(net, *example(page, ahead.popleft().result()))
        norm = mx.sqrt(sum((g * g).sum() for _, g in tree_flatten(grads)))
        mx.eval(value, grads, norm)
        value, norm = value.item(), norm.item()
        if not (math.isfinite(value) and math.isfinite(norm)):
            sys.exit(f"step {i} ({page['id']}) diverged")
        optimizer.update(net, tree_map(lambda g: g / max(norm, 1), grads))
        mx.eval(net.trainable_parameters(), optimizer.state)
        mx.clear_cache()  # otherwise a large page can fail to find room among the leftovers of earlier ones
        line = json.dumps(dict(step=i, page=page["id"], loss=round(value, 5), norm=round(norm, 3),
                               seconds=round(time.monotonic() - start, 2), memory=round(mx.get_peak_memory() / 2**30, 1)))
        print(line, file=log, flush=True)
        if i <= 5 or i % 50 == 0 or i == last:
            print(line, flush=True)
        if i % SAVE == 0 or i == last:
            mx.save_safetensors(str(out / f"{i}.safetensors"), dict(tree_flatten(net.trainable_parameters())))
            mx.save_safetensors(str(out / f"optimizer-{i}.safetensors"), dict(tree_flatten(optimizer.state)))
            for old in out.glob("optimizer-*.safetensors"):
                if int(old.stem.split("-")[1]) < i:
                    old.unlink()
            commit()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=0, help="stop early, to test")
    p.add_argument("--peak", type=float, default=PEAK, help="highest learning rate (default: %(default)s)")
    a = p.parse_args()
    main(a.base, a.data, a.out, a.steps, a.peak)
