"""Load the 4-bit base with the adapter, and run it on one image or on plain text."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from mlx_vlm import generate, load
from mlx_vlm.generate.ar import generate_step
from mlx_vlm.models.cache import make_prompt_cache
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs

from ..align import clean_vlm_text
from ..config import SWE19_PROMPT
from .ask import prepare
from .draft import follow
from .pack import rows
from .text import runaway

RANK = 16


class LowRank(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base = layer
        n, d = layer.weight.shape
        if hasattr(layer, "bits"):
            d *= 32 // layer.bits
        self.a = mx.zeros((d, RANK))
        self.b = mx.zeros((RANK, n))

    def __call__(self, x):
        y = self.base(x)
        return y + (2 * (x @ self.a @ self.b)).astype(y.dtype)


def _wrap(parent, names):
    for name in names:
        setattr(parent, name, LowRank(getattr(parent, name)))


def attach(net):
    """Freeze the base and put the adapter's layers, empty, where they belong."""
    net.freeze()
    for block in net.language_model.layers:
        _wrap(block.self_attn, ("q_proj", "v_proj"))
    vision = net.vision_tower
    _wrap(vision.merger, ("linear_fc1", "linear_fc2"))
    for block in vision.blocks[-6:]:
        _wrap(block.attn, ("qkv", "proj"))
        _wrap(block.mlp, ("linear_fc1", "linear_fc2"))


class Model:
    def __init__(self, base: Path, adapter: Path):
        mx.set_memory_limit(20 * 2**30)
        mx.set_cache_limit(512 * 2**20)
        self.net, self.proc = load(str(base))
        attach(self.net)
        weights = mx.load(str(adapter))
        slots = {k: v for k, v in tree_flatten(self.net.parameters()) if k.endswith((".a", ".b"))}
        if {k: v.shape for k, v in slots.items()} != {k: v.shape for k, v in weights.items()}:
            raise RuntimeError(f"{adapter} does not fit this model")
        self.net.load_weights(list(weights.items()), strict=False)
        self.net.eval()
        mx.eval(self.net.parameters())
        self.prompt = apply_chat_template(self.proc, self.net.config, SWE19_PROMPT, num_images=1)

    def read(self, im, size: int, limit: int = 1536, rule: str = "", draft: str = "") -> tuple[str, bool]:
        """Transcribe one image. The flag tells whether the reading ended normally.

        A draft, such as another reading of the same text, makes it faster and does not change what is read.
        """
        im = prepare(im, size)
        prompt = self.prompt.replace("<|im_end|>", rule + "<|im_end|>", 1)
        if draft:
            text, ended = self._follow(im, prompt, limit, draft)
        else:
            out = generate(self.net, self.proc, prompt=prompt, image=[im], temperature=0.0,
                           max_tokens=limit, verbose=False)
            text, ended = out.text, out.generation_tokens < limit
        text = clean_vlm_text(text)
        return text, ended and not runaway(text)

    def _follow(self, im, prompt: str, limit: int, draft: str) -> tuple[str, bool]:
        tok, net = self.proc.tokenizer, self.net
        inputs = prepare_inputs(self.proc, images=[im], prompts=prompt, image_token_index=net.config.image_token_index)
        ids, pixels, mask = (inputs.pop(k) for k in ("input_ids", "pixel_values", "attention_mask"))
        cache = make_prompt_cache(net.language_model)
        start = generate_step(ids, net, pixels, mask, prompt_cache=cache, max_tokens=limit, temperature=0.0, **inputs)
        first = int(next(start)[0])
        start.close()

        def trim(n: int) -> None:
            for layer in cache if n else ():
                layer.trim(n)

        def step(tokens: list[int]) -> tuple[list[int], list[float]]:
            logits = net.language_model(mx.array([tokens]), cache=cache).logits[0].astype(mx.float32)
            top = mx.sort(mx.topk(logits, 2, axis=-1), axis=-1)
            best, lead = mx.argmax(logits, axis=-1), top[:, 1] - top[:, 0]
            mx.eval(best, lead)
            return best.tolist(), lead.tolist()

        trim(cache[0].offset - ids.shape[1])  # generate_step may have gone ahead
        done, ended = follow(step, trim, first, tok.encode(draft, add_special_tokens=False),
                             tok.stopping_criteria, limit)
        return tok.decode(done, clean_up_tokenization_spaces=False), ended

    def losses(self, strings: list[str]) -> list[float]:
        """How unlikely the language layers find each string."""
        tok = self.proc.tokenizer
        ids = [tok.encode(t, add_special_tokens=False) for t in strings]
        if any(
            len(x) < 2
            or len(x) > 256
            or any(n in tok.all_special_ids for n in x)
            or tok.decode(x, clean_up_tokenization_spaces=False) != s
            for s, x in zip(strings, ids)
        ):
            raise ValueError("unreliable tokenization")
        result, language = [0.0] * len(ids), self.net.language_model
        for tokens, positions, mask, asked in rows(ids):
            pos = mx.broadcast_to(mx.array(positions)[None, None, :], (3, 1, len(positions)))
            # Not through language_model itself, which ignores a mask.
            seen = language.model(mx.array([tokens]), mask=mx.array(mask)[None, None], position_ids=pos)[0]
            places, targets = (mx.array([a[k] for a in asked]) for k in (1, 2))
            logits = language.lm_head(seen[places]).astype(mx.float32)
            loss = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
            for (i, _, _), x in zip(asked, loss.tolist()):
                result[i] += x
        return result
