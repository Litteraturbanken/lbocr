# Train Fenrir yourself

[Fenrir](https://huggingface.co/litteraturbanken/fenrir-ocr) is made in one training run, from a public base model, public pages and the code in this folder. This page explains how to repeat it.

| | |
|---|---|
| Base model | Swe19centOCR-8B in 4 bits, in `base/` of [fenrir-ocr](https://huggingface.co/litteraturbanken/fenrir-ocr) |
| Pages | `training/` and `validation/` in [fenrir-ocr-data](https://huggingface.co/datasets/litteraturbanken/fenrir-ocr-data) |
| Training | [`train.py`](train.py) |
| How the transcriptions were made | [`AI_READERS.md`](AI_READERS.md) |

## With a rented GPU

This is how we did it, on an H100 at [Modal](https://modal.com). It took about three hours and cost about $14.

```sh
git clone https://github.com/Litteraturbanken/lbocr.git && cd lbocr
uv venv --python 3.12 && uv pip install modal==1.7.1 rapidfuzz
.venv/bin/modal setup

.venv/bin/modal run training/modal_app.py::fetch
.venv/bin/modal run training/modal_app.py::fetch --what data
.venv/bin/modal run --detach training/modal_app.py::train --name first
```

If the run fails, it restarts by itself from the last checkpoint, up to three times. After that, start the same command again. To download the result:

```sh
.venv/bin/modal volume get fenrir runs/first/5511.safetensors adapter.safetensors
```

## On your own computer

The script also runs with MLX on a Mac with 64 GB of memory. It needs up to about 45 GB for itself, so close other programs. A step took about 10 seconds on an M5 Pro, which makes about 15 hours in all. We have only tested a few steps there.

```sh
uv venv --python 3.12 && uv pip install -r training/requirements.txt
.venv/bin/hf download litteraturbanken/fenrir-ocr --local-dir fenrir-ocr
.venv/bin/hf download litteraturbanken/fenrir-ocr-data --repo-type dataset --local-dir fenrir-ocr-data
.venv/bin/python training/train.py --base fenrir-ocr/base --data fenrir-ocr-data --out run --steps 5   # a test
.venv/bin/python training/train.py --base fenrir-ocr/base --data fenrir-ocr-data --out run
```

## Score it

```sh
.venv/bin/modal run training/modal_app.py::read --adapter first/5511 --part benchmark --out read
.venv/bin/hf download litteraturbanken/fenrir-ocr-data --repo-type dataset --local-dir fenrir-ocr-data
.venv/bin/python fenrir-ocr-data/score.py read
```

`--fast` reads each page once instead of three times. `--part validation` reads the validation pages, which are scored with `score.py read validation`. That is the part to use while you try things out. The benchmark is for the final result only.

This is what our run gave, as character error rates:

| | Pages | Three readings | `--fast` |
|---|---:|---:|---:|
| Benchmark, fraktur | 25 | 1.63% | 1.94% |
| Benchmark, roman | 50 | 0.27% | 0.51% |
| Validation, fraktur | 54 | not measured | 1.61% |
| Validation, roman | 35 | not measured | 1.65% |

Most of the errors in the roman validation pages are running titles and page numbers, which the e-texts leave out.

Another run gives a similar model, not an identical one: GPUs add numbers in a different order each time.

## What the script does

- The base model stays frozen in 4 bits. A rank 16 adapter is trained on the query and value projections of all language layers, the visual merger and the last six vision blocks: 9.7 million numbers.
- Every step is one whole page, cropped to the paper and at most 1,800 pixels on its longest side.
- Only lines marked `checked` count in the loss. The other lines are there as context.
- The run goes through the pages three times, and through the 97 pages in roman type four times as often as the rest. Without that, the model would mostly see fraktur. That makes 5,511 steps.
- The page order depends only on the page ids and a fixed seed.
- AdamW without weight decay. The learning rate rises to 0.00012 over 50 steps and then falls along a cosine to a tenth of that.
- `settings.json` in the output folder records the settings and a checksum of the page list, and `log.jsonl` the loss of every step.
