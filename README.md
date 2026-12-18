# lbocr
Re-OCR scanned PDFs of historical Swedish print on a Mac, with two models:

| Engine | Model | Use for | Speed (M5 Pro) |
|---|---|---|---|
| `fraktur` (default) | [Kraken svensk-fraktur](https://huggingface.co/MagnusKolsjo/svensk-fraktur-kraken) | blackletter (fraktur) | ~5–10 s/page, CPU |
| `swe19` | [Swe19centOCR-8B](https://huggingface.co/J0hanski/Swe19centOCR-8B) via llama.cpp | roman type (antiqua) | ~15–20 s/page, GPU |

Input: a PDF where each page is a scanned image. Output, next to the input:

- `book.ocr-fraktur.pdf`: the same PDF, with its old text layer removed and a new invisible text layer placed word by word over the scan (searchable, selectable, copyable).
- `book.proof-fraktur.pdf` (with `--proof`): the recognised text in black on white, at the same positions, for checking the OCR against the scan side by side.
- `book.ocr-fraktur.txt` (with `--txt`): plain text, one form feed between pages.

For `swe19` the names say `swe19-8b` instead of `fraktur`.

## Install
Needs a Mac with Apple Silicon (M1 or later), at least 8 GB of free disk for the default model on a 16 GB Mac, or more on Macs with more memory and an internet connection. Homebrew is required. No Ollama, LM Studio, or separate Python installation is needed.

```sh
git clone https://github.com/Litteraturbanken/lbocr.git
cd lbocr
./install.sh
```

This installs [uv](https://docs.astral.sh/uv/) via Homebrew if missing, installs `lbocr` (with its own Python environment), then `lbocr setup` downloads into `~/Library/Application Support/lbocr`:

- the Kraken fraktur model (16 MB),
- a prebuilt llama.cpp for Apple Silicon (17 MB),
- Swe19centOCR-8B: Q4_K_M (5 GB) on Macs with ≤ 24 GB RAM, Q8_0 (8.7 GB) above that, plus its image encoder (1.2 GB).

Options are passed to `lbocr setup`, e.g. `./install.sh --engines fraktur` (Kraken only). `lbocr doctor` shows what is installed.

The script refuses to replace an existing `lbocr` tool or command. If setup is interrupted after installing the tool, run `lbocr setup` to resume.

If Alfred 6 is installed in /Applications, the installer also builds `lbocr.alfredworkflow` in the repository and opens it for import. The generated archive can be deleted after import.

## Updating model revisions
The model repository revisions are listed in `src/lbocr/config.py` as `KRAKEN_REVISION` and `SWE19["8b"]["revision"]`. To update, select full Hugging Face commit hashes, test installation and OCR on representative pages, then update these values together with the test results. The model and image encoder always come from the same Swe19 revision. If an installed file differs from the selected revision, setup refuses to overwrite it; move the old file aside before retrying.

The revisions currently listed were tested on 2026-12-17 in an isolated installation on an Apple Silicon Mac with 16 GB RAM. Both engines produced searchable PDFs and text from a generated Swedish roman-type page; Swe19 used Q4_K_M. This smoke test does not measure accuracy on historical material, and the Q8_0 variant was not tested.

## Use
```sh
lbocr run book.pdf                         # fraktur (Kraken)
lbocr run -e swe19 --proof book.pdf        # roman type, plus proof PDF
lbocr run --pages 1-5 --proof --txt *.pdf  # quick test on the first five pages
```

| Option | |
|---|---|
| `-e fraktur` / `-e swe19` | engine (default fraktur) |
| `-p`, `--proof` | also write the proof PDF |
| `--txt` | also write plain text |
| `--pages 1-3,7` | only these pages; the output then contains only them |
| `-o DIR` | output folder (default: next to the input) |
| `--long-s keep` | write ſ as the model reads it (default; Kraken writes ſ, Swe19centOCR writes s) |
| `--long-s normalize` | write ſ as s, so the PDF can be searched with ordinary spelling |
| `--long-s restore` | turn s into ſ except at the end of a word (for Swe19centOCR, diplomatic output) |
| `--cpu` | run Swe19centOCR without the GPU (about 15× slower) |

Only one job runs at a time; a second one waits for the first (two models would not fit in 16 GB).

## Alfred
From the project directory, `lbocr alfred` packages the current `alfred/` folder as `lbocr.alfredworkflow` and opens it for import. Personal `prefs.plist` files are excluded. Select PDFs in Finder and invoke the workflow through Alfred's Universal Actions to review the pages and add jobs to the queue. The window also lets you add PDFs, inspect the queue and view history.

## How it works
1. Each page is rendered at the scan's own resolution (clamped to 200–400 dpi).
2. Kraken's default segmentation model finds the text lines, and the fraktur model reads them. Kraken gives a position for every character.
3. `fraktur`: the words and positions come straight from Kraken. `swe19`: the page (scaled to 1400 px on its longest side, which gave the best accuracy in our tests) goes to Swe19centOCR in a private `llama-server`. The model returns text without positions, so its transcription is aligned character by character with Kraken's reading of the same page, and each word takes the position of the Kraken characters it matched.
4. The old text is removed from the page (images and graphics are untouched), and the new words are written as invisible text (Noto Sans, which covers ſ, ꝛ and superscript e), each word scaled to the width of the word in the scan.

## Accuracy
Character error rates on two test pages (an 18th-century roman-type page and a fraktur page), measured against careful manual transcriptions:

| | roman page | fraktur page |
|---|---|---|
| Kraken svensk-fraktur | 7.8% (3.0% body text only) | **0.4%** |
| Swe19centOCR-8B Q8_0 | 3.0% | 3.9% |
| Swe19centOCR-8B Q4_K_M | 3.5% | 3.8% |

So: Kraken for fraktur, Swe19centOCR for roman type. Kraken does not do titles or decorated initials in roman type well.

## Memory
On a 16 GB M1, Swe19centOCR-8B Q4_K_M uses about 7.8 GB (weights 4.7 GB, image encoder up to 1.6 GB, 8k context 1.15 GB) and Kraken about 1.5 GB. Close other heavy apps. The llama-server context is fixed at 8192 tokens: by default llama.cpp would size it for the model's full 262k-token context and run out of memory.

## Credits
- Kraken: Benjamin Kiessling, <https://kraken.re>.
- Swedish fraktur model: Magnus Kolsjö, CC-BY-4.0, trained on Språkbanken's *Svensk fraktur 1626–1816*.
- Swe19centOCR: J0hanski, Apache-2.0, fine-tuned from Qwen3-VL. GGUF conversions by mradermacher.
- llama.cpp: ggml-org, MIT.
