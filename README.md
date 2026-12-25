# lbocr
Re-OCR scanned PDFs of historical Swedish print on a Mac, with three engines:

| Engine | Model | Use for | Speed (M5 Pro) |
|---|---|---|---|
| `fraktur` | [Kraken svensk-fraktur](https://huggingface.co/MagnusKolsjo/svensk-fraktur-kraken) | blackletter (fraktur) | ~5–10 s/page, CPU |
| `swe19` | [Swe19centOCR-8B](https://huggingface.co/J0hanski/Swe19centOCR-8B) via llama.cpp | roman type (antiqua) | ~15–20 s/page, GPU |
| `fenrir` (default if installed) | [Fenrir OCR](https://huggingface.co/litteraturbanken/fenrir-ocr), our own adapter for Swe19centOCR-8B, via MLX | both, most accurate | ~35–65 s/page, or ~10 s with `--fast`, GPU |

Input: a PDF where each page is a scanned image. Output, next to the input:

- `book.ocr-fraktur.pdf`: the same PDF, with its old text layer removed and a new invisible text layer placed word by word over the scan (searchable, selectable, copyable).
- `book.proof-fraktur.pdf` (with `--proof`): the recognised text in black on white, at the same positions, for checking the OCR against the scan side by side.
- `book.ocr-fraktur.txt` (with `--txt`): plain text, one form feed between pages.

For `swe19` the names say `swe19-8b` instead of `fraktur`, and for `fenrir` they say `fenrir-1` or `fenrir-1-fast`.

## Install
Needs a Mac with Apple Silicon (M1 or later), about 10 GB of free disk and an internet connection. Homebrew is required. No Ollama, LM Studio, or separate Python installation is needed.

```sh
git clone https://github.com/Litteraturbanken/lbocr.git
cd lbocr
./install.sh
```

This installs [uv](https://docs.astral.sh/uv/) via Homebrew if missing, installs `lbocr` (with its own Python environment), then `lbocr setup` downloads into `~/Library/Application Support/lbocr`:

- the Kraken fraktur model (16 MB),
- [Fenrir](https://huggingface.co/litteraturbanken/fenrir-ocr) (6 GB), with its own Python environment, because it and Kraken need different versions of the same package.

Swe19centOCR is no longer installed by default. `lbocr setup --engines swe19` adds it: a prebuilt llama.cpp (17 MB) and Swe19centOCR-8B, Q4_K_M (5 GB) on Macs with ≤ 24 GB RAM or Q8_0 (8.7 GB) above that, plus its image encoder (1.2 GB).

Options are passed to `lbocr setup`, e.g. `./install.sh --engines fraktur` (Kraken only). `lbocr doctor` shows what is installed.

The script refuses to replace an existing `lbocr` tool or command. If setup is interrupted after installing the tool, run `lbocr setup` to resume.

If Alfred 6 is installed in /Applications, the installer also builds `lbocr.alfredworkflow` in the repository and opens it for import. The generated archive can be deleted after import.

## Updating
In the folder with the repository:

```sh
git pull
uv tool install --reinstall --python 3.12 .
lbocr setup
```

The last command downloads only what is new or missing. `lbocr doctor` tells if it is needed.

## Updating model revisions
The model repository revisions are listed in `src/lbocr/config.py` as `KRAKEN_REVISION`, `FENRIR_REVISION` and `SWE19["8b"]["revision"]`. `FENRIR_FILES` also holds the checksums of the Fenrir files. To update, select full Hugging Face commit hashes, test installation and OCR on representative pages, then update these values together with the test results. The model and image encoder always come from the same Swe19 revision. If an installed file differs from the selected revision, setup refuses to overwrite it; move the old file aside before retrying.

The Kraken and Swe19 revisions currently listed were tested on 2026-12-17 in an isolated installation on an Apple Silicon Mac with 16 GB RAM. Both engines produced searchable PDFs and text from a generated Swedish roman-type page; Swe19 used Q4_K_M. This smoke test does not measure accuracy on historical material, and the Q8_0 variant was not tested.

## Use
```sh
lbocr run book.pdf                         # Fenrir if installed, otherwise Kraken
lbocr run -e fraktur book.pdf              # Kraken: fastest, fraktur only
lbocr run -e swe19 --proof book.pdf        # roman type, plus proof PDF
lbocr run --fast --txt book.pdf            # Fenrir, one reading per page, plus plain text
lbocr run --pages 1-5 --proof --txt *.pdf  # quick test on the first five pages
```

| Option | |
|---|---|
| `-e fraktur` / `-e swe19` / `-e fenrir` | engine (default: `fenrir` if it is installed, otherwise `fraktur`) |
| `--fast` | `fenrir` only: read each page once, about four times as fast but less accurate |
| `-p`, `--proof` | also write the proof PDF |
| `--txt` | also write plain text |
| `--pages 1-3,7` | only these pages; the output then contains only them |
| `-o DIR` | output folder (default: next to the input) |
| `--long-s keep` | write ſ where the page has it (default) |
| `--long-s normalize` | write ſ as s. Apple's PDF search finds "ſom" when you type "som" either way, but other programs may not |
| `--cpu` | run Swe19centOCR without the GPU (about 15× slower) |

Kraken first finds the lines of up to 20 pages, and then Fenrir or Swe19 reads them, so that the two are never in memory together. Finished pages are saved as the job goes. If it stops, run the same command again and it continues after the last finished page. The saved pages are removed when the PDF is written, or after 30 days.

When `swe19` or `fenrir` gets stuck on a page, for example by repeating one word, or stops twice on it, the page gets Kraken's text instead and the log says so. Pages where Kraken finds no lines are taken to be blank.

Only one job runs at a time; a second one waits for the first (two models would not fit in 16 GB).

## Alfred
From the project directory, `lbocr alfred` packages the current `alfred/` folder as `lbocr.alfredworkflow` and opens it for import. Personal `prefs.plist` files are excluded. Select PDFs in Finder and invoke the workflow through Alfred's Universal Actions to review the pages and add jobs to the queue. The window also lets you add PDFs, inspect the queue and view history.

## How it works
1. Each page is rendered at the scan's own resolution (clamped to 200–400 dpi).
2. Kraken's default segmentation model finds the text lines, and the fraktur model reads them. Kraken gives a position for every character.
3. `fraktur`: the words and positions come straight from Kraken. `swe19`: the page (scaled to 1400 px on its longest side, which gave the best accuracy in our tests) goes to Swe19centOCR in a private `llama-server`. The model returns text without positions, so its transcription is aligned character by character with Kraken's reading of the same page, and each word takes the position of the Kraken characters it matched.
   `fenrir`: the page is read three times, whole at 2048 px, in two halves and in four magnified strips. The readings are combined, and doubtful letters such as ä/å and f/s are checked against the scan and the surrounding text. `--fast` uses only the first reading. The words are then placed in the same way as for `swe19`.
   Fenrir and Kraken write long s as the page has it; Swe19 writes s. Kraken's reading decides which of the two is written. Where it did not see the letter, a page that uses ſ gets it everywhere except at the end of a word.
4. The old text is removed from the page (images and graphics are untouched), and the new words are written as invisible text (Noto Sans, which covers ſ, ꝛ and superscript e), each word scaled to the width of the word in the scan.

## Accuracy
Character error rates on two test pages (an 18th-century roman-type page and a fraktur page), measured against careful manual transcriptions:

| | roman page | fraktur page |
|---|---|---|
| Kraken svensk-fraktur | 7.8% (3.0% body text only) | **0.4%** |
| Swe19centOCR-8B Q8_0 | 3.0% | 3.9% |
| Swe19centOCR-8B Q4_K_M | 3.5% | 3.8% |

Character error rates for `fenrir` (December 2026). It was trained on none of these books:

| | `fenrir` | `fenrir --fast` |
|---|---:|---:|
| Fraktur, 25 development pages from 6 books | 1.66% | 1.96% |
| Fraktur, 10 pages from 7 other books | 1.89% | 2.27% |
| Fraktur, 10 pages from 10 new books | 1.38% | 1.52% |
| Roman type, 50 development pages | 0.27% | 0.52% |

These are from a Mac. The [model page](https://huggingface.co/litteraturbanken/fenrir-ocr) has slightly different figures, from other hardware that rounds differently.

The development pages were used to compare many models, so those figures are somewhat optimistic. The reference texts for the two other sets were proofread by AI, not by a person. The two tables use different pages and cannot be compared with each other.

Without Fenrir: Kraken for fraktur, Swe19centOCR for roman type. Kraken does not do titles or decorated initials in roman type well.

## Memory
With Fenrir, `lbocr` peaks at about 10 GB, measured on a Mac with 64 GB: 8.5 GB for Fenrir and up to 2 GB for the rest. Kraken briefly needs 4–7 GB, but the two take turns. Fenrir has not been tested on a 16 GB Mac.

On a 16 GB M1, Swe19centOCR-8B Q4_K_M uses about 7.8 GB (weights 4.7 GB, image encoder up to 1.6 GB, 8k context 1.15 GB). Kraken adds about 0.6 GB while it waits. Close other heavy apps. The llama-server context is fixed at 8192 tokens: by default llama.cpp would size it for the model's full 262k-token context and run out of memory.

## Credits
- Kraken: Benjamin Kiessling, <https://kraken.re>.
- Swedish fraktur model: Magnus Kolsjö, CC-BY-4.0, trained on Språkbanken's *Svensk fraktur 1626–1816*.
- Fenrir: Litteraturbanken, Apache-2.0, trained on [these pages](https://huggingface.co/datasets/litteraturbanken/fenrir-ocr-data). [`training/`](training/README.md) has everything needed to train it again. Built on Swe19centOCR.
- Swe19centOCR: J0hanski, Apache-2.0, fine-tuned from Qwen3-VL. GGUF conversions by mradermacher.
- llama.cpp: ggml-org, MIT.
- PyMuPDF: Artifex, AGPL-3.0 or a commercial licence.

## License
Copyright 2026 Litteraturbanken. The code in this repository is licensed under the [Apache License 2.0](LICENSE).

The models and Python packages that setup downloads have their own licences, listed above. PyMuPDF is under AGPL-3.0, so anyone who distributes lbocr bundled with it must also follow those terms.
