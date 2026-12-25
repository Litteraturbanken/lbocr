# Fenrir on a GPU server
`lbocr` reads one page at a time on a Mac. For whole collections, the same model can run on an NVIDIA GPU with [vLLM](https://docs.vllm.ai), which reads many pages at once. The model gives only text. Kraken finds the lines on the scans, and from both `lbocr` makes a searchable PDF with every word in its place.

We tried this on 25 December 2026 with vLLM 0.36.0 on one A100 with 40 GB:

| Benchmark, character errors | Mac | Server |
|---|---:|---:|
| Fraktur, 25 pages | 1.66% | 1.64% |
| Roman, 50 pages | 0.27% | 0.28% |
| Fraktur, `--fast` | 1.96% | 1.96% |
| Roman, `--fast` | 0.52% | 0.53% |

With `--fast` it read 320 fraktur pages in 299 seconds, 0.93 seconds per page. These were 40 random pages from Litteraturbanken, eight times each. The normal setting needed 4.0 seconds per page for the benchmark. For the 40 random pages it needed 9.3, but the last 100 seconds were spent on a single dense page.

## Use
1. Fetch the model and turn it into one that vLLM can load. This takes about 25 GB of disk space and needs no GPU:

   ```sh
   pip install 'mlx[cpu]==0.33.0' huggingface_hub
   hf download litteraturbanken/fenrir-ocr --local-dir fenrir-ocr
   python server/merge.py fenrir-ocr fenrir-vllm
   ```

2. Start the server and wait until <http://localhost:8000/health> answers:

   ```sh
   pip install vllm==0.36.0 opencv-python-headless rapidfuzz
   bash server/serve.sh fenrir-vllm
   ```

   It is set for a GPU with 40 GB. With more memory, add for example `--max-num-seqs 64`. If the log mentions preemptions, the number is too high.

3. Find the lines on the scans with Kraken. This needs no GPU, and must have its own Python environment, since vLLM wants other versions of the same packages. From the folder with the repository:

   ```sh
   python -m venv kraken-env
   kraken-env/bin/pip install .
   kraken-env/bin/python -c "from huggingface_hub import hf_hub_download as get; get('MagnusKolsjo/svensk-fraktur-kraken', 'svensk_fraktur.mlmodel', local_dir='kraken-model', revision='d0b838733818208fea6323ebe46079a819f46c58')"
   kraken-env/bin/python -m lbocr.scans lines SCANS LINES --model kraken-model/svensk_fraktur.mlmodel --workers 4
   ```

   Two processor cores per worker are enough. With 4 workers on 8 cores it took 3 seconds per page.

4. Read the scans, in the environment with vLLM:

   ```sh
   PYTHONPATH=src python -m lbocr.fenrir.server http://localhost:8000 SCANS TEXTS --lines LINES --fast
   ```

   Without `--fast` it takes three readings of each page and checks doubtful letters, as on the Mac. Scans where Kraken found no lines are blank and get an empty text.

5. Write the PDF, with one page per scan in the order of their names:

   ```sh
   kraken-env/bin/python -m lbocr.scans pdf SCANS LINES TEXTS book.pdf
   ```

SCANS is a folder with the images of one book. Steps 3 and 4 can be stopped and repeated: they skip what is done. Scans that fail are listed and get no file.

Without `--lines`, step 4 works too, but only gives texts, and the model may invent a few words on an empty page.

## Word positions
Each word gets the place of the letters it matches in Kraken's own reading of the page. Words that Kraken did not find, mostly in large titles, are placed on the nearest free ink, so their boxes are less exact. We compared the PDF of the 75 benchmark pages with Tesseract's word boxes, for words that both found exactly once on a page:

| | Words compared | In place |
|---|---:|---:|
| Fraktur, 25 pages | 538 | 98.9% |
| Roman, 50 pages | 2,734 | 99.8% |

"In place" means on the right row, with at least half of the width in common.

`modal_app.py` is how we tested it, on GPUs rented from [Modal](https://modal.com).
