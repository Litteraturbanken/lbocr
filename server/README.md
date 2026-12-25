# Fenrir on a GPU server
`lbocr` reads one page at a time on a Mac. For whole collections, the same model can run on an NVIDIA GPU with [vLLM](https://docs.vllm.ai), which reads many pages at once. The output is one text file per scan, without word positions or PDFs.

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

3. Read a folder of scans, from the folder with the repository:

   ```sh
   PYTHONPATH=src python -m lbocr.fenrir.server http://localhost:8000 SCANS TEXTS --fast
   ```

   Without `--fast` it takes three readings of each page and checks doubtful letters, as on the Mac. The command can be stopped and repeated: it skips scans that already have a text. Scans that fail are listed and get no file.

The server does not know which pages are blank. If the model repeats its instructions or writes only punctuation, as it can on covers, the file is left empty, but it may still invent a few words on an empty page. `lbocr` avoids this by asking Kraken first whether there is any text.

`modal_app.py` is how we tested it, on GPUs rented from [Modal](https://modal.com).
