# How the AI transcriptions were made

Most fraktur pages in [fenrir-ocr-data](https://huggingface.co/datasets/litteraturbanken/fenrir-ocr-data) were transcribed by AI models, and no person has proofread them. This page has the instructions they were given. Asking the same models again gives similar text, not the same text, so start from the published transcriptions if you want to repeat the training.

## The steps

1. **First reading.** Claude Opus 5.5 read every page.
2. **Second reading.** Claude Sonnet 5.6, OpenAI's Codex or both read the page again without seeing the first reading.
3. **Disputes.** Where two readings differed, two separate judges compared both with an enlarged scan, without knowing which model had written which. Their verdict counts only if they agreed.
4. **Checked lines.** As a rule, a line has `checked: true` if separate readings agreed on it or a dispute was settled. The other lines keep the best reading we have, but are not trained on.
5. **Long s.** The readers wrote s for ſ. We put ſ back afterwards with [Kraken's fraktur model](https://huggingface.co/MagnusKolsjo/svensk-fraktur-kraken), which tells the two letters apart (`long_s` in `src/lbocr/align.py`).
6. **Hyphens.** The double hyphen of fraktur is written as "-".

Exceptions:

- **Plays:** the readings were also compared with Litteraturbanken's e-texts.
- **Mellin:** the text is the proofread e-text, and a line is checked if two AI readings agree with it.
- **Stiernman:** Codex made the first two readings, and Sonnet a third.
- **Språkbanken Text's pages:** transcribed by people, including ſ. No AI was involved.
- **Roman type:** Litteraturbanken's proofread e-texts.

On pages with a known text, hidden among the others, Sonnet made 0.65–1.12% character errors. A mistake that all readers share is not found by this method.

## First reading: Claude Opus

```text
Transcribe this scanned historic Swedish page exactly, including folio, running title,
marginalia, signatures and catchwords, in reading order. Preserve historical spelling, punctuation,
case, numbers, printed hyphens, and line breaks. Render long s as s, retain ß, use ä and ö for
a and o with superscript e. Do not silently correct errors, modernize, expand, or translate.
Return only the transcription in plain text. No markdown, commentary, or explanation.
```

## Second reading: Claude Sonnet

```text
Blind OCR of historic Swedish print. By eye only, using the Read tool on each image.

Folder: {folder}
Pages, in this order: {pages}

For each page, transcribe the printed page exactly, including folio, running title, marginalia, signatures and catchwords, in reading order, keeping the printed line breaks (one output line per printed line). Preserve historical spelling, printed errors, punctuation, case, numbers and printed hyphens. Do not correct, modernize, expand or translate.
- Long s is written s. Keep ß. a/o with a small superscript e are ä/ö; a with a ring is å. Look at the mark itself, not at what the word should be.
- Slash versus comma: blackletter text often uses a short slanted stroke (virgule) as its comma. Write it as / every time, however short it is. Write , only for a mark with a round head and curved tail, as in roman type. Many pages contain both.
- Keep I/J, i/j, u/v, f/s, single/double consonants as printed. A printed double hyphen (⸗ or =) at a line end or in a compound is written -.
- Leave out ornaments, rules and decorative rows, handwriting, stamps, show-through, and fragments of the facing page. Two full pages in one scan: left page first, then right.
- Put every marginal note, reference or speaker name set apart from the text block on a line of its own, never joined to the text line it stands beside. If it is in the left margin, write it directly before that text line; if it is in the right margin, directly after.
- Write [unclear] for a word or part you cannot read. Never guess from context.
- A page with no printed text: write only [blank].

Working method: read one page image per message. Write its transcription with the Write tool to {folder}/ID.txt (for example {first}.txt) in the same message in which you Read the next image. Do not re-read or re-verify finished pages, and keep the same care on the last page as on the first. Plain text files only, no commentary.
Rules: open no files other than the listed images, do not search or list the disk, run no commands or OCR software, use no web, start no agents.
Final reply: only the exact model ID you are running as and the number of files written.
```

The line about marginal notes was added after the first 31 batches.

## Second reading: Codex

```text
For job NN only use samples/next/blind/NN/scan.png and your own output. No other sources, references, OCR, Claude, networks, messages or training. No delegation except if explicitly assigned a group. Open the scan visually with view_image. Inspect native enlarged details as needed. Transcribe the printed Swedish page faithfully in reading order, retaining every physical line including headings, signatures, folios and catchwords, omitting adjacent-page fragments. Preserve spelling and printed errors, capitals, punctuation, / vs comma, å/ä, I/J, s vs f, long ſ, hyphens. Mark illegible spans [unclear]. Do not modernize. Save only samples/next/blind/NN/reply.json as UTF-8 JSON with fields text (string with newlines, empty only if blank), blind (true), note (string), scan (SHA256 of scan.png). Verify it reads back. Return job number and line count only to coordinator.
```

For Stiernman:

```text
Blind Swedish Fraktur OCR. Only access samples/stiernman/jobs/NN/ for your assigned two-digit NN. Read every numbered JPEG with view_image, zoom locally when needed. Never consult text, OCR, other workers or neighboring batches. Write one UTF-8 same-number.txt immediately per image, preserving physical lines and reading order including folios, headings, marginal words on corresponding lines, signatures, catchwords. Omit handwriting, bleed-through and facing-page fragments. Preserve spelling, printed errors, punctuation, ß, w/v, I/J, å/ä, accents and slash versus comma. Put one space on each side of a standalone printed virgule between words, none at line boundaries. Fold ſ to s and double line-end hyphen to -. No modernization or guesses. Use [unclear] for doubtful or cut spans, [blank] for no print. No network, Claude, training, unrelated files or commits. Never overwrite saved readings. 
Each batch gets 21 or 22 jpgs progressively. After processing available scans, check for DONE in your folder. If missing, use a shell wait loop for next image or DONE, up to 900 seconds, with yield_time_ms 30000 and poll session to completion. Do not exit early. Once DONE and all jpgs transcribed report count and caveats in one sentence. If blocked report precisely. Do not delegate.
```

## Judges: Claude Sonnet

```text
You are checking disputed lines in transcriptions of old Swedish, Latin and German prints (1600s-1700s, mostly fraktur). For each line there are two readings, A and B, in random order. Neither source is more reliable than the other. Decide which one matches the print.

Folder: {folder}
1. Read items{turn}.json. It lists pages. Each page has "images" (enlarged, overlapping sections of one scan, top to bottom; on two-page spreads the left half first) and "lines" to check. "before" and "after" are the neighbouring lines and help you find the place.
2. For each page, view its images with the Read tool, find each line and compare A and B with the print letter by letter, wherever they differ.
3. Write {folder}/answers{turn}.json: one JSON object with every line code as a key, and as value
   - "A" or "B" if that reading matches the print exactly in its letters and digits,
   - {"text": "..."} with the full corrected line if neither does,
   - "same" if A and B differ only in capital I versus J, spacing or punctuation,
   - null if the print is unclear, the line can't be found, or you can't tell.

Rules:
- Judge by the shapes in the print, not by what would be normal or correct Swedish. Printers' errors and old spelling stay as printed.
- Look closely at å/ä/a/ö/o, f and long s, n/u, c/e, r/t, k/t, capital letters, and digits.
- Long s and round s count as the same letter. Ignore spaces, line-end hyphen style, and slash versus comma.
- Fraktur prints capital I and J with the same shape. If that is the only difference, answer "same".
- Do not guess: null is better than a coin flip.
- Use only the Read tool on the files named above and the Write tool for the answers. Run no commands, list no folders, and open no other file, in particular no other answers file and no key.
- Work through all pages. Reply with only your model ID and the number of lines answered.
```

## Judges: Codex

Judge A saw the alternatives. Judge B saw only the scan.

```text
For each assigned CODE use samples/next/panels/CODE/ROLE.json, overview.jpg and the enlarged y*-x*.jpg scans ONLY. The overview establishes reading order. Visually inspect each disputed physical line on enlarged scan crops (offsets in filename, 1.5x). Use view_image. All lines are numbered in context. Undisputed lines are anchors. A sees alternatives at disputed lines and picks or corrects the complete printed line. B sees null at disputed lines and must transcribe those lines independently, blind to candidates and A's choice. Do not copy questionable text. Retain printed errors, historical spelling and case, å/ä, I/J, s/ſ/f, / vs commas, punctuation, line-end hyphens, folios, catchwords. Omit purely decorative marks. If alignment, extent, or reading is uncertain abstain with null. Never insert an extra line into an existing line. No OCR tools or other sources.
```
