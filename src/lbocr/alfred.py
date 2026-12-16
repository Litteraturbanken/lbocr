"""Build lbocr.alfredworkflow: Alfred File Actions that run `lbocr run` on selected PDFs."""

from __future__ import annotations

import plistlib
import shlex
import shutil
import sys
import uuid
import zipfile
from pathlib import Path

from . import __version__, config

REPO_URL = "https://github.com/Litteraturbanken/lbocr"

RUN_SCRIPT = """\
LBOCR={exe}
[ -x "$LBOCR" ] || LBOCR="$HOME/.local/bin/lbocr"
if [ ! -x "$LBOCR" ]; then
  osascript -e 'display notification "lbocr is not installed (see the workflow description)" with title "lbocr"'
  exit 1
fi
args=(run --engine {engine} --notify --long-s "${{long_s:-keep}}")
[ "${{make_proof:-1}}" = "1" ] && args+=(--proof)
[ "{engine}" = "swe19" ] && args+=(--swe19-size "${{swe19_size:-8b}}")
mkdir -p "$HOME/Library/Logs"
nohup "$LBOCR" "${{args[@]}}" "$@" >> {log} 2>&1 &
"""

README = """\
Select one or more PDFs in Finder (or Alfred's file navigation), open Alfred's File Actions
(⌥⌘\\ by default, or → on a file in Alfred) and pick:

  • OCR fraktur (Kraken)        for blackletter books
  • OCR roman type (Swe19centOCR) for antiqua / roman type

The job runs in the background. You get a notification when it starts and when it is done,
and Finder shows the result: <name>.ocr-<engine>.pdf next to the original, plus
<name>.proof-<engine>.pdf with the recognised text in black on white.

Keyword "ocrlog" opens the log.

Workflow variables ([x] button, top right):
  make_proof  1 = also write the proof PDF, 0 = don't
  swe19_size  8b (better) or 2b (faster, less memory)
  long_s      keep | normalize (ſ written as s, for searching) | restore

The command line tool must be installed first: see """ + REPO_URL


def _uid() -> str:
    return str(uuid.uuid4()).upper()


def _file_action(uid: str, name: str, subtext: str) -> dict:
    return {"uid": uid, "type": "alfred.workflow.trigger.action", "version": 1,
            "config": {"acceptsfiles": True, "acceptsmulti": 1, "acceptstext": False,
                       "acceptsurls": False, "filetypes": ["com.adobe.pdf"],
                       "name": name, "subtext": subtext}}


def _script(uid: str, script: str) -> dict:
    return {"uid": uid, "type": "alfred.workflow.action.script", "version": 2,
            "config": {"concurrently": True, "escaping": 0, "script": script,
                       "scriptargtype": 1, "scriptfile": "", "type": 0}}


def _link(dest: str) -> list[dict]:
    return [{"destinationuid": dest, "modifiers": 0, "modifiersubtext": "", "vitoclose": False}]


def info_plist() -> dict:
    exe = shutil.which("lbocr") or str(Path(sys.argv[0]).resolve())
    log = shlex.quote(str(config.LOG_FILE))
    objects, connections, uidata = [], {}, {}
    actions = [("fraktur", "OCR fraktur (Kraken)", "Blackletter → new text layer"),
               ("swe19", "OCR roman type (Swe19centOCR)", "Antiqua → new text layer")]
    for row, (engine, name, sub) in enumerate(actions):
        a, s = _uid(), _uid()
        objects += [_file_action(a, name, sub),
                    _script(s, RUN_SCRIPT.format(exe=shlex.quote(exe), engine=engine, log=log))]
        connections[a] = _link(s)
        uidata[a] = {"xpos": 50, "ypos": 50 + row * 150}
        uidata[s] = {"xpos": 300, "ypos": 50 + row * 150}
    k, s = _uid(), _uid()
    objects += [{"uid": k, "type": "alfred.workflow.input.keyword", "version": 1,
                 "config": {"argumenttype": 2, "keyword": "ocrlog", "subtext": str(config.LOG_FILE),
                            "text": "Open the lbocr log", "withspace": False}},
                _script(s, f"touch {log}; open {log}")]
    connections[k] = _link(s)
    uidata[k] = {"xpos": 50, "ypos": 350}
    uidata[s] = {"xpos": 300, "ypos": 350}
    return {
        "bundleid": "se.litteraturbanken.lbocr", "category": "Tools", "connections": connections,
        "createdby": "Litteraturbanken", "description": "Re-OCR scanned PDFs with Kraken or Swe19centOCR",
        "disabled": False, "name": "lbocr", "objects": objects, "readme": README, "uidata": uidata,
        "variables": {"make_proof": "1", "swe19_size": "8b", "long_s": "keep"},
        "variablesdontexport": [], "version": __version__, "webaddress": REPO_URL,
    }


def build(out: Path | None = None) -> Path:
    out = out or (config.HOME / "lbocr.alfredworkflow")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("info.plist", plistlib.dumps(info_plist()))
    return out
