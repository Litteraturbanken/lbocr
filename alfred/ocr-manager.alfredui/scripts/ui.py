"""Bridge between Alfred UI and the persistent local OCR queue."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from lbocr import config, queue, preview, window

DATA = Path(os.environ.get("alfred_workflow_data") or Path.home() / "Library/Application Support/Alfred/Workflow Data/se.lb.lbocr")
CACHE = Path(os.environ.get("alfred_workflow_cache") or Path.home() / "Library/Caches/com.runningwithcrayons.Alfred/Workflow Data/se.lb.lbocr")
UI_DIR = Path(__file__).resolve().parents[1]


def clear_previews(file=None):
    location = CACHE / "previews"
    if file is not None:
        location = location / hashlib.sha256(file.encode()).hexdigest()
    shutil.rmtree(location, ignore_errors=True)


def response(updates=None, variables=None, insert=None, remove=None, sheet=None):
    out = {}
    if variables is not None:
        out["variables"] = variables
    if remove:
        out["remove"] = {"ids": remove}
    if insert:
        out["insert"] = {"ids": insert}
    if updates:
        out["update"] = {"ids": updates}
    if sheet:
        out["sheet"] = sheet
    print(json.dumps(out, ensure_ascii=False))


def pending_arg(raw):
    try:
        value = json.loads(raw)
        if isinstance(value, list):
            return [str(item) for item in value]
    except (ValueError, TypeError):
        pass
    return [item for item in raw.replace("\n", "\t").split("\t") if item]


def page_updates(file, page=None):
    result = preview.render(Path(file), page, CACHE / "previews" / hashlib.sha256(file.encode()).hexdigest())
    pages = result["pages"]
    updates = {"file_name": {"text": Path(file).name}, "page_label": {"text": f"{pages[0]['number']}–{pages[-1]['number']} av {result['page_count']}"}}
    for i in range(3):
        updates[f"image{i}"] = {"image": {"type": "file", "src": pages[i]["image"]} if i < len(pages) else None}
        updates[f"zoom{i}"] = {"enabled": i < len(pages)}
    return updates, str(pages[0]["number"])


def review_transition(current):
    waiting = queue.incoming(DATA)
    first = waiting[0] if waiting else None
    if first and first["id"] == current:
        return {}, {}, None, None
    if not first:
        return ({"status": {"text": ""}}, {"review_id": "", "file": "", "page": "0"}, None, ["review"] if current else None)
    variables = {"review_id": first["id"], "file": first["file"], "page": "0"}
    updates = {"file_name": {"text": Path(first["file"]).name}, "proof": {"checked": False}, "engine": {"selected": config.default_engine()}, "status": {"text": f"{len(waiting)} verk att granska" if len(waiting) > 1 else ""}}
    try:
        pages, page = page_updates(first["file"])
        updates.update(pages)
        variables["page"] = page
    except Exception:
        updates["page_label"] = {"text": "Kan inte öppna PDF-filen"}
        for i in range(3):
            updates[f"image{i}"] = {"image": None}
            updates[f"zoom{i}"] = {"enabled": False}
    review_view = json.loads((UI_DIR / "review.json").read_text())
    return updates, variables, {"main": [review_view]} if not current else None, None


def run():
    command, *args = sys.argv[1:]
    if command == "init":
        clear_previews()
        window.mark_alive(DATA)
        queue.ensure_worker(DATA, CACHE)
        files = [Path(f) for f in pending_arg(args[0]) if Path(f).is_file() and Path(f).suffix.lower() == ".pdf"] if args else []
        if files:
            queue.add_incoming(DATA, files)
        updates, variables, insert, remove = review_transition("")
        response(updates, variables, insert=insert, remove=remove)
    elif command == "closed":
        clear_previews()
        window.mark_closed(DATA)
        response()
    elif command == "receive":
        files = [Path(f) for f in pending_arg(args[0])] if args else []
        if files:
            queue.add_incoming(DATA, files)
        response()
    elif command == "preview":
        file, page, delta = args
        start = int(page) + int(delta) if page.isdigit() and int(page) > 0 else None
        updates, current = page_updates(file, start)
        response(updates, {"page": current})
    elif command == "zoom":
        file, page, index = args
        number = int(page) + int(index)
        location = CACHE / "previews" / hashlib.sha256(file.encode()).hexdigest()
        image = preview.render_page(Path(file), number, location, width=1100)
        response(sheet={"id": "page_preview", "closeonescape": True, "root": {
            "type": "view", "layout": "border", "padding": 16, "spacing": 10,
            "constraints": {"size": {"width": 420, "height": 480}}, "components": [
                {"type": "label", "text": f"Sida {number}", "font": {"weight": "semibold"}, "constraints": {"region": "top"}},
                {"type": "imageview", "image": {"type": "file", "src": str(image), "size": {"width": 340}}, "resize": "fit", "constraints": {"region": "centre", "size": {"width": 380, "height": 400}}},
                {"type": "button", "text": "Stäng", "constraints": {"region": "bottom", "position": "right"}, "events": [{"triggers": "actioned", "action": {"type": "json", "src": {"sheet": {"close": "page_preview"}}}}]}
            ]}})
    elif command in {"add", "skip"}:
        ident = args[0] if args else ""
        if not ident:
            raise ValueError("Det finns inget verk att granska.")
        item = next((item for item in queue.incoming(DATA) if item["id"] == ident), None)
        if command == "add":
            engine, proof = args[1:]
            queue.accept_incoming(DATA, CACHE, ident, engine, proof.lower() in {"true", "1", "yes"})
        elif not queue.skip_incoming(DATA, ident):
            raise ValueError("Granskningen har ändrats; vänta tills fönstret uppdateras.")
        if item:
            clear_previews(item["file"])
        response()
    elif command == "toggle_pause":
        paused = not queue.is_paused(DATA)
        queue.set_paused(DATA, paused)
        if not paused:
            queue.ensure_worker(DATA, CACHE)
        response()
    elif command == "view":
        response({"queue_view": {"enabled": args[0] != "queue", "font": {"weight": "semibold" if args[0] == "queue" else "regular"}}, "history_view": {"enabled": args[0] != "history", "font": {"weight": "semibold" if args[0] == "history" else "regular"}}}, {"view": args[0], "revision": ""})
    elif command == "dismiss":
        if not args or not args[0]:
            raise ValueError("Välj ett jobb först.")
        queue.dismiss(DATA, args[0])
        response()
    elif command == "cancel":
        if not args or not args[0]:
            raise ValueError("Välj ett jobb först.")
        cancelled = queue.cancel(DATA, args[0])
        response({"status": {"text": "Avbrytning begärd." if cancelled else "Körningen håller redan på att avslutas."}})
    elif command in {"reveal", "openlog"}:
        ident = args[0] if args else ""
        job = next((j for j in queue.snapshot(DATA, CACHE) if j['id'] == ident), None)
        if not job:
            raise ValueError("Jobbet hittades inte.")
        if command == "openlog":
            if not Path(job["log"]).is_file():
                raise ValueError("Ingen logg finns ännu.")
            subprocess.Popen(["open", job["log"]])
        else:
            target = job.get("results", {}).get("pdf") if job["state"] == "done" else job["file"]
            if not target:
                raise ValueError("Ingen fil finns att visa.")
            subprocess.Popen(["open", "-R", target])
        response()
    elif command == "pulse":
        window.mark_alive(DATA)
        view = args[0] if args else "queue"
        jobs = queue.snapshot(DATA, CACHE)
        paused = queue.is_paused(DATA)
        cutoff = time.time() - 7200
        terminal = {"done", "failed", "cancelled"}
        if view == "history":
            jobs = [j for j in jobs if j['state'] in terminal]
        else:
            jobs = [j for j in jobs if j['state'] not in terminal or (not j.get('dismissed') and (not j.get('finished') or j['finished'] >= cutoff))]
        states = {"queued": "Väntar", "running": "Pågår", "done": "Klar", "failed": "Misslyckades", "cancelled": "Avbruten"}
        rows = []
        for index, job in enumerate(jobs):
            done, total = job.get('page', 0), job.get('pages', 0)
            status = "Pausad" if job.get('paused') else "Pausar efter aktuell sida" if paused and job['state'] == "running" else states.get(job['state'], job['state'])
            if job['state'] == 'running' and total:
                status += f" · {done} av {total} sidor"
            bar_state = "paused" if job['state'] == "running" and job.get('paused') else {"running": "running", "done": "done", "failed": "failed", "cancelled": "queued", "queued": "queued"}.get(job['state'], "queued")
            row = {"uid": job['id'], "job_row.background": "windowBackgroundColor" if index % 2 == 0 else "controlBackgroundColor", "title.text": Path(job['file']).name, "job_state.text": status, "cancel_run.hidden": job['state'] != 'running', "cancel_wait.hidden": job['state'] != 'queued', "dismiss_job.hidden": job['state'] not in terminal or view == "history", "open_log.enabled": Path(job['log']).is_file()}
            for name in ("running", "done", "failed", "queued", "paused"):
                row[f"bar_{name}.hidden"] = name != bar_state
                row[f"bar_{name}.progress"] = 1 if job['state'] == "done" else done / total if total else 0
            rows.append(row)
        revision = hashlib.sha256(json.dumps([view, rows], sort_keys=True).encode()).hexdigest()
        updates = {"pause_button": {"image": {"type": "symbol", "src": "play.fill" if paused else "pause.fill"}, "tooltip": "Återuppta kön" if paused else "Pausa efter aktuell sida", "accessibility": {"label": "Återuppta kön" if paused else "Pausa kön"}}}
        if len(args) < 2 or args[1] != revision:
            updates["job_list"] = {"data": {"type": "basic", "src": rows}}
        current = args[2] if len(args) > 2 else ""
        review_updates, review_vars, insert, remove = review_transition(current)
        updates.update(review_updates)
        review_vars["revision"] = revision
        response(updates, review_vars, insert=insert, remove=remove)
    else:
        raise ValueError("Unknown action")


try:
    run()
except Exception as exc:
    response({"status": {"text": str(exc)}})
