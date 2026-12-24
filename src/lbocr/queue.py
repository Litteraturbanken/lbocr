"""Persistent local OCR queue, independent of the client window."""

from __future__ import annotations

import calendar
import datetime
import fcntl
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import config


class QueueConnection(sqlite3.Connection):
    """Close connections after each transaction, including on errors."""

    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def connect(root: Path) -> sqlite3.Connection:
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "queue.sqlite3", timeout=30, factory=QueueConnection)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, file TEXT NOT NULL, engine TEXT NOT NULL, proof INTEGER NOT NULL, state TEXT NOT NULL, created REAL NOT NULL, cancel INTEGER NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '')")
    columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
    if "finished" not in columns:
        db.execute("ALTER TABLE jobs ADD COLUMN finished REAL")
        db.execute("UPDATE jobs SET finished=? WHERE state IN ('done','failed','cancelled')", (time.time(),))
    if "dismissed" not in columns:
        db.execute("ALTER TABLE jobs ADD COLUMN dismissed INTEGER NOT NULL DEFAULT 0")
    db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS incoming (id TEXT PRIMARY KEY, file TEXT NOT NULL, added REAL NOT NULL)")
    db.commit()
    return db


def enqueue(root: Path, cache: Path, files: list[Path], engine: str, proof: bool) -> list[str]:
    if engine not in config.ENGINES:
        raise ValueError("Invalid OCR engine")
    files = [p.expanduser().resolve() for p in files]
    if not files or any(not p.is_file() or p.suffix.lower() != ".pdf" for p in files):
        raise ValueError("Select one or more existing PDF files")
    ids = [uuid.uuid4().hex for _ in files]
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with (root / "start.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        with connect(root) as db:
            db.executemany("INSERT INTO jobs(id,file,engine,proof,state,created) VALUES(?,?,?,?,?,?)", [(ident, str(path), engine, int(proof), "queued", time.time()) for ident, path in zip(ids, files)])
        _spawn_worker(root, cache)
    return ids


def add_incoming(root: Path, files: list[Path]) -> list[str]:
    paths = [path.expanduser().resolve() for path in files]
    if not paths or any(not path.is_file() or path.suffix.lower() != ".pdf" for path in paths):
        raise ValueError("Select one or more existing PDF files")
    ids = [uuid.uuid4().hex for _ in paths]
    with connect(root) as db:
        db.executemany("INSERT INTO incoming(id,file,added) VALUES(?,?,?)", [(ident, str(path), time.time()) for ident, path in zip(ids, paths)])
    return ids


def incoming(root: Path) -> list[dict]:
    with connect(root) as db:
        return [dict(row) for row in db.execute("SELECT id,file FROM incoming ORDER BY rowid")]


def skip_incoming(root: Path, ident: str) -> bool:
    with connect(root) as db:
        return bool(db.execute("DELETE FROM incoming WHERE id=? AND id=(SELECT id FROM incoming ORDER BY rowid LIMIT 1)", (ident,)).rowcount)


def accept_incoming(root: Path, cache: Path, ident: str, engine: str, proof: bool) -> str:
    if engine not in config.ENGINES:
        raise ValueError("Invalid OCR engine")
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with (root / "start.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        with connect(root) as db:
            db.execute("BEGIN IMMEDIATE")
            item = db.execute("SELECT id,file FROM incoming ORDER BY rowid LIMIT 1").fetchone()
            if not item or item["id"] != ident:
                raise ValueError("The review item has changed; refresh the window")
            if not Path(item["file"]).is_file():
                raise ValueError("The selected PDF no longer exists")
            job = uuid.uuid4().hex
            db.execute("INSERT INTO jobs(id,file,engine,proof,state,created) VALUES(?,?,?,?,?,?)", (job, item["file"], engine, int(proof), "queued", time.time()))
            db.execute("DELETE FROM incoming WHERE id=?", (ident,))
        _spawn_worker(root, cache)
    return job


def _spawn_worker(root: Path, cache: Path) -> None:
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.Popen([sys.executable, "-m", "lbocr.queue", "worker", str(root), str(cache)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True, env=env)


def ensure_worker(root: Path, cache: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with (root / "start.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        with connect(root) as db:
            pending = db.execute("SELECT 1 FROM jobs WHERE state IN ('queued','running') LIMIT 1").fetchone()
        if pending:
            _spawn_worker(root, cache)


def set_paused(root: Path, paused: bool) -> None:
    with connect(root) as db:
        db.execute("INSERT INTO settings(key,value) VALUES('paused',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", ("1" if paused else "0",))


def is_paused(root: Path) -> bool:
    with connect(root) as db:
        row = db.execute("SELECT value FROM settings WHERE key='paused'").fetchone()
        return bool(row and row[0] == "1")


def wait_if_paused(root: Path, status: dict, write_status) -> None:
    while is_paused(root):
        if not status.get("paused"):
            status["paused"] = True
            write_status()
        time.sleep(0.5)
    if status.pop("paused", False):
        write_status()


def cleanup(root: Path, cache: Path, now: float | None = None) -> None:
    current = datetime.datetime.fromtimestamp(time.time() if now is None else now, datetime.timezone.utc)
    year, month = current.year, current.month - 1
    if month == 0:
        year, month = year - 1, 12
    cutoff = current.replace(year=year, month=month, day=min(current.day, calendar.monthrange(year, month)[1])).timestamp()
    with connect(root) as db:
        rows = db.execute("SELECT id FROM jobs WHERE state IN ('done','failed','cancelled') AND finished IS NOT NULL AND finished <= ?", (cutoff,)).fetchall()
        for row in rows:
            ident = row["id"]
            try:
                if uuid.UUID(hex=ident).hex != ident:
                    continue
                for suffix in (".log", ".status.json"):
                    (cache / (ident + suffix)).unlink(missing_ok=True)
            except (OSError, ValueError, AttributeError):
                continue
            db.execute("DELETE FROM jobs WHERE id=? AND state IN ('done','failed','cancelled')", (ident,))


def cancel(root: Path, ident: str) -> bool:
    with connect(root) as db:
        return bool(db.execute("UPDATE jobs SET cancel=1, dismissed=1, finished=CASE WHEN state='queued' THEN ? ELSE finished END, state=CASE WHEN state='queued' THEN 'cancelled' ELSE state END WHERE id=? AND state IN ('queued','running') AND cancel=0", (time.time(), ident)).rowcount)


def begin_publication(root: Path, ident: str) -> None:
    """Atomically choose between cancellation and publishing the finished job."""
    with connect(root) as db:
        changed = db.execute("UPDATE jobs SET cancel=-1 WHERE id=? AND state='running' AND cancel=0", (ident,)).rowcount
    if not changed:
        raise KeyboardInterrupt("Job cancelled before publication")


def dismiss(root: Path, ident: str) -> None:
    with connect(root) as db:
        db.execute("UPDATE jobs SET dismissed=1 WHERE id=? AND state IN ('done','failed','cancelled')", (ident,))


def snapshot(root: Path, cache: Path) -> list[dict]:
    cleanup(root, cache)
    with connect(root) as db:
        jobs = [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY created DESC")]
    for job in jobs:
        try:
            job.update(json.loads((cache / f"{job['id']}.status.json").read_text()))
        except (OSError, ValueError):
            pass
        job["log"] = str(cache / f"{job['id']}.log")
    return jobs


def worker(root: Path, cache: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with (root / "worker.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        cleanup(root, cache)
        with connect(root) as db:
            db.execute("UPDATE jobs SET state='failed',finished=?,message='Worker stopped unexpectedly' WHERE state='running'", (time.time(),))
        while True:
            if is_paused(root):
                time.sleep(1)
                continue
            with connect(root) as db:
                job = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created LIMIT 1").fetchone()
                if job is None:
                    with (root / "start.lock").open("a") as guard:
                        fcntl.flock(guard, fcntl.LOCK_EX)
                        if db.execute("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1").fetchone() is None:
                            fcntl.flock(lock, fcntl.LOCK_UN)
                            return
                    continue
                if db.execute("UPDATE jobs SET state='running' WHERE id=? AND state='queued'", (job['id'],)).rowcount != 1:
                    continue
            ident = job['id']
            status = cache / f"{ident}.status.json"
            cmd = [sys.executable, "-m", "lbocr.cli", "run", "--engine", job['engine'], "--status-file", str(status), "--queue-root", str(root), "--queue-job", ident]
            if job['proof']:
                cmd.append("--proof")
            cmd.append(job['file'])
            with (cache / f"{ident}.log").open("a", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                interrupted = False
                while proc.poll() is None:
                    with connect(root) as db:
                        row = db.execute("SELECT cancel FROM jobs WHERE id=?", (ident,)).fetchone()
                    if row and row['cancel'] == 1 and not interrupted:
                        try:
                            os.killpg(proc.pid, signal.SIGINT)
                            interrupted = True
                        except ProcessLookupError:
                            pass
                    time.sleep(0.5)
                code = proc.wait()
            with connect(root) as db:
                row = db.execute("SELECT cancel FROM jobs WHERE id=?", (ident,)).fetchone()
                cancelled = interrupted or bool(row and row["cancel"] == 1)
                db.execute("UPDATE jobs SET state=?,finished=?,message=? WHERE id=?", ("done" if code == 0 else "cancelled" if cancelled else "failed", time.time(), "" if code == 0 or cancelled else f"OCR exited with status {code}; see log", ident))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
