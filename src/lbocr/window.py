"""Coordinate one external Alfred UI window without losing incoming PDFs."""

import fcntl
import os
import subprocess
import time
from pathlib import Path

HEARTBEAT_SECONDS = 12
UPDATE_SECONDS = 4


def mark_alive(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'ui.heartbeat'
    try:
        if time.time() - path.stat().st_mtime < UPDATE_SECONDS:
            return
    except FileNotFoundError:
        pass
    path.touch()


def mark_closed(root: Path) -> None:
    (root / 'ui.heartbeat').unlink(missing_ok=True)


def _window_running() -> bool:
    # The Alfred UI app includes its package path in its process arguments.
    pattern = r"Alfred UI[.]app/Contents/MacOS/Alfred UI.*ocr-manager[.]alfredui"
    try:
        return subprocess.run(['/usr/bin/pgrep', '-f', pattern], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0
    except OSError:
        return False


def ensure_open(root: Path, ui: Path, executable: Path) -> bool:
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'ui-launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        heartbeat = root / 'ui.heartbeat'
        if _window_running():
            return False
        try:
            if time.time() - heartbeat.stat().st_mtime < HEARTBEAT_SECONDS:
                return False
        except FileNotFoundError:
            pass
        if not executable.is_file():
            raise FileNotFoundError(f'Alfred UI executable not found: {executable}')
        if not ui.is_dir():
            raise FileNotFoundError(f'Alfred UI package not found: {ui}')
        subprocess.Popen([str(executable), str(ui)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        # Avoid launching duplicates while the newly started window initializes.
        heartbeat.touch()
        return True
