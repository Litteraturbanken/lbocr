"""Receive PDF arguments from an Alfred File Action."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lbocr import queue, window


def main(args):
    root = Path(os.environ.get('alfred_workflow_data') or Path.home() / 'Library/Application Support/Alfred/Workflow Data/se.lb.lbocr')
    executable = Path(os.environ.get('LBOCR_ALFRED_UI_EXECUTABLE') or '/Applications/Alfred 6.app/Contents/Alfred UI/Alfred UI.app/Contents/MacOS/Alfred UI')
    queue.add_incoming(root, [Path(arg) for arg in args])
    window.ensure_open(root, Path(__file__).resolve().parent / 'ocr-manager.alfredui', executable)


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (OSError, ValueError) as exc:
        print(f'Could not open OCR window: {exc}', file=sys.stderr)
        sys.exit(1)
