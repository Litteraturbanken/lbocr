#!/bin/sh
# Install lbocr on a Mac with Apple Silicon.
#   From a clone:   ./install.sh
#   Options are passed on to `lbocr setup`, e.g.  ./install.sh --swe19 2b
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${LBOCR_SOURCE:-$HERE}

if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "Installing uv (Python package manager) …"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV=$(command -v uv || echo "$HOME/.local/bin/uv")

echo "Installing lbocr from $SRC …"
"$UV" tool install --python 3.12 --force "$SRC"
"$UV" tool update-shell >/dev/null 2>&1 || true

LBOCR="$HOME/.local/bin/lbocr"
"$LBOCR" setup "$@"

if [ -d "/Applications/Alfred 5.app" ] || [ -d "/Applications/Alfred 4.app" ]; then
  "$LBOCR" alfred
fi
echo
echo "Done. Open a new terminal window, then try:  lbocr run --proof --pages 1-3 book.pdf"
