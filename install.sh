#!/bin/sh
# Install lbocr on a Mac with Apple Silicon. Options are passed to lbocr setup.
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${LBOCR_SOURCE:-$HERE}

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required. Install it first: https://brew.sh/" >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv with Homebrew …"
  brew install uv
fi
UV=$(command -v uv)

# Respect uv's configured executable directory instead of assuming ~/.local/bin.
BIN_DIR=$("$UV" tool dir --bin)
LBOCR="$BIN_DIR/lbocr"
TOOL_DIR=$("$UV" tool dir)
if [ -e "$LBOCR" ] || [ -L "$LBOCR" ] || [ -e "$TOOL_DIR/lbocr" ]; then
  echo "An lbocr command or tool environment already exists. Refusing to replace it." >&2
  echo "Check $LBOCR and $TOOL_DIR/lbocr before proceeding." >&2
  echo "To resume model setup, run: \"$LBOCR\" setup" >&2
  exit 1
fi
echo "Installing lbocr from $SRC …"
"$UV" tool install --python 3.12 "$SRC"
if ! "$UV" tool update-shell; then
  echo "Could not update PATH automatically. Add $BIN_DIR to your shell PATH." >&2
fi
# Alfred may not inherit the shell's uv configuration.
WORKFLOW_CONFIG_DIR="$HOME/Library/Application Support/lbocr"
mkdir -p "$WORKFLOW_CONFIG_DIR"
printf '%s\n' "$TOOL_DIR/lbocr/bin/python" > "$WORKFLOW_CONFIG_DIR/workflow-python-path"
"$LBOCR" setup "$@"

if [ -d "/Applications/Alfred 6.app" ]; then
  (cd "$HERE" && "$LBOCR" alfred --out "$HERE/lbocr.alfredworkflow")
fi
echo
echo "Done. Open a new terminal window, then try:  lbocr run --proof --pages 1-3 book.pdf"
