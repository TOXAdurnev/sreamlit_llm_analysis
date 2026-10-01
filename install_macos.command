#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "[1/3] Checking Python..."
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python was not found. Install Python 3.11 or newer from:"
  echo "https://www.python.org/downloads/macos/"
  exit 1
fi
python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' || {
  echo "Python 3.11 or newer is required."
  exit 1
}

VENV_DIR="$PWD/.venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  mkdir -p "$VENV_DIR" 2>/dev/null || true
  if ! touch "$VENV_DIR/.write-test" 2>/dev/null; then
    VENV_DIR="$HOME/Library/Application Support/LLMTableAnalyzer/venv"
    mkdir -p "$VENV_DIR"
  else
    rm -f "$VENV_DIR/.write-test"
  fi
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[2/3] Creating virtual environment at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
else
  echo "[2/3] Virtual environment already exists at $VENV_DIR."
fi

echo "[3/3] Installing dependencies..."
"$VENV_DIR/bin/python" -m pip install -r requirements.txt

echo
echo "Installation completed. Run start_macos.command"
