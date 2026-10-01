#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

find_python() {
  local candidate
  for candidate in python3.13 python3.14 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && \
      "$candidate" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)' >/dev/null 2>&1; then
      command -v "$candidate"
      return 0
    fi
  done
  return 1
}

echo "[1/4] Checking Python..."
PYTHON_EXE="$(find_python || true)"
if [[ -z "$PYTHON_EXE" ]]; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing Python 3.13 via Homebrew..."
    brew install python@3.13
    PYTHON_EXE="$(brew --prefix python@3.13)/bin/python3.13"
  else
    echo "Homebrew and supported Python were not found."
    echo "Install Python 3.13 from https://www.python.org/downloads/macos/"
    echo "or install Homebrew from https://brew.sh and run this file again."
    if command -v open >/dev/null 2>&1; then
      open "https://www.python.org/downloads/macos/" || true
    fi
    exit 1
  fi
fi

echo "Using $PYTHON_EXE."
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
  echo "[2/4] Creating virtual environment at $VENV_DIR..."
  "$PYTHON_EXE" -m venv "$VENV_DIR"
else
  echo "[2/4] Virtual environment already exists at $VENV_DIR."
fi

echo "[3/4] Updating package installer..."
"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel

echo "[4/4] Installing application dependencies..."
"$VENV_DIR/bin/python" -m pip install --only-binary=pyarrow -r requirements.txt

echo
echo "Installation completed. Run start_macos.command"
