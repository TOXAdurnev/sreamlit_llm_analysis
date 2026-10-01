#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

VENV_DIR="$PWD/.venv"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  VENV_DIR="$HOME/Library/Application Support/LLMTableAnalyzer/venv"
fi
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "The environment is not installed. Starting installation..."
  bash install_macos.command
  VENV_DIR="$PWD/.venv"
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    VENV_DIR="$HOME/Library/Application Support/LLMTableAnalyzer/venv"
  fi
fi

if ! "$VENV_DIR/bin/python" -c 'import streamlit, pandas, openai' >/dev/null 2>&1; then
  echo "Dependencies are missing or damaged. Starting installation..."
  bash install_macos.command
fi

PROJECTS_DIR="$PWD/projects"
mkdir -p "$PROJECTS_DIR" 2>/dev/null || true
if ! touch "$PROJECTS_DIR/.write-test" 2>/dev/null; then
  export LLM_TABLE_PROJECTS_DIR="$HOME/Library/Application Support/LLMTableAnalyzer/projects"
  mkdir -p "$LLM_TABLE_PROJECTS_DIR"
else
  rm -f "$PROJECTS_DIR/.write-test"
fi

echo "Open http://127.0.0.1:8501 if the browser does not open automatically."
echo "Press Control+C in this window to stop the application."
exec "$VENV_DIR/bin/python" -m streamlit run app.py \
  --server.address=127.0.0.1 \
  --server.port=8501 \
  --server.headless=false
