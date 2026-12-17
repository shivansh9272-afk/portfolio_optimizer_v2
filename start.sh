#!/usr/bin/env bash
# Wealthly launcher for macOS / Linux: creates .venv and installs the
# requirements on first run, then starts the app.
# Usage: ./start.sh [--synthetic] [--port 8080] [--no-browser]
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
if [ ! -f .venv/bin/installed.ok ]; then
  echo "Installing requirements (first run downloads PyTorch - allow a few minutes) ..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/bin/installed.ok
fi
exec .venv/bin/python run.py "$@"
