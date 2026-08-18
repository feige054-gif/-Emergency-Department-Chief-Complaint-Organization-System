#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -f ".env" ]; then
  set -a
  . ".env"
  set +a
fi

APP_HOST="${APP_HOST:-127.0.0.1}"
APP_PORT="${APP_PORT:-8000}"

if ./.venv/bin/python -c "import fastapi, uvicorn, httpx" >/dev/null 2>&1; then
  PYTHON_BIN="./.venv/bin/python"
else
  echo "FastAPI dependencies are not installed."
  echo "Run: /home/ct/碩論/er_cc_system/.venv/bin/python -m pip install -r /home/ct/碩論/er_cc_system/requirements.txt"
  exit 1
fi

exec "${PYTHON_BIN}" -m uvicorn app:app --host "${APP_HOST}" --port "${APP_PORT}" --reload
