#!/usr/bin/env bash
# =============================================================================
#  bilingual_rag launcher (macOS / Linux)
#
#  Usage:
#      ./run.sh index
#      ./run.sh ask "How many parameters does Llama 2 have?"
#      ./run.sh serve
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT/.venv/bin/python"

if [[ ! -x "$PY" ]]; then
  echo "[bilingual_rag] .venv not found, falling back to python3 on PATH." >&2
  echo "Create it first:" >&2
  echo "    python3 -m venv .venv" >&2
  echo "    .venv/bin/python -m pip install -r requirements.txt" >&2
  PY="$(command -v python3)"
fi

export PYTHONUTF8=1
export PYTHONPATH="$ROOT"
exec "$PY" -m bilingual_rag.cli "$@"
