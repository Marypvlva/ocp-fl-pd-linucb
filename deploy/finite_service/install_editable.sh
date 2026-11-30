#!/usr/bin/env bash
set -euo pipefail
KIT_ROOT="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
cd "$KIT_ROOT"
if [[ -x .bootstrap/bin/uv ]]; then
  .bootstrap/bin/uv pip install --python .venv/bin/python --no-deps -e .
elif .venv/bin/python -m pip --version >/dev/null 2>&1; then
  .venv/bin/python -m pip install --no-deps -e .
else
  echo 'Existing .bootstrap/bin/uv or venv pip is required; preserve the current venv and restore its installer.' >&2
  exit 2
fi
