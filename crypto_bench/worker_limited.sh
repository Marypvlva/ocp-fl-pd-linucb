#!/usr/bin/env bash
set -euo pipefail
KIT_ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$KIT_ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$(uname -s)" != Linux ]]; then
  echo 'This resource wrapper is for isolated Linux qualification.' >&2
  exit 2
fi
# Two client processes on each worker: <= 2 * 700 MiB virtual address space.
ulimit -v 716800
KIT_CPU="$(.venv/bin/python -c 'import os; print(min(os.sched_getaffinity(0)))')"
exec taskset -c "$KIT_CPU" .venv/bin/python "$@"
