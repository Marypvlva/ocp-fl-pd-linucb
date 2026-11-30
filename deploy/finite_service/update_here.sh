#!/usr/bin/env bash
set -euo pipefail
cd /opt/research/ocp-fl-pd-linucb
# Run only after stopping existing experiments at a settled round boundary.
git diff --quiet
git diff --cached --quiet
git fetch origin tag v0.10.0-rc.1
git switch --detach v0.10.0-rc.1
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m adaptive_planning.experiment_kit readiness --require-chrony
