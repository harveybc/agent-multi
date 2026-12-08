#!/usr/bin/env bash
# Historical CPU witnesses; do not use a diagnostic batch as a fitted model.
set -euo pipefail
cd "$(dirname "$0")/.."
panel=${1:?supply the repaired 619 panel directory}
out=${2:?supply a new result directory}
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
"$py" -m pytest -q tests/test_role620_h4_manifest.py tests/test_role619_pit_inputs.py tests/test_role618_curve_review.py
"$py" -m tools.role620_h4_manifest "$panel" "$out"
"$py" -m tools.role620_gradient_probe "$out"
"$py" -m tools.role620_label_replay "$out"
