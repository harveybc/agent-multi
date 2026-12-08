#!/usr/bin/env bash
# Offline prerequisite only: this driver never enqueues a model or a weekly refit.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=${1:?supply a new output directory}
python=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
spec=${SPEC:-"$HOME/.local/share/agent-multi/g3-producers354-20261114-r6/SPEC.json"}
h1=${H1:-/mnt/windows/experiment-logs/i6dmo/data-recovery-20261018/independent-hf-crosses/EURUSD_H1.parquet}
core=${CORE:-/var/tmp/fs-timing/admitted/eurusd.parquet}
"$python" -m pytest -q tests/test_role619_pit_inputs.py tests/test_role618_curve_review.py
"$python" -m tools.role619_pit_inputs --out "$dest" --spec "$spec" --h1 "$h1" --core "$core"
jq -e '.replay56_pass == true and .training_launched == false' "$dest/RESULT.json" >/dev/null
"$python" -m tools.role619_kalman_sensitivity --panel "$dest" --spec "$spec" --h1 "$h1" --core "$core" --out "$dest/KALMAN.json"
"$python" -m tools.role619_clock "$dest"
printf 'Input audit complete. D1 NOT certified; no GPU jobs dispatched.\n'
