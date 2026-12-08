#!/usr/bin/env bash
# A completed timing witness is not a trained base; never dispatch B0 from here.
set -euo pipefail
cd "$(dirname "$0")/.."
panel=${1:?provide the 619 selected61 directory}
h4=${2:?provide the 620 H4 directory}
out=${3:?provide an unused output directory}
mkdir "$out"
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
"$py" -m pytest -q tests/test_role621_plateau.py tests/test_role620_h4_manifest.py tests/test_role619_pit_inputs.py tests/test_role618_curve_review.py
"$py" -m tools.role621_future "$h4" "$out/FUTURE.json"
"$py" -m tools.role621_clock_source "$panel" "$out/CLOCK.json"
jq -e '.wavelet_mask_mismatches == 0 and .splits.fit.matches_runtime and .splits.monitor.matches_runtime' "$out/CLOCK.json" >/dev/null
"$py" -m tools.role621_quartet_witness "$h4" "$out/RESTORE.json"
"$py" -m tools.role621_epoch "$h4" "$out/EPOCH.json"
