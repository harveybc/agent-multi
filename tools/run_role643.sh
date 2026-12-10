#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH=.:tools OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
dest=${XDG_STATE_HOME:-"$HOME/.local/state"}/agent-multi/643-h4
mkdir -p "$dest"
exec >>"$dest/supervisor.log" 2>&1
exec /var/tmp/discrete-sac-probe-venv/bin/python -u -m tools.role643_campaign "$dest" "${1:?secondary SSH alias}"
