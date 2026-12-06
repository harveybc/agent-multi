#!/bin/bash
set -eu
root="$HOME/.local/share/role568-queue"
case "$1" in
  7) match="RTX 5090" ;;
  31) match="RTX 5070 Ti" ;;
  *) exit 2 ;;
esac
gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' -v m="$match" 'index($1,m){print $2}')
[[ $gpu == GPU-* && $gpu != *$'\n'* ]]
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$root/runtime" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /var/tmp/discrete-sac-probe-venv/bin/python -u "$root/role568_worker.py" "$root" "$1"
