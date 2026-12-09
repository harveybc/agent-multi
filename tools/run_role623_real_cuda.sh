#!/usr/bin/env bash
# Offline one-epoch timing and restart witness. Never dispatches qualification.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
join_all() {
    local rc=0 p
    for p in "$@"; do wait "$p" || rc=1; done
    return "$rc"
}
fit() {
    CUDA_VISIBLE_DEVICES=$1 "$py" -m tools.role622_restart "$src" "$out/$3" "$3" "$mode" --real-cuda --expect-gpu "$2"
}
if [[ ${1:-} == worker ]]; then
    src=$2 out=$3 mode=$4
    fit 0 5090 CLOSE_SELL > "$out/$mode-close_sell.log" 2>&1 & a=$!
    fit 1 5070 CLOSE_BUY > "$out/$mode-close_buy.log" 2>&1 & b=$!
    join_all "$a" "$b"
    if [[ $mode == resume ]]; then CUDA_VISIBLE_DEVICES='' "$py" -m tools.role623_weights "$out" CLOSE_BUY CLOSE_SELL; fi
    exit
fi
src=$(realpath "${1:?sealed role622 replica on each machine}")
dual=${DUAL_HOST:?dual GPU machine}
cpu=${CPU_HOST:?CPU audit machine}
out=$(mktemp -d /var/tmp/role623.XXXXXX)
echo "Output: $out"
start=$(date +%s)
stage() {
    ssh -oBatchMode=yes -oConnectTimeout=8 "$1" "mkdir -m 700 $out && mkdir $out/src && cp -a $src/src/. $out/src/" &&
    rsync -a tools/role622_restart.py tools/run_role623_real_cuda.sh tools/role623_check.py tools/role623_weights.py "$1:$out/src/tools/"
}
stage "$dual" > "$out/stage-dual.log" 2>&1 & d=$!
stage "$cpu" > "$out/stage-cpu.log" 2>&1 & c=$!
join_all "$d" "$c"
ssh "$cpu" "cd $out/src && CUDA_VISIBLE_DEVICES='' PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $py -m tools.role623_check audit $src $out" > "$out/audit.log" 2>&1 & audit=$!
for mode in reference resume; do
    ssh "$dual" "bash $out/src/tools/run_role623_real_cuda.sh worker $src $out $mode" > "$out/$mode-dual.log" 2>&1 & d=$!
    (fit 0 4070 OPEN_BUY && fit 0 4070 OPEN_SELL) > "$out/$mode-open.log" 2>&1 & o=$!
    join_all "$d" "$o"
    if [[ $mode == resume ]]; then
        CUDA_VISIBLE_DEVICES='' "$py" -m tools.role623_weights "$out" OPEN_BUY OPEN_SELL
        rsync -a --include='/CLOSE_*/' --include='*/WEIGHTS.json' --exclude='*' "$dual:$out/" "$out/"
    fi
    rsync -a --include='/CLOSE_*/' --include="*/$mode.json" --include="*/$mode.npz" --exclude='*' "$dual:$out/" "$out/"
    if [[ $mode == reference ]]; then
        wait "$audit"
        rsync -a "$cpu:$out/AUDIT.json" "$out/"
    fi
    CUDA_VISIBLE_DEVICES='' "$py" -m tools.role623_check "$mode" "$src" "$out" "$start"
done
