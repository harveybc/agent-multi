#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
if [[ $1 == worker ]]; then
    root=$2 base=$3 role=$4 index=$5 name=$6
    cd "$base/src"
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
    for y in 4 8; do
        for mode in e2 direct restore; do
            "$p" "$root/role631_worker.py" "$root" "$base" "$role" "$y" "$name" "$mode"
        done
    done
    exit
fi
cd "$(dirname "$0")/.."
base=$1 root=$2
[[ $root == /var/tmp/role631.* && ! -e $root ]]
mkdir -m700 "$root"
cp tools/role631_worker.py "$base/FUTURE.json" "$root/"
cp tools/run_role631.sh "$root/"
lane(){ bash "$root/run_role631.sh" worker "$root" "$base" "$@"; }
remote(){
    local host=$1; shift
    ssh -oBatchMode=yes "$host" "mkdir -m700 '$root'" || return 1
    rsync -a "$root"/{role631_worker.py,run_role631.sh,FUTURE.json} "$host:$root/" || return 1
    local pids=() rc=0
    while (($#)); do
        ssh "$host" "bash '$root/run_role631.sh' worker '$root' '$base' $1 $2 $3" &
        pids+=($!);shift 3
    done
    for j in "${pids[@]}"; do wait "$j" || rc=1; done
    rsync -a --include='*/' --include=account.npz --include=reference.json --exclude='*' "$host:$root/" "$root/" || return 1
    return "$rc"
}
lane OPEN_BUY 0 4070 & a=$!
remote "${SINGLE_HOST:?}" OPEN_SELL 0 4090 & b=$!
remote "${DUAL_HOST:?}" CLOSE_BUY 0 5070 CLOSE_SELL 1 5090 & c=$!
rc=0
for j in "$a" "$b" "$c"; do wait "$j" || rc=1; done
((rc==0))
CUDA_VISIBLE_DEVICES='' "$p" -m tools.role631_books "$root" "$base"
