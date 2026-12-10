#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
if [[ $1 == worker ]]; then
    d=$2 base=$3 old=$4; shift 4; cd "$base/src"; export PYTHONPATH=.; jobs=()
    while (($#)); do
        gpu=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
        CUDA_VISIBLE_DEVICES="$gpu" "$p" "$d/role636_worker.py" "$d" "$base" "$old" "$1" &
        jobs+=($!); shift 2
    done
    rc=0;for j in "${jobs[@]}"; do wait "$j" || rc=1;done;exit "$rc"
fi
cd "$(dirname "$0")/.."; d=$1 base=$2 old=$3
[[ $d =~ ^/var/tmp/role636[.][a-zA-Z0-9_-]+$ ]];mkdir -m700 "$d"
trap 'rc=$?; if ((rc)); then printf "incomplete: command exited %s; no qualification\n" "$rc" > "$d/FAILED"; fi' EXIT
cp tools/{role636_worker.py,run_role636.sh} "$d/"
remote(){
    local host=$1;shift
    ssh -oBatchMode=yes "$host" mkdir -m700 "$d" || return 1
    rsync -a "$d"/{role636_worker.py,run_role636.sh} "$host:$d/" || return 1
    ssh "$host" bash "$d/run_role636.sh" worker "$d" "$base" "$old" "$@" || return 1
    rsync -a --include='*.npz' --include='*.json' --include='*.pt' --exclude='*' "$host:$d/" "$d/"
}
bash "$d/run_role636.sh" worker "$d" "$base" "$old" OPEN_BUY 0 & a=$!
remote "${SINGLE_HOST:?}" OPEN_SELL 0 & b=$!
remote "${DUAL_HOST:?}" CLOSE_BUY 0 CLOSE_SELL 1 & c=$!
rc=0;for j in "$a" "$b" "$c";do wait "$j" || rc=1;done;((rc==0))
CUDA_VISIBLE_DEVICES='' "$p" -m tools.role636_epoch_log "$d" "$base"
