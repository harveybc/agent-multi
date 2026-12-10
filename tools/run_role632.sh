#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
if [[ $1 == worker ]]; then
    shift; root=$1 base=$2 old=$3; shift 3
    cd "$base/src"; export PYTHONPATH=.
    jobs=()
    while (($#)); do
        gpu=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
        CUDA_VISIBLE_DEVICES="$gpu" "$p" "$root/role632_projection.py" "$root" "$base" "$old" "$1" &
        jobs+=($!); shift 2
    done
    rc=0; for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done; exit "$rc"
fi
cd "$(dirname "$0")/.."
root=$1 base=$2 old=$3
[[ $root =~ ^/var/tmp/role632[.][a-zA-Z0-9_-]+$ ]]
mkdir -m700 "$root"
"$p" -m tools.role632_support "$root" "$base"
cp tools/{role632_projection.py,run_role632.sh} "$root/"
CUDA_VISIBLE_DEVICES='' "$p" -m tools.role632_labels "$root" "$base" & labels=$!
remote(){
    local host=$1;shift
    ssh -oBatchMode=yes "$host" "mkdir -m700 '$root'" || return 1
    rsync -a "$root"/{role632_projection.py,run_role632.sh,mask.npz,SUPPORT.json} "$host:$root/" || return 1
    ssh -oBatchMode=yes "$host" bash "$root/run_role632.sh" worker "$root" "$base" "$old" "$@" || return 1
    rsync -a --include='OPEN_*.npz' --include='CLOSE_*.npz' --include='OPEN_*.json' --include='CLOSE_*.json' --exclude='*' "$host:$root/" "$root/"
}
bash "$root/run_role632.sh" worker "$root" "$base" "$old" OPEN_BUY 0 & a=$!
remote "${SINGLE_HOST:?}" OPEN_SELL 0 & b=$!
remote "${DUAL_HOST:?}" CLOSE_BUY 0 CLOSE_SELL 1 & c=$!
rc=0; for pid in "$a" "$b" "$c"; do wait "$pid" || rc=1; done
if ((rc==0)); then
    CUDA_VISIBLE_DEVICES='' "$p" -m tools.role632_accounts "$root" "$base" "$old" || rc=1
fi
wait "$labels" || rc=1
exit "$rc"
