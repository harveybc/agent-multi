#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
if [[ $1 == worker ]]; then
    root=$2 base=$3;shift 3;cd "$base/src";jobs=()
    while (($#)); do
        gpu=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
        CUDA_VISIBLE_DEVICES="$gpu" "$p" "$root/role634_project.py" "$root" "$base" "$1" &
        jobs+=($!);shift 2
    done
    rc=0;for j in "${jobs[@]}"; do wait "$j" || rc=1;done;exit "$rc"
fi
cd "$(dirname "$0")/.."; root=$1 base=$2
[[ $root =~ ^/var/tmp/role634[.][a-zA-Z0-9_-]+$ ]];mkdir -m700 "$root"
cp tools/{run_role634.sh,role634_project.py} docs/work_plan/633_strict_contract/ACCEPT.json "$root/"
remote(){
    local host=$1;shift
    ssh -oBatchMode=yes "$host" mkdir -m700 "$root" || return 1
    rsync -a "$root"/{run_role634.sh,role634_project.py,ACCEPT.json} "$host:$root/" || return 1
    ssh "$host" bash "$root/run_role634.sh" worker "$root" "$base" "$@" || return 1
    rsync -a --include='OPEN_*' --include='CLOSE_*' --exclude='*' "$host:$root/" "$root/"
}
bash "$root/run_role634.sh" worker "$root" "$base" OPEN_BUY 0 & a=$!
remote "${SINGLE_HOST:?}" OPEN_SELL 0 & b=$!
remote "${DUAL_HOST:?}" CLOSE_BUY 0 CLOSE_SELL 1 & c=$!
rc=0;for j in "$a" "$b" "$c";do wait "$j" || rc=1;done;((rc==0))
CUDA_VISIBLE_DEVICES='' "$p" -m tools.role634_barrier "$root" "$base"
