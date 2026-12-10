#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
if [[ $1 == verify ]];then
    cd "$(dirname "$0")/.."
    CUDA_VISIBLE_DEVICES='' "$p" -m tools.role638_compare "$2" "$3" "${4:-/var/tmp/role636.evidence-02}"
    exit
fi
if [[ $1 == worker ]]; then
    d=$2 base=$3;shift 3;cd "$base/src";export PYTHONPATH=.;jobs=()
    while (($#)); do
        gpu=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
        script=role638_worker;[[ ! -e "$d/CONTROL_ONLY" ]] || script=role638_control
        CUDA_VISIBLE_DEVICES="$gpu" "$p" "$d/$script.py" "$d" "$base" "$1" > "$d/$1.log" 2>&1 &
        jobs+=($!);shift 2
    done
    rc=0;for j in "${jobs[@]}";do wait "$j" || rc=1;done;exit "$rc"
fi
cd "$(dirname "$0")/..";mode=paired;if [[ $1 == control ]];then mode=control;shift;fi
d=$1 base=$2 clock=$3
[[ $d =~ ^/var/tmp/role638[.][a-zA-Z0-9_-]+$ ]];mkdir -m700 "$d"
trap 'rc=$?; if ((rc)); then echo incomplete > "$d/FAILED"; fi' EXIT
if [[ $mode == control ]];then
    touch "$d/CONTROL_ONLY"
    cp docs/work_plan/634_strict_account_selector/RESULT.json "$d/old_books.json"
else
    "$p" -m tools.role638_prepare "$d" "$base" "$clock"
fi
cp tools/{role638_worker.py,role638_control.py,role636_worker.py,run_role638.sh} "$d/"
remote(){
    local host=$1;shift
    ssh -oBatchMode=yes "$host" mkdir -m700 "$d" || return 1
    local files=("$d"/*.py "$d"/*.sh "$d"/*.json)
    if [[ $mode == control ]];then files+=("$d/CONTROL_ONLY");else files+=("$d/patch.npz");fi
    rsync -a "${files[@]}" "$host:$d/" || return 1
    ssh "$host" bash "$d/run_role638.sh" worker "$d" "$base" "$@" || return 1
    rsync -a "$host:$d/results/" "$d/results/"
}
bash "$d/run_role638.sh" worker "$d" "$base" OPEN_BUY 0 & a=$!
remote "${SINGLE_HOST:?}" OPEN_SELL 0 & b=$!
remote "${DUAL_HOST:?}" CLOSE_BUY 0 CLOSE_SELL 1 & c=$!
rc=0;for j in "$a" "$b" "$c";do wait "$j" || rc=1;done;((rc==0))
if [[ $mode == paired ]];then
    bash tools/run_role638.sh control "$d-control" "$base" "$clock" & ctl=$!
    rc=0;CUDA_VISIBLE_DEVICES='' "$p" -m tools.role638_books "$d" "$base" || rc=1
    wait "$ctl" || rc=1;((rc==0))
    bash tools/run_role638.sh verify "$d" "$d-control"
fi
