#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
if [[ $1 == worker ]]; then
    root=$2 role=$3 index=$4 gpu=$5
    cd "$root/src"
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
    for y in 4 8; do
        for mode in reference resume; do
            "$py" -m tools.role633_strict "$root/data" "$root/results/$role/$y" "$role" "$y" 7 "$gpu" "$mode"
        done
    done
    exit
fi
cd "$(dirname "$0")/.."
root=$1 base=$2 prior=$3
[[ $root =~ ^/var/tmp/role633[.][a-zA-Z0-9_-]+$ && ! -e $root ]]
mkdir -m700 -p "$root"/{src,data,results}
git archive HEAD tools app agent_plugins env_plugins | tar -x -C "$root/src"
cp tools/{role633_strict.py,role622_restart.py,run_role633.sh} "$root/src/tools/"
ln -s "$base"/data/{H8.npz,RECIPE.json,RISK.json,MODEL_CONFIG.json} "$prior"/{mask.npz,SUPPORT.json,strict-labels} "$root/data/"
ln -s "$PWD/docs/work_plan/618_weekly_qualification/folds.csv" "$root/data/"
ln -s "$PWD/docs/work_plan/620_h4_inputs/MANIFEST.json" "$root/data/scaler-manifest.json"
ln -s /var/tmp/history397-61-r2/CLOSURES.json "$root/data/prefix-closures.json"
ln -s /var/tmp/sac70-warm-v3-20261108/data/closures.json "$root/data/common-closures.json"
"$py" -m tools.role633_fold "$root/data/folds.csv" "$root/FOLDS.json"
remote(){
    local host=$1; shift
    ssh -oBatchMode=yes "$host" "mkdir -m700 '$root'" || return 1
    rsync -aL --exclude=H8.npz "$root/src" "$root/data" "$host:$root/" || return 1
    ssh "$host" "ln -s '$base/data/H8.npz' '$root/data/'" || return 1
    local jobs=() rc=0
    while (($#)); do
        ssh "$host" bash "$root/src/tools/run_role633.sh" worker "$root" "$1" "$2" "$3" &
        jobs+=($!);shift 3
    done
    for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
    rsync -a --include='*/' --include='*.json' --exclude='*' "$host:$root/results/" "$root/results/" || return 1
    return "$rc"
}
bash "$root/src/tools/run_role633.sh" worker "$root" OPEN_BUY 0 4070 & a=$!
remote "${SINGLE_HOST:?}" OPEN_SELL 0 4090 & b=$!
remote "${DUAL_HOST:?}" CLOSE_BUY 0 5070 CLOSE_SELL 1 5090 & c=$!
rc=0; for pid in "$a" "$b" "$c"; do wait "$pid" || rc=1; done
((rc==0))
CUDA_VISIBLE_DEVICES='' "$py" -m tools.role633_accept "$root" "$base"
