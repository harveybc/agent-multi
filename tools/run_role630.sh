#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=.
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
if [[ ${1:-} == worker ]]; then
    cd "$2/src"
    for years in 4 8; do
        out="$2/results/$3/$years"
        mkdir -p "$out"
        for mode in reference resume; do
            CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$4" "$py" -m tools.role630_trainer "$2/data" "$out" "$3" "$years" "$5" "$mode" > "$out/$mode.log" 2>&1
        done
    done
    exit
fi
cd "$(dirname "$0")/.."
checkout=$PWD
out=${1:?new absolute workspace under /var/tmp}
[[ $out == /var/tmp/role630.* && ! -e $out ]]
state=${STATE:-$HOME/.local/state/agent-multi}
bundle=${BUNDLE:-/var/tmp/sac399-series/model/61/bundle}
dual=${DUAL_HOST:?} aux=${SINGLE_HOST:?}
mkdir -pm700 "$out"/{src,data,results}
git archive HEAD app agent_plugins tools env_plugins | tar -x -C "$out/src"
ln -s "$state/628-h8-replica/H8.npz" "$bundle/RECIPE.json" "$bundle/MODEL_CONFIG.json" "$state/629-risk-2012-15/RISK.json" "$out/data/"
ln -s "$state/629-risk-2012-15/paired-labels" "$out/data/labels"
ln -s "$state/629-risk-2012-15/paired-labels/LABELS.json" "$out/data/LABELS.json"
device(){ nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader; }
local_worker(){ bash "$out/src/tools/run_role630.sh" worker "$out" OPEN_BUY "$(device 0)" 4070; }
remote(){
    local machine=$1; shift
    ssh -oBatchMode=yes "$machine" "mkdir -m700 '$out'" || return 1
    rsync -aL "$out/src" "$out/data" "$machine:$out/" || return 1
    local jobs=() role gpu name uuid rc=0
    while (($#)); do
        role=$1; gpu=$2; name=$3; shift 3
        uuid=$(ssh "$machine" "nvidia-smi -i $gpu --query-gpu=uuid --format=csv,noheader") || return 1
        ssh "$machine" "bash '$out/src/tools/run_role630.sh' worker '$out' '$role' '$uuid' '$name'" &
        jobs+=($!)
    done
    for pid in "${jobs[@]}"; do wait "$pid" || rc=1; done
    rsync -a --include='*/' --include='*.json' --include='*.log' --include='reference.pt' --exclude='*' "$machine:$out/results/" "$out/results/" || return 1
    return "$rc"
}
local_worker & a=$!
remote "$dual" CLOSE_BUY 0 5070 CLOSE_SELL 1 5090 & b=$!
remote "$aux" OPEN_SELL 0 4090 & c=$!
rc=0
for pid in "$a" "$b" "$c"; do wait "$pid" || rc=1; done
((rc==0))
cd "$out/src"
"$py" -m tools.role630_report "$out"
cd "$checkout"
CUDA_VISIBLE_DEVICES='' "$py" -m tools.role630_future "$out"
CUDA_VISIBLE_DEVICES='' "$py" -m tools.role630_clock "$out"
