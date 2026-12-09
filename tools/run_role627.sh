#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
src=$1 base=$2 out=$3
fit(){ CUDA_VISIBLE_DEVICES=$1 "$p" -m tools.role627_fit "$src" "$base" "$out" "$2" "$3" > "$out/$2.log" 2>&1; }
join_all(){ local rc=0 pid; for pid in "$@"; do wait "$pid" || rc=1; done; return "$rc"; }
if [[ ${4:-} == dual ]]; then
    fit 0 CLOSE_SELL 5090 & a=$!
    fit 1 CLOSE_BUY 5070 & b=$!
    join_all "$a" "$b"
    exit
fi
d=${DUAL_HOST:?} aux=${AUDIT_HOST:?} replay=${MONITOR_REPLAY:?}
dual(){
    ssh -oBatchMode=yes "$d" "mkdir -m700 $out && cp -a $base/src $out/src" &&
    rsync -a tools/{role622_restart.py,role627_fit.py,run_role627.sh} "$d:$out/src/tools/" &&
    ssh "$d" "bash $out/src/tools/run_role627.sh $src $base $out dual" &&
    rsync -a --include='/*_*/' --include='*/CLOSE_*/' --include='reference.json' --include='reference.npz' --exclude='*' "$d:$out/" "$out/"
}
audit(){
    ssh -oBatchMode=yes "$aux" "mkdir -m700 $out && cp -a $src/src $out/src" &&
    rsync -a tools/role627_calibration.py "$aux:$out/src/tools/" &&
    rsync -a "$replay" "$aux:$out/" &&
    rsync -a docs/work_plan/620_h4_inputs/REPLAY.json "$aux:$out/src/docs/work_plan/620_h4_inputs/" &&
    rsync -a --include='/e4/' --include='/e40/' --include='/e41/' --include='*/OPEN_*/' --include='*/CLOSE_*/' --include='reference.npz' --exclude='*' "$base/" "$aux:$out/" &&
    rsync -a "$base"/result-{4,40,41}.json "$aux:$out/" &&
    ssh "$aux" "cd $out/src && PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 $p -m tools.role627_calibration $src $out" &&
    rsync -a "$aux:$out/CALIBRATION.json" "$out/"
}
dual & a=$!
audit & b=$!
(fit 0 OPEN_BUY 4070 && fit 0 OPEN_SELL 4070) & c=$!
CUDA_VISIBLE_DEVICES='' "$p" -m tools.role627_accounts hybrids "$src" "$base" "$out" & h=$!
join_all "$a" "$b" "$c" "$h"
CUDA_VISIBLE_DEVICES='' "$p" -m tools.role627_accounts factorial "$src" "$base" "$out"
