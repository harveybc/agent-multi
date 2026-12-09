#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cmd=$1 src=$2 base=$3 out=$4
work() { CUDA_VISIBLE_DEVICES=$1 "$py" -m tools.role626_boundary "$src" "$base" "$out" "$e" "$br" "$2" "$3" > "$out/$br$e-$2.log" 2>&1; }
join_all() { local rc=0 p; for p in "$@"; do wait "$p" || rc=1; done; return "$rc"; }
if [[ $cmd == remote ]]; then
    e=$5 br=$6
    work 0 CLOSE_SELL 5090 & a=$!
    work 1 CLOSE_BUY 5070 & b=$!
    join_all "$a" "$b"
elif [[ $cmd == wave ]]; then
    e=$5 br=$6 dual=${DUAL_HOST:?}
    rsync -a "$out/grant-$e.json" "$dual:$out/"
    ssh -oBatchMode=yes "$dual" "bash $out/src/tools/run_role626.sh remote $src $base $out $e $br" & d=$!
    (work 0 OPEN_BUY 4070 && work 0 OPEN_SELL 4070) & o=$!
    join_all "$d" "$o"
    rsync -a --include='/CLOSE_*/' --include='reference.json' --include='reference.npz' --include='snapshot.json' --exclude='*' "$dual:$out/$br$e/" "$out/$br$e/"
    cp "$base/e3/AUDIT.json" "$out/$br$e/"
elif [[ $cmd == supervise ]]; then
    dual=${DUAL_HOST:?}
    ssh -oBatchMode=yes "$dual" "mkdir -m700 $out && cp -a $base/src $out/src"
    rsync -a tools/{role622_restart.py,role625_barrier.py,role626_boundary.py,run_role626.sh} "$dual:$out/src/tools/"
    while true; do
        rc=0
        CUDA_VISIBLE_DEVICES='' "$py" -m tools.role626_driver "$src" "$base" "$out" || rc=$?
        if ((rc==75)); then continue; fi
        exit "$rc"
    done
else exit 2; fi
