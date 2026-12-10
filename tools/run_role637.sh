#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1;base=$2;early=$3;late=$4
mkdir -m700 "$out";mkdir "$out/weights"
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
weights(){
    rsync -aR "$base"/results/./OPEN_BUY/{4,8}/reference.pt "$out/weights/" || return
    rsync -aR "${SINGLE_HOST:?}:$base"/results/./OPEN_SELL/{4,8}/reference.pt "$out/weights/" || return
    rsync -aR "${DUAL_HOST:?}:$base"/results/./{CLOSE_SELL,CLOSE_BUY}/{4,8}/reference.pt "$out/weights/" || return
    "$p" -m tools.role637_audit "$out/rollback" "$out/weights" "$base/data" "$early" "$late"
}
weights & a=$!
"$p" -m tools.role637_availability "$out/D1.json" "$base/data" /var/tmp/history397-61-r2/FEATURES.parquet /var/tmp/sac70-warm-v3-20261108/data/store.parquet & b=$!
"$p" -m tools.role637_clock_repair "$out/clock" "$base/data" & c=$!
rc=0;for j in "$a" "$b" "$c";do wait "$j" || rc=1;done
exit "$rc"
