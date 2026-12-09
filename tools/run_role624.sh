#!/usr/bin/env bash
# Hardware integration witness continuing from measured role623 epoch 1.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
export PYTHONPATH=. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
src=$1 first=$2
work() { CUDA_VISIBLE_DEVICES=$1 "$py" -m tools.role624_worker "$src" "$first" "$out" "$2" "$3" > "$out/$2.log" 2>&1; }
join_all() { local rc=0 p; for p in "$@"; do wait "$p" || rc=1; done; return "$rc"; }
if [[ ${3:-} == remote ]]; then
    out=$4
    work 0 CLOSE_SELL 5090 & a=$!
    work 1 CLOSE_BUY 5070 & b=$!
    join_all "$a" "$b"
    exit
fi
out=$(mktemp -d /var/tmp/role624.XXXXXX)
echo "Output: $out"
dual=${DUAL_HOST:?}
ssh -oBatchMode=yes "$dual" "mkdir -m700 $out && cp -a $first/src $out/src"
rsync -a tools/{role622_restart.py,role624_worker.py,role624_fixture.py,run_role624.sh} "$dual:$out/src/tools/"
ssh "$dual" "bash $out/src/tools/run_role624.sh $src $first remote $out" & d=$!
(work 0 OPEN_BUY 4070 && work 0 OPEN_SELL 4070) & o=$!
CUDA_VISIBLE_DEVICES='' "$py" -m tools.role624_clock "$src" "$out/CLOCK.json" & c=$!
join_all "$d" "$o" "$c"
rsync -a --include='/e*/' --include='/rollback3/' --include='*/CLOSE_*/' --include='reference.json' --include='reference.npz' --exclude='*' "$dual:$out/" "$out/"
cp "$first/AUDIT.json" "$out/"
CUDA_VISIBLE_DEVICES='' "$py" -m tools.role624_review "$src" "$first" "$out"
