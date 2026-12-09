#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
src=$1 first=$2
work() { CUDA_VISIBLE_DEVICES=$1 "$py" -m tools.role625_barrier worker "$src" "$out" "$e" "$2" "$3" > "$out/$e-$2.log" 2>&1; }
join_all() { local rc=0 p; for p in "$@"; do wait "$p" || rc=1; done; return "$rc"; }
if [[ ${3:-} == remote ]]; then
    out=$4 e=$5
    work 0 CLOSE_SELL 5090 & a=$!
    work 1 CLOSE_BUY 5070 & b=$!
    join_all "$a" "$b"
    exit
fi
out=$(mktemp -d /var/tmp/role625.XXXXXX)
echo "Output: $out"
dual=${DUAL_HOST:?}
ssh -oBatchMode=yes "$dual" "mkdir -m700 $out && cp -a $first/src $out/src"
rsync -a tools/{role622_restart.py,role624_fixture.py,role625_barrier.py,run_role625.sh} "$dual:$out/src/tools/"
for e in 0 1 2 3; do
    if ((e)); then rsync -a "$out/decision-$e.json" "$out/result-$((e-1)).json" "$dual:$out/"; fi
    ssh "$dual" "bash $out/src/tools/run_role625.sh $src $first remote $out $e" & d=$!
    (work 0 OPEN_BUY 4070 && work 0 OPEN_SELL 4070) & o=$!
    join_all "$d" "$o"
    rsync -a --include='/CLOSE_*/' --include='reference.json' --include='reference.npz' --include='snapshot.json' --exclude='*' "$dual:$out/e$e/" "$out/e$e/"
    cp "$first/AUDIT.json" "$out/e$e/"
    CUDA_VISIBLE_DEVICES='' "$py" -m tools.role625_barrier ledger "$src" "$out" "$e"
done
CUDA_VISIBLE_DEVICES='' "$py" -m tools.role625_report "$out"
