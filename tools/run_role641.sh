#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
p=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
: "${WORKER_A:?}" "${WORKER_B:?}"
d=$(mktemp -d /var/tmp/role641.XXXXXXXX)
printf '%s\n' "$d"
trap 'rc=$?; if ((rc)); then echo INCOMPLETE > "$d/FAILED"; fi' EXIT
cp tools/role641_{components,evidence,segments,reentry,archive}.py "$d/"
cp "$0" "$d/launch.sh"
"$p" -m pytest -q tests/test_role641_components.py > "$d/tests.log"
"$p" tools/role641_evidence.py prepare "$d" /var/tmp/role637.final-01/clock /var/tmp/role633.strict-01/data/mask.npz
"$p" "$d/role641_reentry.py" "$d"
"$p" "$d/role641_evidence.py" controls "$d"
remote(){
    local host=$1 shard=$2 workers=$3
    ssh -oBatchMode=yes "$host" mkdir -m700 "$d" || return 1
    rsync -a "$d"/{manifest.json,panel.parquet,mask.npz,role641_components.py} "$host:$d/" || return 1
    ssh -oBatchMode=yes "$host" env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= "$p" "$d/role641_components.py" "$d" "$shard" "$workers" || return 1
    rsync -a --include='f[0-9][0-9].*' --exclude='*' "$host:$d/" "$d/"
}
remote "$WORKER_A" 1 "${WORKERS_A:-6}" > "$d/shard1.log" 2>&1 & a=$!
remote "$WORKER_B" 2 "${WORKERS_B:-6}" > "$d/shard2.log" 2>&1 & b=$!
"$p" "$d/role641_components.py" "$d" 0 "${WORKERS_LOCAL:-4}" > "$d/shard0.log" 2>&1 & c=$!
rc=0; for job in "$a" "$b" "$c"; do wait "$job" || rc=1; done
(( rc == 0 ))
"$p" "$d/role641_evidence.py" collect "$d"
PYTHONPATH=. "$p" "$d/role641_segments.py" "$d"
"$p" "$d/role641_archive.py" "$d" "${ARCHIVE_DIR:-$HOME/.local/state/agent-multi/641-components}"
