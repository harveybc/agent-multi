#!/usr/bin/env bash
# Run on the replay host after starting the two per-head training queues.
set -euo pipefail
host=$1
shift
root=$1
[[ "$root" =~ ^/[a-zA-Z0-9_/-]+$ ]]
for y in 2024 2025; do
    for task in short long; do
        dest="$root/$y/$task"
        mkdir -p "$dest"
        until ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "test -s '$dest/done.json'"; do
            ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "systemctl --user is-active --quiet role497-$task || test -s '$dest/done.json'"
            sleep 10
        done
        rsync -a --include=done.json --include=status.json --include=champ.pt \
            --include=pred.npz --exclude='*' "$host:$dest/" "$dest/"
    done
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.
exec python -m tools.role497_forward "$@"
