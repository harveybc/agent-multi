#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
d=$1 snap=$2 host=$3
mkdir -m700 "$d"
cp tools/{role644_device,role638_worker,role636_worker}.py "$d/"
cp tools/role622_restart.py "$d/role643_kernel.py"
for s in 7 19 43; do
    for r in OPEN_BUY OPEN_SELL CLOSE_BUY CLOSE_SELL; do
        cp "$snap/$s/180/$r.pt" "$d/$s-$r.pt"
        jq --arg r "$r" '.roles[$r]' "$snap/$s/180/journal.json" > "$d/$s-$r.json"
    done
done
remote=$(ssh -oBatchMode=yes "$host" mktemp -d /var/tmp/role644.XXXXXXXX)
rsync -a "$d/" "$host:$remote/"
opt=(env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=/var/tmp/role633.strict-01/src /var/tmp/discrete-sac-probe-venv/bin/python)
"${opt[@]}" "$d/role644_device.py" "$d" 0 > "$d/local.log" 2>&1 & localpid=$!
rc=0
ssh -oBatchMode=yes "$host" "${opt[@]}" "$remote/role644_device.py" "$remote" 1 > "$d/remote.log" 2>&1 || rc=1
wait "$localpid" || rc=1
if ((rc==0)); then rsync -a "$host:$remote/*-native.npy" "$d/"; fi
[[ $remote =~ ^/var/tmp/role644\.[a-zA-Z0-9]+$ ]] && ssh -oBatchMode=yes "$host" rm -rf -- "$remote"
exit "$rc"
