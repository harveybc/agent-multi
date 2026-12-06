#!/bin/bash
set -eu
host=$1
dst="$HOME/.local/state/agent-multi/568-history"
mkdir -p "$dst"
rsync -az --timeout=40 -e 'ssh -o BatchMode=yes -o ConnectTimeout=5' \
    --include='/7-*/' --include='/31-*/' --include='progress.json' \
    --include='pred.csv' --include='epochs.csv' --include='curves.png' \
    --include='done.json' --include='champion.pt' --include='/RESULT.json' \
    --exclude='*' "$host:.local/share/role568-queue/" "$dst/"
if [[ -f "$dst/RESULT.json" ]]; then
    /usr/bin/python3 "$HOME/.local/share/role568-tools/role568_report.py" "$dst"
    PYTHONPATH=/var/tmp/sac399-series/runtime OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        /var/tmp/discrete-sac-probe-venv/bin/python "$HOME/.local/share/role568-tools/role568_audit.py" "$dst" /var/tmp/role568-queue
    systemctl --user disable --now "role568-sync@$host.timer"
fi
