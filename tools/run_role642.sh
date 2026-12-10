#!/usr/bin/env bash
# Local, offline evidence; hosts without the pinned private producers cannot run the PIT branch.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH=".:tools" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=${PYTHON:-/var/tmp/discrete-sac-probe-venv/bin/python}
base=${XDG_STATE_HOME:-"$HOME/.local/state"}/agent-multi
dest=$(mktemp -d "$base/642-qualification.XXXXXXXX")
echo "$dest"
archive=$(realpath "$base/641-components/latest")
"$py" -m pytest -q tests/test_role642_evidence.py > "$dest/tests.log" 2>&1
"$py" -m tools.role642_parent_pit "$dest/pit" > "$dest/pit.log" 2>&1 &
p1=$!
"$py" -m tools.role642_encoding "$archive" "$dest/encoding.json" > "$dest/encoding.log" 2>&1 &
p2=$!
(
    for pass in initial recovery; do
        "$py" -m tools.role642_epoch_journal "$dest/journal" /var/tmp/role638.dst-01/results
    done
) > "$dest/recovery.log" 2>&1 &
p3=$!
failed=0
for pid in "$p1" "$p2" "$p3"; do wait "$pid" || failed=1; done
if (( failed )); then echo "Incomplete; inspect private logs." >&2; exit 1; fi
(cd "$dest" && sha256sum pit/PIT.json pit/event_clock_candidate.parquet encoding.json journal/epoch-*.json > COMPLETE.sha256)
