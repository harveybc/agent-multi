#!/usr/bin/env bash
# Pin the trained control implementation. Do not edit the sources of an active job.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/.." && pwd)
old=$1; dest=$2
test ! -e "$dest/src"
stage=$(mktemp -d "$dest/.stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cp -a "$old/src/." "$stage/"
cd "$stage"
sha256sum -c <<'PINS'
21cf59481fb05488a96b6c41b4e0cf9f7063d529178db31e54730c6d24b28026  tools/role622_restart.py
6458aeb46ac174e27c2fa50757cd002a60c5a0209f918f75644bd2ba21cd9bb4  tools/role645_campaign.py
f1e3a179b7e30ec87e13b759d032d928c9d7119748ab346868188813f64749c3  tools/role645_worker.py
PINS
git apply --check "$repo/docs/work_plan/646_core_readout/isolated.patch"
git apply "$repo/docs/work_plan/646_core_readout/isolated.patch"
cp "$repo"/tools/role646_*.py "$repo/tools/run_role646_after_precision.sh" tools/
ln -s "$(realpath "$old/panels")" "$dest/panels"
mv "$stage" "$dest/src"
