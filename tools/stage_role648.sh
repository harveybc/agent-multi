#!/usr/bin/env bash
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
9c5cff20d6b629af140af4291bd4a6b99195926b3ebae85ecac9adfa92aad1b4  tools/role645_campaign.py
f357db0da610b4ccfad17f30106b89b07b0dde5227449d6715effb7f1fd7ce0a  tools/role645_worker.py
d67d329397e923befcf31d3023c0d499e5bc9bde3d8d5876b31444b6e911a9b0  tools/role622_restart.py
ef5ee97013d34712407d177b8f42f907560d32f86318ea44de38f11b31546ad0  tools/role646_model.py
PINS
git apply --check "$repo/docs/work_plan/648_temporal_input/isolated.patch"
git apply "$repo/docs/work_plan/648_temporal_input/isolated.patch"
cp "$repo"/tools/role648_{model,device}.py tools/
ln -s "$(realpath "$old/panels")" "$dest/panels"
mv "$stage" "$dest/src"
