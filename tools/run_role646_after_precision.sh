#!/usr/bin/env bash
# Run from the isolated, patched source tree. The previous campaign owns both devices until completion.
set -eu
umask 077
dest=$1; host=$2; control=$3; precision=$4
while ! test -s "$precision/comparison.json"; do sleep 60; done
exec /var/tmp/discrete-sac-probe-venv/bin/python -u -m tools.role645_campaign "$dest" "$host" "$control"
