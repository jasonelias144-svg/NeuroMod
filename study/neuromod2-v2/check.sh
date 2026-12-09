#!/bin/sh
# Use a checkout plus an environment with this release and pytest installed.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python study/neuromod2-v2/source_zip.py --check
python study/neuromod2-v2/check_compat.py
sh study/neuromod2-v1/check.sh
python study/neuromod2-v2/radio_trial.py --seed 7 --export "$work/radio.json"
cmp "$work/radio.json" neuromod2/src/neuromod2/radio.json
python study/neuromod2-v2/bench.py > "$work/results.jsonl"
cmp "$work/results.jsonl" study/neuromod2-v2/results.jsonl
echo 'Reproduced all 35 v2 records and the shipped sender and listener.'
