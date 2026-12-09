#!/bin/sh
# Use a checkout and the installed v3 source ZIP. Kept separate from the full offline player.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python study/neuromod2-v3/source_zip.py --check
python study/releases/check_full.py
python study/neuromod2-v2/check_compat.py
sh study/neuromod2-v1/check.sh
python study/neuromod2-v2/radio_trial.py --seed 7 --export "$work/radio.json"
cmp "$work/radio.json" neuromod2/src/neuromod2/radio.json
python study/neuromod2-v2/bench.py > "$work/v2.jsonl"
cmp "$work/v2.jsonl" study/neuromod2-v2/results.jsonl
python study/neuromod2-v3/bench.py --export "$work/senses.json"
cmp "$work/senses.json" neuromod2/src/neuromod2/senses.json
python study/neuromod2-v3/bench.py > "$work/v3.jsonl"
cmp "$work/v3.jsonl" study/neuromod2-v3/results.jsonl
echo 'All 100 native study records and three packaged model resources reproduced.'
