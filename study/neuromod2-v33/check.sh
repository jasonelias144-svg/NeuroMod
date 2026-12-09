#!/bin/sh
set -eu
root=$(git rev-parse --show-toplevel)
cd "$root"
s=study/neuromod2-v33
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
export PYTHONPATH="$root/neuromod2/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
parent=${V32_CORE:-"$work/NeuroMod2-v32.0.0-full.zip"}
if [ ! -f "$parent" ]; then
    curl -fsSL --retry 3 'https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v32.0.0-study/NeuroMod2-v32.0.0-full.zip' -o "$parent"
fi
python "$s/source_zip.py" --check
python -m pytest -q -p no:cacheprovider neuromod2/tests
python "$s/original_replay.py" packages/NeuroMod-v32.0.0.zip packages/NeuroMod-v33.0.0.zip "$work/original.json"
cmp "$s/original-replay.json" "$work/original.json"
python "$s/snapshot_probe.py" packages/NeuroMod-v33.0.0.zip "$work/probe.json"
cmp "$work/probe.json" "$s/original-snapshot.json"
python "$s/round_one.py" reference/python/v33.0.0 "$parent" "$work/edition"
cmp "$work/edition/course.json" "$s/course.json"
python "$s/export_course.py" "$work/edition" "$work/exports.json" --export
cmp "$work/exports.json" "$s/exports.json"
python "$s/probe_room.py" reference/python/v33.0.0 "$work/edition" "$s/commons-receipts.jsonl" "$work/commons.json" "$work/choices.json" --save
cmp "$work/commons.json" "$s/commons.json"
cmp "$work/choices.json" "$s/choices.json"
python "$s/retention.py" "$work/edition" "$work/arch.json"
cmp "$work/arch.json" "$s/architecture.json"
python "$s/compare_checkpoint.py" "$work/edition/model.sqlite" "$work/cold.json"
rm "$work/edition/model.sqlite"
rm -r "$work/edition/exports"
python "$s/delta_parts.py" restore "$parent" packages/NeuroMod2-v33.0.0-build "$work/NeuroMod2-v33.0.0-full.zip"
python "$s/compare_checkpoint.py" "$work/NeuroMod2-v33.0.0-full.zip" "$work/shipped.json"
cmp "$work/cold.json" "$work/shipped.json"
echo 'Every native SQLite state and tensor reproduced.'
