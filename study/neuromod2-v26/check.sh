#!/bin/sh
# Use an installed v26 CPU runtime with pytest. Check older studies against their receipts.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python study/neuromod2-v26/check_original.py
python study/neuromod2-v26/source_zip.py --check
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
python study/neuromod2-v4/bench.py --default "$work/embodiment.json" --states "$work/v4.jsonl" > "$work/missions.jsonl"
cmp "$work/missions.jsonl" study/neuromod2-v4/results.jsonl
cmp "$work/embodiment.json" neuromod2/src/neuromod2/embodiment.json
python study/neuromod2-v4/verify_states.py "$work/v4.jsonl"
python study/neuromod2-v5/bench.py --default "$work/perspective.json" --states "$work/v5.jsonl" > "$work/inquiry.jsonl"
cmp "$work/inquiry.jsonl" study/neuromod2-v5/results.jsonl
cmp "$work/perspective.json" neuromod2/src/neuromod2/perspective.json
python study/neuromod2-v5/verify_states.py "$work/v5.jsonl"
python study/neuromod2-v6/bench.py --default "$work/triage.json" --states "$work/v6.jsonl" > "$work/discovery.jsonl"
cmp "$work/discovery.jsonl" study/neuromod2-v6/results.jsonl
cmp "$work/triage.json" neuromod2/src/neuromod2/triage.json
python study/neuromod2-v6/verify_states.py "$work/v6.jsonl"
python study/neuromod2-v7/bench.py --default "$work/council.json" --states "$work/v7.jsonl" > "$work/codex.jsonl"
cmp "$work/codex.jsonl" study/neuromod2-v7/results.jsonl
cmp "$work/council.json" neuromod2/src/neuromod2/council.json
python study/neuromod2-v7/verify_states.py "$work/v7.jsonl"
python study/neuromod2-v8/bench.py --default "$work/release.json" --states "$work/v8.jsonl" > "$work/strategy.jsonl"
cmp "$work/strategy.jsonl" study/neuromod2-v8/results.jsonl
cmp "$work/release.json" neuromod2/src/neuromod2/release.json
python study/neuromod2-v8/verify_states.py "$work/v8.jsonl"
python study/neuromod2-v9/bench.py --default "$work/camera.json" --states "$work/v9.jsonl" > "$work/way.jsonl"
cmp "$work/way.jsonl" study/neuromod2-v9/results.jsonl
cmp "$work/camera.json" neuromod2/src/neuromod2/camera.json
python study/neuromod2-v9/verify_states.py "$work/v9.jsonl"
python study/neuromod2-v10/bench.py --default "$work/alert.json" --states "$work/v10.jsonl" > "$work/mind.jsonl"
cmp "$work/mind.jsonl" study/neuromod2-v10/results.jsonl
cmp "$work/alert.json" neuromod2/src/neuromod2/alert.json
python study/neuromod2-v10/verify_states.py "$work/v10.jsonl"
python study/neuromod2-v11/bench.py --default "$work/bridge.json" --states "$work/v11.jsonl" > "$work/opposites.jsonl"
cmp "$work/opposites.jsonl" study/neuromod2-v11/results.jsonl
cmp "$work/bridge.json" neuromod2/src/neuromod2/bridge.json
python study/neuromod2-v11/verify_states.py "$work/v11.jsonl"
python study/neuromod2-v12/bench.py --default "$work/feedback.json" --states "$work/v12.jsonl" > "$work/dynamics.jsonl"
cmp "$work/dynamics.jsonl" study/neuromod2-v12/results.jsonl
cmp "$work/feedback.json" neuromod2/src/neuromod2/feedback.json
python study/neuromod2-v12/verify_states.py "$work/v12.jsonl"
python study/neuromod2-v13/bench.py --default "$work/patch.json" --states "$work/v13.jsonl" > "$work/synthesis.jsonl"
cmp "$work/synthesis.jsonl" study/neuromod2-v13/results.jsonl
cmp "$work/patch.json" neuromod2/src/neuromod2/patch.json
python study/neuromod2-v13/verify_states.py "$work/v13.jsonl"
python study/neuromod2-v14/bench.py --default "$work/lantern.json" --states "$work/v14.jsonl" > "$work/patterns.jsonl"
cmp "$work/patterns.jsonl" study/neuromod2-v14/results.jsonl
cmp "$work/lantern.json" neuromod2/src/neuromod2/lantern.json
python study/neuromod2-v14/verify_states.py "$work/v14.jsonl"
python study/neuromod2-v15/bench.py --default "$work/resonator.json" --states "$work/v15.jsonl" > "$work/resonance.jsonl"
cmp "$work/resonance.jsonl" study/neuromod2-v15/results.jsonl
cmp "$work/resonator.json" neuromod2/src/neuromod2/resonator.json
python study/neuromod2-v15/verify_states.py "$work/v15.jsonl"
python study/neuromod2-v16/bench.py --default "$work/amplifier.json" --states "$work/v16.jsonl" > "$work/systems.jsonl"
cmp "$work/systems.jsonl" study/neuromod2-v16/results.jsonl
cmp "$work/amplifier.json" neuromod2/src/neuromod2/amplifier.json
python study/neuromod2-v16/verify_states.py "$work/v16.jsonl"
python study/neuromod2-v17/rebuild.py --check
python study/neuromod2-v18/rebuild.py --check
python study/neuromod2-v19/rebuild.py --check
python study/neuromod2-v20/rebuild.py --check
python study/neuromod2-v21/rebuild.py --check
python study/neuromod2-v22/rebuild.py --check
python study/neuromod2-v23/check_certificate.py
python study/neuromod2-v23/rebuild.py --check
python study/neuromod2-v24/check_certificate.py
python study/neuromod2-v24/rebuild.py --check
python study/neuromod2-v25/check_certificate.py
python study/neuromod2-v25/rebuild.py --check
python study/neuromod2-v26/check_certificate.py
python study/neuromod2-v26/rebuild.py --check
