#!/bin/sh
# Run in an environment with the installed NeuroMod2 package and pytest.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python -m pytest -q neuromod2/tests
python study/neuromod2-v1/check_contracts.py > "$work/contracts.json"
python study/neuromod2-v1/export_executive.py "$work/executive.json"
cmp neuromod2/src/neuromod2/executive.json "$work/executive.json"
python study/neuromod2-v1/bench.py > "$work/results.jsonl"
python - "$work" <<'PY'
import json
import sys
from pathlib import Path
new = Path(sys.argv[1])
saved = Path("study/neuromod2-v1")
checks = json.loads((new/"contracts.json").read_bytes())
saved_checks = json.loads((saved/"contracts.json").read_bytes())
assert checks.pop("maximum_parameter_difference") < 1e-12
saved_checks.pop("maximum_parameter_difference")
assert checks == saved_checks
def read(folder):
    return [json.loads(line) for line in (folder/"results.jsonl").read_text().splitlines()]
assert read(new) == read(saved)
print("Reproduced all 35 five-seed probe records and the trained executive.")
PY
