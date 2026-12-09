#!/bin/sh
# Recreate both rounds and compare the learned tensor bytes with the delivered artifact.
set -eu
root=$(git rev-parse --show-toplevel)
cd "$root"
s=study/neuromod2-v27
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
export PYTHONPATH="$root/neuromod2/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$s/source_zip.py" --check
python -m pytest -q -p no:cacheprovider neuromod2/tests
python -m zipfile -e packages/NeuroMod-v27.0.0.zip "$work/original"
orig="$work/original/NeuroMod-O3-v27.0.0"
(cd "$orig" && python neuromod_v27_certify_all.py > "$work/cert.json")
python - "$work/cert.json" "$s/certificate.json" <<'PY'
import json,sys
a,b=[json.load(open(f)) for f in sys.argv[1:]]
assert a==b and a["certified"]
PY
python "$s/train.py" "$orig" packages/NeuroMod2-v26.0.0-full.zip "$work/edition"
cmp "$work/edition/training.json" "$s/training.json"
python "$s/workshop.py" "$orig" "$work/edition" "$s/commons-receipts.jsonl" "$work/report.json" --save
cmp "$work/report.json" "$s/workshop.json"
python "$s/circuit_probe.py" "$work/edition/model.sqlite" > "$work/circuits.json"
cmp "$work/circuits.json" "$s/circuits.json"
python -m zipfile -e packages/NeuroMod2-v27.0.0-full.zip "$work"
python -I -S "$work/NeuroMod2-v27.0.0-full/audit.py"
python - "$work" <<'PY'
import sqlite3,sys
from pathlib import Path
from contextlib import closing
p=Path(sys.argv[1])
with closing(sqlite3.connect(p/"edition/model.sqlite")) as d:
    d.execute("ATTACH DATABASE ? AS shipped",(str(p/"NeuroMod2-v27.0.0-full/model.sqlite"),))
    for table in ("states","coder_tensors"):
        for a,b in (("main","shipped"),("shipped","main")):
            assert not d.execute(f"SELECT * FROM {a}.{table} EXCEPT SELECT * FROM {b}.{table}").fetchone(), table
print("All native checkpoint and tensor bytes independently reproduced.")
PY
