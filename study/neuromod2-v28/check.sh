#!/bin/sh
set -eu
root=$(git rev-parse --show-toplevel)
cd "$root"
s=study/neuromod2-v28
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
export PYTHONPATH="$root/neuromod2/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$s/source_zip.py" --check
python -m pytest -q -p no:cacheprovider neuromod2/tests
python "$s/original_replay.py" packages/NeuroMod-v27.0.0.zip packages/NeuroMod-v28.0.0.zip "$work/original.json"
cmp "$s/original-replay.json" "$work/original.json"
python "$s/producer.py" reference/python/v27.0.0 "$work/producer.json"
cmp "$s/producer.json" "$work/producer.json"
python "$s/train.py" reference/python/v28.0.0 packages/NeuroMod2-v27.0.0-full.zip "$work/edition"
cmp "$work/edition/training.json" "$s/training.json"
python "$s/commissions.py" reference/python/v28.0.0 "$work/edition" "$s/commons-receipts.jsonl" "$work/commons.json" --save
cmp "$work/commons.json" "$s/commons.json"
python "$s/retention.py" "$work/edition" "$work/arch.json"
cmp "$work/arch.json" "$s/architecture.json"
python -m zipfile -e packages/NeuroMod2-v28.0.0-full.zip "$work"
python -I -S "$work/NeuroMod2-v28.0.0-full/audit.py"
python - "$work" <<'PY'
import sqlite3,sys
from pathlib import Path
from contextlib import closing
p=Path(sys.argv[1])
with closing(sqlite3.connect(p/"edition/model.sqlite")) as db:
    db.execute("ATTACH DATABASE ? AS shipped",(str(p/"NeuroMod2-v28.0.0-full/model.sqlite"),))
    for table in ("states","coder_tensors"):
        for left,right in (("main","shipped"),("shipped","main")):
            assert not db.execute(f"SELECT * FROM {left}.{table} EXCEPT SELECT * FROM {right}.{table}").fetchone(),table
print("All native SQLite state and tensor payloads reproduced.")
PY
