#!/bin/sh
set -eu
root=$(git rev-parse --show-toplevel)
cd "$root"
s=study/neuromod2-v31
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT
export PYTHONPATH="$root/neuromod2/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
parent=${V30_CORE:-"$work/NeuroMod2-v30.0.0-full.zip"}
if [ ! -f "$parent" ]; then
    curl -fsSL --retry 3 'https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v30.0.0-study/NeuroMod2-v30.0.0-full.zip' -o "$parent"
fi
python "$s/source_zip.py" --check
python -m pytest -q -p no:cacheprovider neuromod2/tests
python "$s/original_replay.py" packages/NeuroMod-v30.0.0.zip packages/NeuroMod-v31.0.0.zip "$work/original.json"
cmp "$s/original-replay.json" "$work/original.json"
python "$s/original_contract.py" reference/python/v31.0.0 "$work/contract.json"
cmp "$work/contract.json" "$s/original-contract.json"
python "$s/bridge_course.py" "$work/package.json"
cmp "$work/package.json" "$s/bridge-results.json"
python "$s/round_one.py" reference/python/v31.0.0 "$parent" "$work/edition"
cmp "$work/edition/course.json" "$s/course.json"
python "$s/translation_room.py" reference/python/v31.0.0 "$work/edition" "$s/commons-receipts.jsonl" "$work/commons.json" "$work/choices.json" --save
cmp "$work/commons.json" "$s/commons.json"
cmp "$work/choices.json" "$s/choices.json"
python "$s/retention.py" "$work/edition" "$work/arch.json"
cmp "$work/arch.json" "$s/architecture.json"
python "$s/core_delta.py" restore "$parent" packages/NeuroMod2-v31.0.0-build.zip "$work/NeuroMod2-v31.0.0-full.zip"
python -m zipfile -e "$work/NeuroMod2-v31.0.0-full.zip" "$work"
python -I -S "$work/NeuroMod2-v31.0.0-full/audit.py"
python - "$work" <<'PY'
import sqlite3,sys
from pathlib import Path
from contextlib import closing
p=Path(sys.argv[1])
with closing(sqlite3.connect(p/"edition/model.sqlite")) as db:
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("ATTACH DATABASE ? AS shipped",(str(p/"NeuroMod2-v31.0.0-full/model.sqlite"),))
    for table in ("states","coder_tensors"):
        for left,right in (("main","shipped"),("shipped","main")):
            assert not db.execute(f"SELECT * FROM {left}.{table} EXCEPT SELECT * FROM {right}.{table}").fetchone(),table
print("All native SQLite state and tensor payloads reproduced.")
PY
