#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONOPTIMIZE=0
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
python3 study/v02/check_archives.py
(
  cd reference/python/v3.0.0
  python3 neuromod_cli.py test
  python3 neuromod_cli.py verify dist/NeuroMod-O3-v3.0.0
  python3 neuromod_cli.py benchmark --rungs 23 --export-dir "$dir/export"
  python3 - "$dir/export" <<'PY'
from pathlib import Path
import json
import sys
old = Path("dist/NeuroMod-O3-v3.0.0")
new = Path(sys.argv[1])
def records(folder):
    return json.loads((folder / "benchmarks.json").read_bytes())["rungs"]
if len(records(new)) != 23 or records(old) != records(new):
    raise SystemExit("Fresh 23-rung benchmark differs from the supplied record")
for name in ["blueprint.json", "executive_weights.json"]:
    if (old / name).read_bytes() != (new / name).read_bytes():
        raise SystemExit(f"Fresh export differs in {name}")
PY
)
cargo test --locked --offline --manifest-path rust/Cargo.toml
cargo build --locked --offline --manifest-path rust/Cargo.toml --examples --target-dir "$dir/target"
python3 study/v03/planning_replay.py "$dir/target/debug/examples/v3_plan" > "$dir/planning.tsv"
diff -u study/v03/planning.tsv "$dir/planning.tsv"
python3 study/v03/sensory_replay.py "$dir/target/debug/examples/v3_sense" > "$dir/senses.tsv"
diff -u study/v03/senses.tsv "$dir/senses.tsv"
