#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONOPTIMIZE=0
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
python3 study/v02/check_archives.py
(
  cd reference/python/v4.0.0
  python3 neuromod_cli.py test
  python3 neuromod_cli.py verify dist/NeuroMod-O3-v4.0.0
  python3 neuromod_cli.py benchmark --rungs 28 --export-dir "$dir/export"
  python3 - "$dir/export" <<'PY'
from pathlib import Path
import json
import sys
old = Path("dist/NeuroMod-O3-v4.0.0")
new = Path(sys.argv[1])
def records(folder):
    return json.loads((folder / "benchmarks.json").read_bytes())["rungs"]
if len(records(new)) != 28 or records(old) != records(new):
    raise SystemExit("Fresh 28-rung benchmark differs from the supplied record")
for name in ["blueprint.json", "executive_weights.json"]:
    if (old / name).read_bytes() != (new / name).read_bytes():
        raise SystemExit(f"Fresh export differs in {name}")
PY
)
cargo test --locked --offline --manifest-path rust/Cargo.toml
cargo build --locked --offline --manifest-path rust/Cargo.toml --examples --target-dir "$dir/target"
binary="$dir/target/debug/examples/v4_explore"
python3 study/v04/calibrate_gait.py "$binary" > "$dir/calibration.tsv"
diff -u study/v04/calibration.tsv "$dir/calibration.tsv"
python3 study/v04/replay.py "$binary" > "$dir/native.tsv"
diff -u study/v04/native.tsv "$dir/native.tsv"
python3 study/v04/compare_prior.py > "$dir/paired-prior.tsv"
diff -u study/v04/paired-prior.tsv "$dir/paired-prior.tsv"
