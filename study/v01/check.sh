#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
root=$(pwd)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONOPTIMIZE=0
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
(
  cd reference/python/v1.0.0
  python3 neuromod_cli.py test
  python3 neuromod_cli.py verify dist/NeuroMod-O3-v1.0.0
  python3 neuromod_cli.py benchmark --rungs 10 --export-dir "$work/export"
  python3 - "$work/export" <<'PY'
import json
from pathlib import Path
import sys

saved = Path("dist/NeuroMod-O3-v1.0.0")
fresh = Path(sys.argv[1])
def rungs(folder):
    return json.loads((folder / "benchmarks.json").read_bytes())["rungs"]
if rungs(saved) != rungs(fresh):
    raise SystemExit("The regenerated rung records differ from the original")
for name in ["blueprint.json", "executive_weights.json"]:
    if (saved / name).read_bytes() != (fresh / name).read_bytes():
        raise SystemExit(f"The regenerated {name} differs from the original")
PY
)
python3 study/v01/check_reference.py
python3 study/v01/maze_seeds.py > "$work/maze.tsv"
diff -u study/v01/maze_results.tsv "$work/maze.tsv"
cargo test --offline --locked --manifest-path "$root/rust/Cargo.toml"
cargo build --offline --locked --manifest-path "$root/rust/Cargo.toml" --example maze --target-dir "$work/rust"
python3 study/v01/check_rust_maze.py "$work/rust/debug/examples/maze" > "$work/rust-maze.tsv"
diff -u study/v01/rust_maze_results.tsv "$work/rust-maze.tsv"
