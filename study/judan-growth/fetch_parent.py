"""Stream v144's stage-0 transformer weights from the release to a local file and check its SHA-256.

Usage (from the repository root):
    python3 study/judan-growth/fetch_parent.py . PATH/golden_414m_v144_weights.npz

It reads the release by range requests, through the v144 count's reader, writes
the 687 MB file, and exits nonzero unless its SHA-256 matches the recorded one.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("count", REPO / "study/v144-parameter-count/count_v144_parameters.py")
count = importlib.util.module_from_spec(spec); spec.loader.exec_module(count)
sizes = {a["name"]: a["bytes"] for a in json.loads(count.ARTIFACTS.read_text(encoding="utf-8"))}
pm = json.loads(count.PARTS_MANIFEST.read_text(encoding="utf-8"))
name = "golden_414m_v144_weights.npz"
w, ok = count.weight_file(name, sizes, pm)
h = hashlib.sha256(); w.seek(0); done = 0
with open(OUT, "wb") as f:
    while done < w.size:
        chunk = w.read(min(8 << 20, w.size - done))
        if not chunk: raise SystemExit("short read")
        f.write(chunk); h.update(chunk); done += len(chunk)
want = count.WEIGHTS[name]["recorded_sha256"]
print(json.dumps({"bytes": done, "pieces_ok": ok, "sha256": h.hexdigest(), "matches_record": h.hexdigest() == want}))
sys.exit(0 if h.hexdigest() == want and ok else 1)
