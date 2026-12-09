"""Re-run the five original gates suites and verify the exact retained evidence."""

import json
from pathlib import Path
import hashlib
import subprocess
import sys

here = Path(__file__).resolve().parent
tree = here.parents[1] / "reference/python/v23.0.0"
saved = json.loads((here / "upstream-certificate.json").read_bytes())
archived = json.loads(next((tree / "dist").glob("*/benchmarks.json")).read_bytes())[
    "v23_certification"
]


def invoke(file):
    return json.loads(subprocess.check_output([sys.executable, file], cwd=tree))


fresh = invoke("neuromod_v23_certify_all.py")
fresh.pop("elapsed_ms")
archived.pop("elapsed_ms")
versions = {
    archived["master_manifest_sha256"]: (archived, "upstream-gates-py311.json"),
    saved["master_manifest_sha256"]: (saved, "upstream-gates.json"),
}
expected, evidence = versions[fresh["master_manifest_sha256"]]
assert fresh == expected and fresh["certified"]
assert fresh["suites"] == archived["suites"]
assert sorted(n for suite in fresh["suites"].values() for n in suite["rungs"]) == list(
    range(112, 134)
)
assert sum(s["gate_count"] for s in fresh["suites"].values()) == 20
gates = json.loads((here / evidence).read_bytes())
for filename, meta in fresh["suites"].items():
    assert (
        hashlib.sha256((tree / filename).read_bytes()).hexdigest()
        == meta["source_sha256"]
    )
    assert invoke(filename) == gates[filename] and all(
        v["passed"] for v in gates[filename]["gates"].values()
    )
print("Original certificate", archived["master_manifest_sha256"])
print("Reproduced certificate", fresh["master_manifest_sha256"])
