"""Verify the eight original snapshot bindings independently against the unopened ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def verify(path):
    prefix = "NeuroMod-O3-v33.0.0/"
    with ZipFile(path) as z:
        snap = json.loads(z.read(prefix + "sandbox_env/studio_session_snapshot.json"))
        cap = json.loads(z.read(prefix + "sandbox_env/v33_onnx_web_studio_report.json"))
        h = hashlib.sha256()
        files = {}
        for name, rec in snap["artifacts"].items():
            raw = z.read(prefix + name)
            sha = hashlib.sha256(raw).hexdigest()
            assert (len(raw), sha) == (rec["bytes"], rec["sha256"])
            files[name] = sha
            h.update(f"{name}:{sha}\n".encode())
        assert (
            h.hexdigest() == snap["master_bundle_sha256"] == cap["master_bundle_sha256"]
        )
        return {
            "verified_members": files,
            "master": h.hexdigest(),
            "bound_file_count": len(files),
            "total_files": sum(not n.endswith("/") for n in z.namelist()),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    a.report.write_text(json.dumps(verify(a.package), indent=2, sort_keys=True) + "\n")
