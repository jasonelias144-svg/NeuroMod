"""Verify an extracted edition without external dependencies or a network."""

import argparse
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

SEEDS = (7, 19, 36, 42, 99)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    for name, digest in manifest.items():
        with (root / name).open("rb") as f:
            h = hashlib.sha256()
            while chunk := f.read(1 << 20):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError("File digest differs for " + name)
    prior = root / "prior/NeuroMod2-v26.0.0-full.zip"
    with tempfile.TemporaryDirectory() as t, ZipFile(prior) as z:
        prev = Path(t) / "prior.sqlite"
        prev.write_bytes(z.read(prior.stem + "/model.sqlite"))
        with (
            closing(sqlite3.connect(prev.as_uri() + "?mode=ro", uri=True)) as old,
            closing(
                sqlite3.connect(
                    (root / "model.sqlite").resolve().as_uri() + "?mode=ro", uri=True
                )
            ) as new,
        ):
            assert new.execute("PRAGMA integrity_check").fetchone() == ("ok",)

            def rows(db):
                return {
                    (s, r): (d, h)
                    for s, r, d, h in db.execute(
                        "SELECT seed,role,data,sha256 FROM states"
                    )
                }

            left, right = rows(old), rows(new)
            assert (
                len(left) == 890
                and len(right) == 910
                and all(right[k] == v for k, v in left.items())
            )
            for d, h in right.values():
                assert sha(d) == h
            added = set(right) - set(left)
            assert added == {
                (s, r)
                for s in SEEDS
                for r in (
                    "dojo.coder",
                    "dojo.course",
                    "workshop.coder",
                    "workshop.course",
                )
            }
            inherited_hashes = {v[1] for v in left.values()}
            assert not {right[k][1] for k in added} & inherited_hashes
            refs = set()
            for s in SEEDS:
                coder = json.loads(right[s, "dojo.coder"][0])
                assert coder["director_parent_sha"] == right[s, "bench.grown"][1]
                heads = json.loads(right[s, "workshop.coder"][0])
                for shape, digest in [
                    *coder["tensors"].values(),
                    *heads["readout"].values(),
                ]:
                    refs.add(digest)
                    data = new.execute(
                        "SELECT data FROM coder_tensors WHERE sha=?", (digest,)
                    ).fetchone()[0]
                    import math

                    assert len(data) == 4 * math.prod(shape) and sha(data) == digest
                for name in (
                    "order1_substrate",
                    "order2_cascade",
                    "order3_meta",
                    "apex_command",
                ):
                    uri = (
                        root / "tiers" / str(s) / (name + ".db")
                    ).resolve().as_uri() + "?mode=ro"
                    with closing(sqlite3.connect(uri, uri=True)) as tier:
                        assert tier.execute("PRAGMA integrity_check").fetchone() == (
                            "ok",
                        )
                        assert tier.execute(
                            "SELECT count(*) FROM knowledge_nodes WHERE kind='workshop_example'"
                        ).fetchone() == (3,)
            assert refs == {r[0] for r in new.execute("SELECT sha FROM coder_tensors")}
    return {
        "inherited": len(left),
        "new_rows": len(added),
        "unique_new_state_payloads": len({right[k][1] for k in added}),
        "tensor_blobs": len(refs),
        "verified_tier_databases": 20,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    print(json.dumps(audit(p.parse_args().directory)))
