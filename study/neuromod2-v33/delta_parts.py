"""Store the native SQLite page delta in numbered, checksum-verified Git files."""

import argparse
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neuromod2-v29"))
from core_delta import make, restore

CHUNK_BYTES = 48 * 1024 * 1024


def part(prefix, number):
    return prefix.with_name(f"{prefix.name}.{number:03d}")


def split_delta(parent, core, prefix):
    index = []
    with tempfile.TemporaryDirectory() as temp:
        archive = Path(temp) / "delta.zip"
        make(parent, core, archive)
        with archive.open("rb") as stream:
            while chunk := stream.read(CHUNK_BYTES):
                path = part(prefix, len(index) + 1)
                path.write_bytes(chunk)
                index.append([len(chunk), hashlib.sha256(chunk).hexdigest()])
    prefix.with_name(prefix.name + ".json").write_text(
        json.dumps(index, indent=2) + "\n"
    )


def restore_parts(parent, prefix, dest):
    index = json.loads(prefix.with_name(prefix.name + ".json").read_bytes())
    if not index:
        raise ValueError("Empty delta")
    with io.BytesIO() as output:
        for number, (size, digest) in enumerate(index, 1):
            chunk = part(prefix, number).read_bytes()
            if (
                not 0 < size <= CHUNK_BYTES
                or len(chunk) != size
                or hashlib.sha256(chunk).hexdigest() != digest
            ):
                raise ValueError(f"Delta part {number} differs")
            output.write(chunk)
        output.seek(0)
        restore(parent, output, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("make", "restore"))
    for name in ("parent", "input", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    (split_delta if a.action == "make" else restore_parts)(a.parent, a.input, a.output)
