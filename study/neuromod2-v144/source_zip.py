"""Create or byte-check the installable CPU package for this milestone."""

import argparse
import hashlib
import io
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "neuromod2"
VERSION = "144.0.0"
NAME = f"NeuroMod2-v{VERSION}"
OUT = ROOT / "packages" / (NAME + ".zip")


def artifact():
    config = PROJECT / "pyproject.toml"
    if not re.search(
        rf'^version = "{re.escape(VERSION)}"$', config.read_text(), re.MULTILINE
    ):
        raise ValueError("Use the release checkout to reproduce its ZIP")
    paths = [config, PROJECT / "README.md"]
    src = PROJECT / "src/neuromod2"
    paths.extend(src.glob("*.py"))
    paths.extend(src.glob("*.json"))
    paths.extend(src.glob("*.cjs"))
    paths.extend(src.glob("*.html"))
    paths.extend((PROJECT / "tests").glob("test_*.py"))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in sorted(paths):
            member = zipfile.ZipInfo(f"{NAME}/{path.relative_to(PROJECT).as_posix()}")
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(
                member,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = artifact()
    if args.check:
        if OUT.read_bytes() != data:
            raise SystemExit("Source ZIP differs from the current release tree")
    else:
        OUT.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), OUT.name)
