"""Build the standalone source distribution with a stable, auditable file list."""

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "neuromod2"
OUT = ROOT / "packages/NeuroMod2-v1.0.0.zip"


def build():
    if 'version = "1.0.0"' not in (PROJECT / "pyproject.toml").read_text().splitlines():
        raise ValueError("Use the v1 release checkout to reproduce the v1 ZIP")
    paths = [PROJECT / "pyproject.toml", PROJECT / "README.md"]
    paths.extend((PROJECT / "src/neuromod2").glob("*.py"))
    paths.append(PROJECT / "src/neuromod2/executive.json")
    paths.extend((PROJECT / "tests").glob("test_*.py"))
    with zipfile.ZipFile(OUT, "w") as archive:
        for path in sorted(paths):
            name = "NeuroMod2-v1.0.0/" + path.relative_to(PROJECT).as_posix()
            member = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(
                member,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    print(hashlib.sha256(OUT.read_bytes()).hexdigest(), OUT.name)


if __name__ == "__main__":
    build()
