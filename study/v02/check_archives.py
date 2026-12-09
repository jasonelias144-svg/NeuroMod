"""Check the supplied ZIPs and every byte of their corresponding source trees."""
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
RELEASES = {
    "1.0.0": (51, "a69a7ea5b90ac2d2a6efb049bbbcf1043a685299a9cbc621c3f10d122acd9833"),
    "2.0.0": (58, "376232dc691a033f93d10de9cf4c1742266470dc1c64abad45f15acb43b778b7"),
    "3.0.0": (64, "4f6099d1683b85b4d3a9b1ee856ac1e50c89a8719310d1f95efb14baee599d71"),
    "4.0.0": (69, "03b687c9a07a70dfa792e0f23df9c9f70a3ad21fed44ffdb5db4181291ab99cb"),
}

for version, (count, digest) in RELEASES.items():
    name = f"NeuroMod-v{version}"
    archive = ROOT / "packages" / f"{name}.zip"
    folder = ROOT / "reference/python" / f"v{version}"
    if sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{archive.name}: ZIP hash differs")
    with ZipFile(archive) as z:
        members = z.namelist()
        names = {PurePosixPath(n).relative_to(name).as_posix() for n in members}
        files = {p.relative_to(folder).as_posix() for p in folder.rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts}
        if len(names) != count or len(members) != count or files != names:
            raise ValueError(f"{name}: file inventory differs")
        for rel in sorted(names):
            if z.read(f"{name}/{rel}") != (folder / rel).read_bytes():
                raise ValueError(f"{name}: {rel} differs")
    print(f"{name}: {count} matching files, ZIP SHA-256 {digest}")
