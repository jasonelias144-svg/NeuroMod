"""Bundle the mobile notebook and its pinned installable source archive."""

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
notebook = Path(__file__).with_name("NeuroMod2_v23_Colab.ipynb")
source = ROOT / "packages/NeuroMod2-v23.0.0.zip"
contents = "".join(
    "".join(cell["source"]) for cell in json.loads(notebook.read_bytes())["cells"]
)
assert hashlib.sha256(source.read_bytes()).hexdigest() in contents
with zipfile.ZipFile(ROOT / "packages/NeuroMod2-v23.0.0-colab.zip", "w") as z:
    for file in [notebook, source]:
        member = zipfile.ZipInfo(file.name)
        member.create_system = 3
        member.external_attr = 0o100644 << 16
        z.writestr(
            member,
            file.read_bytes(),
            compress_type=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        )
