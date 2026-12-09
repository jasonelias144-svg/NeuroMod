"""Verify the archived input and exercise one SQLite file with both package generations."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from neuromod2.society import Advice, AdviceDesk

from neuromod2 import Memory

ROOT = Path(__file__).resolve().parents[2]
packages = ROOT / "packages"
original = packages / "NeuroMod-v2.0.0.zip"
tree = ROOT / "reference/python/v2.0.0"
assert (
    hashlib.sha256(original.read_bytes()).hexdigest()
    == "376232dc691a033f93d10de9cf4c1742266470dc1c64abad45f15acb43b778b7"
)
with zipfile.ZipFile(original) as archived:
    names = {name.removeprefix("NeuroMod-v2.0.0/") for name in archived.namelist()}
    assert len(names) == 58
    for name in names:
        assert (tree / name).read_bytes() == archived.read(f"NeuroMod-v2.0.0/{name}")

v1_program = """
import json,sys
from pathlib import Path
import neuromod2
from neuromod2 import BinaryNeuron, Memory
assert Path(neuromod2.__file__).resolve().is_relative_to(Path(sys.argv[2]).resolve())
with Memory("resident.sqlite") as memory:
    if sys.argv[1] == 'create':
        m=BinaryNeuron()
        m.learn([1,0,-1],0)
        memory.save("old",m)
        memory.remember("old garden",{"day":1},verified=True)
    else:
        assert memory.get("shared","v2") == {"day":2}
        assert memory.recall("garden") == [("old garden",{"day":1})]
    print(json.dumps([p.tolist() for p in memory.load("old").parameters()]))
"""
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp)
    v1 = packages / "NeuroMod2-v1.0.0.zip"
    assert (
        hashlib.sha256(v1.read_bytes()).hexdigest()
        == "51f684dbb20209adbf4230588eddf0307f6d912a0efc1a1805058111c0c08e98"
    )
    with zipfile.ZipFile(v1) as archive:
        archive.extractall(path)
    src = path / "NeuroMod2-v1.0.0/src"

    def old(command):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-c", v1_program, command, str(src)],
                cwd=path,
                env={**os.environ, "PYTHONPATH": str(src)},
                text=True,
            )
        )

    weights = old("create")
    with Memory(path / "resident.sqlite") as m:
        assert [p.tolist() for p in m.load("old").parameters()] == weights
        assert m.recall("garden") == [("old garden", {"day": 1})]
        desk = AdviceDesk(m)
        desk.receive(Advice("event", "scout", "garden", 0, 1, 0))
        desk.record_probe("event", 1, next_stage=1, hazard=False)
        m.put("shared", "v2", {"day": 2})
    assert old("read") == weights
    with Memory(path / "resident.sqlite") as m:
        assert AdviceDesk(m).rule("garden", 0) == 1
print(
    "58 supplied v2 files verified. A v1 resident reopened in v2 and v1 with identical weights and searchable memory."
)
