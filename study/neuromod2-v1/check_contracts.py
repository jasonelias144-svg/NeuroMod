"""Cross-check weights, routing and SQLite with the original v1 release."""

import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from neuromod2 import Assembly, BinaryNeuron, Limits, Memory, Office

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "reference/python/v1.0.0"
sys.path.insert(0, str(REFERENCE))
from bounded_memory import BoundedModuleMemoryDB
from cls_module_memory import ModuleMemoryDB
from neurogenic_kernel import MicroPerceptronBackend
from sqlite_memory import SQLiteScratchpad, SQLiteTrustMatrix


def check_source():
    path = ROOT / "packages/NeuroMod-v1.0.0.zip"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "a69a7ea5b90ac2d2a6efb049bbbcf1043a685299a9cbc621c3f10d122acd9833"
    )
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            assert (
                archive.read(name)
                == (REFERENCE / Path(name).relative_to("NeuroMod-v1.0.0")).read_bytes()
            )
        return len(archive.namelist())


def check_updates():
    max_error = 0.0
    for seed in [7, 19, 36, 42, 99]:
        old, new = MicroPerceptronBackend("original"), BinaryNeuron()
        independent = np.zeros(4)
        for x in np.random.default_rng(seed).uniform(-1, 1, (64, 3)):
            target = int(x[0] > 0)
            features = np.append(x, 1.0)
            prediction = 1 / (1 + np.exp(-independent @ features))
            independent += 0.4 * (target - prediction) * features
            old.train_step(x.tolist(), target)
            new.learn(x, target)
            actual = np.append(new.weights.detach().numpy(), new.bias.item())
            for expected in (np.append(old.weights, old.bias), independent):
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    assert max_error < 1e-12
    return max_error


def check_storage(directory):
    for typ in (ModuleMemoryDB, BoundedModuleMemoryDB):
        path = str(directory / (typ.__name__ + ".db"))
        old = typ(path)
        old.store_experience("first bridge", {"answer": 1}, True)
        old.close()
        with Memory(path) as new:
            assert new.recall("first") == [("first bridge", {"answer": 1})]
            new.remember("second bridge", {"answer": 0}, verified=True)
        old = typ(path)
        assert old.retrieve_few_shot("second")[0]["output"] == {"answer": 0}
        old.close()
    path = str(directory / "shared.db")
    old = SQLiteScratchpad(path)
    ref = old.create({"signal": "east"})
    old.close()
    with Memory(path) as new:
        assert new.get(ref, "signal") == "east"
        new.put(ref, "signal", "west")
        new.feedback("office", "bridge", "agent", True)
    old = SQLiteScratchpad(path)
    assert old.read(ref, "signal") == "west"
    old.close()
    from contextlib import closing
    from sqlite3 import connect

    with closing(connect(path)) as db:
        assert db.execute(
            "SELECT calls FROM trust_matrix WHERE owner_id='office'"
        ).fetchone() == (1,)
    old = SQLiteTrustMatrix(path, "office", ["agent"])
    assert old.records["bridge", "agent"].calls == 1
    old.close()


class Op:
    def __init__(self, weight, bias):
        self.weight, self.bias = weight, bias

    def predict(self, features):
        return self.weight * features[0] + self.bias


def check_cascade():
    results = {}
    with (ROOT / "study/v01/cascade.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            with Memory(":memory:") as m:
                group = Assembly(
                    "router", [Office("inc", Op(1, 1)), Office("double", Op(2, 0))], m
                )
                r = group.invoke(
                    [int(row["input"])],
                    lambda value, target=int(row["target"]): value == target,
                    limits=Limits(depth=int(row["depth"]), attempts=2),
                )
                assert (r.status, str(r.value) if r.value is not None else "-") == (
                    row["rust_status"],
                    row["rust_value"],
                )
                results[row["case"]] = r.status
    return results


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check_storage(Path(folder))
    print(
        json.dumps(
            {
                "original_zip_members": check_source(),
                "online_updates": 320,
                "maximum_parameter_difference": check_updates(),
                "cascade": check_cascade(),
                "sqlite_roundtrip": True,
            },
            sort_keys=True,
        )
    )
