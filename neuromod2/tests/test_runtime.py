import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from neuromod2.curriculum import ChallengeCourse
from neuromod2.planning import TransitionModel
from neuromod2.sequence import AdaptiveTable, CueAttention

from neuromod2 import Assembly, BinaryNeuron, Limits, Memory, Office, Resident


class Affine:
    def __init__(self, factor, bias):
        self.factor, self.bias = factor, bias

    def predict(self, x):
        return x[0] * self.factor + self.bias


def test_budget_and_recursive_substitution(tmp_path):
    with Memory(tmp_path / "test.db") as store:
        inc = Office("inc", Affine(1, 1))
        double = Office("double", Affine(2, 0))
        inner = Assembly("inner", [inc, double], store)
        root = Assembly("root", [inner], store)
        assert root.order == 3
        for target, limit, expected in [
            (8, Limits(1, 4), "exhausted"),
            (8, Limits(2, 1), "exhausted"),
            (7, Limits(2, 2), "unverified"),
            (8, Limits(2, 2), "ok"),
        ]:
            r = root.invoke([4], lambda x, target=target: x == target, limits=limit)
            assert r.status == expected
            assert r.value == (target if expected == "ok" else None)
        assert root.invoke([4], lambda x: x == 8, limits=Limits(2, 1)).path == (
            "root",
            "inner",
            "double",
        )
        inc.occupant = Affine(3, 0)
        assert inc.invoke([4], lambda x: x == 12).value == 12


def test_default_and_shape():
    source = Office("predict")
    assert sum(p.numel() for p in source.occupant.parameters()) == 4
    assert source.invoke([0, 0, 0], lambda y: y == 1).value == 1
    with pytest.raises(ValueError):
        source.occupant.learn([1, np.nan, 1], 0)
    with pytest.raises(ValueError):
        source.occupant.predict([2])
    with pytest.raises(ValueError):
        Limits(-1, 1)


def test_episode_visibility_and_pruning(tmp_path):
    path = tmp_path / "memory.db"
    with Memory(path, capacity=2) as memory:
        memory.remember("the noisy OR choice", {"answer": 3}, verified=False)
        memory.remember("first", 4, verified=True)
        assert not memory.recall("OR")
        memory.remember("second", 5, verified=True)
        memory.remember("third", 9, verified=True)
        assert not memory.recall("first")
        assert memory.recall("third") == [("third", 9)]
        assert memory.db.execute("SELECT count(*) FROM episodes").fetchone()[0] == 2
        memory.put("one", "shared", {"v": 2})
        memory.put("two", "shared", {"v": 3})
    with Memory(path) as memory:
        assert memory.get("one", "shared") == {"v": 2}
        assert memory.get("two", "shared") == {"v": 3}


def test_two_database_writers(tmp_path):
    path = tmp_path / "memory.db"
    with Memory(path):
        pass

    def write(accepted):
        with Memory(path) as store:
            for _ in range(12):
                store.feedback("router", "test", "a", accepted)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(write, [True, False]))
    with Memory(path) as store:
        trust, calls = store.db.execute(
            "SELECT trust,calls FROM trust_matrix"
        ).fetchone()
        assert trust == pytest.approx(0.5) and calls == 24


def test_resident_uses_verified_exception_after_restart(tmp_path):
    path = tmp_path / "resident.db"
    with Memory(path) as store:
        first = Resident("r", store)
        store.remember("bridge", {"features": [0, 0, 0], "answer": 0}, verified=False)
        assert (
            first.decide("bridge", [0, 0, 0], lambda y: y == 0).status == "unverified"
        )
        store.remember("bridge", {"features": [0, 0, 0], "answer": 0}, verified=True)
        store.save("r", first.model)
    with Memory(path) as store:
        resident = Resident("r", store)
        assert resident.decide("bridge", [0, 0, 0], lambda y: y == 0).value == 0
        assert resident.decide("bridge", [1, 0, 0], lambda y: y == 1).value == 1
        assert (
            resident.decide("bridge", [0, 0, 0], lambda y: y == 42).status
            == "unverified"
        )


def test_sqlite_checkpoint_resumes_exact_update(tmp_path):
    a = BinaryNeuron()
    a.learn([1, 0, -1], 0)
    with Memory(tmp_path / "state.db") as mem:
        mem.save("one", a)
        b = mem.load("one")
    for model in (a, b):
        model.learn([-1, 1, 0], 1)
    for left, right in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_growth_pruning_checkpoint():
    m = AdaptiveTable(2)
    for ctx in ("a", "a", "b", "c"):
        m.learn((ctx,), 1, 1)
    assert len(m.cells) == 2 and m.predict(("a",)) == 1 and m.predict(("b",)) == 0
    n = AdaptiveTable.restore(m.export())
    n.learn(("a",), 0, 1)
    m.learn(("a",), 0, 1)
    assert n.export() == m.export()
    m.prune(2)
    assert not m.cells


def test_rule_revision_reopens_negative_evidence():
    graph = TransitionModel(2)
    graph.observe("forge", 1, "nothing")
    graph.observe("anvil", 1, "product", goal=True)
    graph.observe("forge", 0, "anvil")
    graph.observe("anvil", 1, "nothing")
    assert graph.transitions["forge"] == {0: "anvil"}
    assert graph.revisions == 1


def test_curriculum_requires_consecutive_mastery():
    course = ChallengeCourse(successes=2)
    for good in [True, False, True]:
        course.record(good)
    assert course.level == 1
    course.record(True)
    assert course.level == 2


def test_attention_rejects_empty_trial():
    model = CueAttention(4)
    with pytest.raises(ValueError):
        model(torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]))


def test_installed_cli_in_fresh_processes(tmp_path):
    def run(*args):
        text = subprocess.check_output(
            [sys.executable, "-m", "neuromod2.cli", *map(str, args)], cwd=tmp_path
        )
        return json.loads(text)

    db = tmp_path / "demo.db"
    assert run("train", db)["correct"] == 32
    assert run("predict", db, 1, 0, 0) == 1
    assert run("predict", db, -1, 0, 0) == 0
    assert run("recall", db, "training")[0][1]["total"] == 32
    assert run("sequence", "1", "B", "Y", "2", "A", "X", "B", "Y") == [
        0,
        0,
        1,
        0,
        0,
        1,
        0,
        0,
    ]


def test_blueprint_canary_and_assembly(tmp_path):
    from neuromod2.blueprint import assemble, compare_and_promote

    single = {"name": "initial", "occupant": "inc"}
    expanded = {
        "name": "new",
        "children": [single, {"name": "second", "occupant": "double"}],
    }
    occupants = {"inc": Affine(1, 1), "double": Affine(2, 0)}
    with Memory(tmp_path / "db") as m:
        m.put("active-blueprints", "demo", single)
        assert compare_and_promote(
            m, "demo", expanded, occupants, [([4], 8), ([4], 5)]
        ) == (1, 2)
        assert m.get("active-blueprints", "demo") == expanded
        assert compare_and_promote(m, "demo", single, occupants, [([4], 5)]) == (1, 1)
        assert m.get("active-blueprints", "demo") == expanded
        assert assemble(expanded, occupants, m).order == 2
        with pytest.raises(ValueError):
            assemble({"name": "invalid", "children": [single, single]}, occupants, m)
        assert m.db.execute("SELECT count(*) FROM trust_matrix").fetchone()[0] == 0


def test_repeatability_is_learned_from_replays():
    from neuromod2.planning import RepeatableFields

    fields = RepeatableFields(["dial", "created"])
    for a, b in [(1, 9), (27, 4)]:
        fields.compare({"dial": a, "created": 0}, {"dial": b, "created": 0})
    assert fields.unstable == {"dial"}
    assert fields.combined_goal({"dial": 0, "created": 0}, {"dial": 29, "created": 1})


def test_failed_canary_is_isolated(tmp_path):
    from neuromod2.blueprint import compare_and_promote

    spec = {"name": "original", "occupant": "inc"}
    with Memory(tmp_path / "live.db") as memory:
        memory.put("active-blueprints", "main", spec)
        with pytest.raises(KeyError):
            compare_and_promote(
                memory,
                "main",
                {"name": "unknown", "occupant": "missing"},
                {"inc": Affine(1, 1)},
                [([3], 4)],
            )
        assert memory.get("active-blueprints", "main") == spec
