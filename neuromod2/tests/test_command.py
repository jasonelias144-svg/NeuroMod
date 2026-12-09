import json
from importlib.resources import files

import pytest
from neuromod2.circuit_coder import (
    TASKS,
    circuit_menu,
    quantum_evidence,
    reversible_outputs,
)
from neuromod2.command import CommandPolicy, Evidence
from neuromod2.storage import Memory


def test_dump_restore_and_scope():
    model = CommandPolicy(
        **json.loads(files("neuromod2").joinpath("command.json").read_bytes())
    )
    with Memory(":memory:") as mem:
        office = model.director.executive(mem)
        e = Evidence(True, (0, 1), (0, 1), 3, 2)
        assert model.dispatch(e, office, context="coding") == (
            True,
            ["order3", "order2", "order1"],
        )
        assert model.dispatch(e, office, context="workbench") == (False, [])
        assert model.dispatch(Evidence(True, (0, 0), (0, 1)), office) == (False, [])
        assert model.dispatch(Evidence(False, (0, 1), (0, 1)), office) == (False, [])


def test_oracles_and_pin_validation():
    for name in TASKS:
        good, *others = circuit_menu(name)
        e = quantum_evidence(name, json.dumps(good))
        assert e.outputs == e.targets
        for g in others:
            e = quantum_evidence(name, json.dumps(g))
            assert e.outputs != e.targets
    for text in (
        '[["CX",0,0]]',
        '["CX","CX"]',
        '[["X",true]]',
        '[["X",3]]',
        '[["X",0]] trailing',
    ):
        assert not quantum_evidence("flip", text).well_formed
    assert quantum_evidence("flip", '```json\n[["X",1]]\n```').well_formed
    assert reversible_outputs([], 2) == ((0, 0), (0, 1), (1, 0), (1, 1))
    with pytest.raises(ValueError):
        Evidence(True, (), ())
