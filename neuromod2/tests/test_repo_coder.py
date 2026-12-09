from neuromod2.growing_coder import GrowingCoder
from neuromod2.package_study import dependencies, revise
from neuromod2.repo_coder import RepoCoder


def test_joint_inspection_learns_to_wait_for_a_supplier():
    model = RepoCoder(GrowingCoder(10, 16), {})
    assert model.allows(True, False)
    examples = [
        (local, prior, local and prior)
        for local in (False, True)
        for prior in (False, True)
    ]
    model.teach_release(examples)
    assert all(model.allows(a, b) == y for a, b, y in examples)


def test_package_rollback_and_downstream_order():
    old = {
        "one": "value=1",
        "two": "from .one import value",
        "three": "from hall import two",
    }
    assert dependencies(old, "hall")["three"] == ("two",)
    calls = []

    def reject(proposal):
        calls.append(proposal["one"])
        return False

    replay = revise(old, {"one": "value=2"}, "hall", reject)
    assert (
        not replay.accepted
        and replay.files == old
        and replay.affected == ("one", "two", "three")
    )
    assert calls == ["value=2"]
    cycle = revise(old, {"one": "import hall.three"}, "hall", reject)
    assert cycle.reason == "CycleError" and calls == ["value=2"]
