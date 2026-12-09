import json
from importlib.resources import files

import pytest
from neuromod2.director import Director, DirectorSession, Offer
from neuromod2.routing import Limits, Office
from neuromod2.storage import Memory


def resident():
    return Director(
        **json.loads(files("neuromod2").joinpath("director.json").read_bytes())
    )


def test_gate_survives_training_and_scopes_capacity_to_two_seats():
    model = resident()
    with Memory(":memory:") as mem:
        room = model.executive(mem)
        opts = [
            Offer("one", "score", 10, mode="gift"),
            Offer("two", "score", 3, mode="copies"),
        ]
        for seats, winner in ((1, "one"), (2, "two")):
            assert model.choose(opts, "score", seats, room)[0] == winner
        assert model.choose(opts[:1], "score", 2, room)[0] is None
        assert (
            model.choose([Offer("x", "score", 100, grounded=False)], "score", 1, room)[
                0
            ]
            is None
        )
        assert (
            model.choose(opts, "score", 1, room, Limits(depth=1))[1].status
            == "exhausted"
        )


def test_fallback_learns_which_office_to_call():
    class DecliningPeer:
        def predict(self, features):
            return 0

    model = resident()
    with Memory(":memory:") as mem:
        room = model.executive(mem, [Office("peer", DecliningPeer())])
        offer = [Offer("copy", "music", 8, mode="copies")]
        assert model.choose(offer, "music", 1, room)[1].path == (
            "order3",
            "order2",
            "peer",
            "order1",
        )
        assert model.choose(offer, "music", 1, room)[1].path == (
            "order3",
            "order2",
            "order1",
        )


def test_session_persists_purpose_and_source_after_noise(tmp_path):
    model = resident()
    db = tmp_path / "director.sqlite"
    with Memory(db) as mem:
        s = DirectorSession(model, mem, "source-one", ("writing", "weaving"))
        assert s.direct("source-one", "weaving")
        assert not s.direct("another", "writing")
        for n in range(32):
            s.history.record(f"noise/{n}", "observation", 0)
        assert mem.db.execute("SELECT count(*) FROM review_notes").fetchone() == (16,)
    with Memory(db) as mem:
        s = DirectorSession(model, mem, "source-one", ("writing", "weaving"))
        assert s.act([Offer("loom", "weaving", 2)])[0] == "loom"
        with pytest.raises(ValueError):
            DirectorSession(model, mem, "source-two", ("writing", "weaving"))


def test_shared_purpose_must_be_allowed_by_acting_session(tmp_path):
    model = resident()
    db = tmp_path / "director.sqlite"
    with Memory(db) as first, Memory(db) as second:
        broad = DirectorSession(model, first, "one", ("writing", "weaving"))
        assert broad.direct("one", "weaving")
        narrow = DirectorSession(model, second, "one", ("writing",))
        loom = [Offer("loom", "weaving", 2)]
        key, reply = narrow.act(loom)
        assert key is None and reply.status == "abstained"
        assert broad.act(loom)[0] == "loom"
        assert narrow.direct("one", "writing")
        assert narrow.act([Offer("pen", "writing", 2)])[0] == "pen"
        assert broad.direct("one", "weaving")
        key, reply = narrow.act(loom)
        assert key is None and reply.status == "abstained"
