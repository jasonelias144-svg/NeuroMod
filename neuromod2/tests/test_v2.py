import json
import subprocess
import sys
from importlib.resources import files

import pytest
import torch
from neuromod2.association import AssociationIndex
from neuromod2.attention import PurposeCourse, attend
from neuromod2.radio import RadioPair
from neuromod2.rehearsal import Forecast, Repertoire, rehearse
from neuromod2.society import Advice, AdviceDesk, Worker

from neuromod2 import Memory, Office


def test_learned_radio_composes_and_fits_a_v1_office():
    packaged = json.loads(files("neuromod2").joinpath("radio.json").read_text())
    pair = RadioPair.restore(packaged)
    assert sum(p.numel() for p in pair.parameters()) == 72
    for category in range(4):
        for mode in range(2):
            assert pair.hear(pair.send((category, mode))) == (category, mode)
    token = pair.send((3, 0))[0]
    assert (
        Office("speaker", pair.speakers[0])
        .invoke([3], lambda value: value == token)
        .value
        == token
    )
    packaged["weights"]["speakers.0.logits"][0][0] = float("nan")
    with pytest.raises(ValueError):
        RadioPair.restore(packaged)


def test_actual_radio_updates_and_input_contract():
    torch.set_num_threads(1)
    pair = RadioPair(4)
    before = {name: p.detach().clone() for name, p in pair.named_parameters()}
    batch = [(0, 0), (1, 1), (2, 0), (3, 1)] * 12
    pair.practice([batch] * 4, lambda tokens: tokens, seed=2)
    for name, p in pair.named_parameters():
        assert not torch.equal(before[name], p)
    with pytest.raises(ValueError):
        pair.practice([[(-1, 0)]], lambda tokens: tokens)
    with pytest.raises(ValueError):
        pair.practice([batch], lambda _: (6, -1))


def test_cli_retunes_and_reopens(tmp_path):
    def run(*args):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-m", "neuromod2.cli", *map(str, args)], cwd=tmp_path
            )
        )

    db = tmp_path / "radio.sqlite"
    assert run("signal", 2, 1)["understood"]
    shift = ["--dialect", "123450"]
    assert not run("signal", 2, 1, *shift)["understood"]
    result = run("tune", db, *shift)
    decoded = [
        run("signal", *task, "--database", db, *shift)["understood"]
        for task in [(2, 1), (3, 0)]
    ]
    assert sum(decoded) == result["held_out_correct"] == 2
    assert run("signal", 2, 1)["understood"]


def test_peer_evidence_order_capacity_and_restart(tmp_path):
    db = tmp_path / "peer.sqlite"
    with Memory(db) as m:
        desk = AdviceDesk(m, capacity=1)
        first = Advice("old", "scout", "garden", 0, 3, 1)
        desk.receive(first)
        desk.receive(first)
        with pytest.raises(ValueError):
            desk.receive(Advice("old", "other", "garden", 0, 3, 1))
        with pytest.raises(OverflowError):
            desk.receive(Advice("new", "other", "garden", 0, 3, 2))
        assert desk.pending(1) == [] and desk.pending(2) == [first]
        with pytest.raises(ValueError):
            desk.record_probe("old", 1, next_stage=1, hazard=False)
        assert desk.record_probe("old", 2, next_stage=1, hazard=False)
        assert desk.record_probe("old", 2, next_stage=1, hazard=False)
        desk.receive(Advice("recheck", "scout", "garden", 0, 3, 4))
        assert not desk.record_probe("recheck", 5, next_stage=0, hazard=True)
    with Memory(db) as m:
        desk = AdviceDesk(m)
        desk.receive(Advice("late", "scout", "garden", 0, 3, 0))
        desk.record_probe("late", 1, next_stage=1, hazard=False)
        assert desk.rule("garden", 0) is None and desk.reputation(
            "scout", "garden"
        ) == pytest.approx(3 / 5)
        assert desk.reputation("scout", "music") == 0.5
        assert desk.pending(12) == []
        with pytest.raises(ValueError):
            desk.record_probe("old", 2, next_stage=0, hazard=True)
        for event, peer in [("a", "visitor"), ("b", "scout")]:
            desk.receive(Advice(event, peer, "garden", 1, 2, 7))
        assert [c.peer for c in desk.pending(9)] == ["scout", "visitor"]


def test_worker_remembers_a_check_after_an_interruption():
    w = Worker(9)
    w.observe("work", 0, 2, True, 0, 6)
    w.rest()
    assert w.known["work", 0] == 2
    w.observe("work", 0, 2, False, -0.5, 6)
    assert w.choose_role() == "forage"
    w.observe("forage", 0, 1, True, 0.5, 6)
    assert w.choose_role() == "verify" and w.due_check == ("work", 0)
    assert w.action("work", 0, 6) != 2
    w.observe("work", 0, 3, True, 0, 6)
    assert w.due_check is None


def test_rehearsal_checks_budget_and_stale_first_step(tmp_path):
    def forecast(state, action):
        return Forecast(state + 1, 1, goal=state == 1, failed=action == "stop")

    plan = rehearse(0, ["stop", "go"], forecast, budget=4)
    assert plan.actions == ("go", "go") and plan.expansions == 4 and plan.reaches_goal
    cold = rehearse(0, ["stop", "go"], forecast, budget=1)
    assert not cold.reaches_goal
    with Memory(tmp_path / "r") as mem:
        library = Repertoire(mem, capacity=1)
        library.keep("a", plan)
        library.keep("b", cold)
        assert library.suggest("a", 0, forecast) == plan.actions
        assert not library.suggest("a", 0, lambda s, a: Forecast(s, -1, failed=True))
        library.keep("b", plan)
        assert not library.suggest("a", 0, forecast)


def test_bounded_associations_reopen_and_prune(tmp_path):
    path = tmp_path / "index"
    with Memory(path) as m:
        index = AssociationIndex(m, 3)
        index.store("old", ["one"])
        index.store("anchor", ["blue"], protected=True)
        index.store("wing", ["flight"], protected=True)
        index.connect("old", "wing")
        index.connect("anchor", "wing")
        index.store("sea", ["water"])
    with Memory(path) as m:
        index = AssociationIndex(m, 3)
        assert index.recall(["one"]) == []
        assert [name for name, _ in index.recall(["blue"])] == ["anchor", "wing"]
        assert m.db.execute("SELECT count(*) FROM n2_link").fetchone() == (1,)
        blend = index.blend({"water", "flight", "missing"})
        assert set(blend.sources) == {"sea", "wing"} and blend.missing == {"missing"}
        index.store("sea", ["water"], protected=True)
        with pytest.raises(ValueError):
            index.store("extra", ["x"], protected=True)
        assert not index.store("extra", ["x"])


def test_evidence_requires_separate_ticks_and_honors_veto():
    cues = {"g": (0, "art"), "h": (1, "art"), "d": (0, "danger")}
    assert attend([["g"] * 3], cues, "art").chosen is None
    result = attend([["g", "g", "d", "h"], ["g", "d", "h"]], cues, "art")
    assert (result.first, result.chosen, result.vetoed) == (0, 1, True)
    assert attend([["g"], ["g"]], cues, "art", warning=0).chosen is None


def test_course_retries_dont_advance_twice(tmp_path):
    path = tmp_path / "course"
    with Memory(path) as m:
        c = PurposeCourse(m, "r", ["learn", "teach"], 2)
        for key in ["1", "1"]:
            c.observe(key, "learn")
        assert c.active == "learn"
    with Memory(path) as m:
        c = PurposeCourse(m, "r", ["learn", "teach"], 2)
        c.observe("2", "learn")
        assert c.active == "teach"
        with pytest.raises(ValueError):
            c.observe("1", "teach")
        with pytest.raises(ValueError):
            PurposeCourse(m, "r", ["teach", "learn"], 2)


def test_two_world_ports_exchange_signals_and_verify_local_evidence(tmp_path):
    from neuromod2.world import WorldPort

    with Memory(tmp_path / "alice") as a, Memory(tmp_path / "bob") as b:
        alice, bob = WorldPort(a), WorldPort(b)
        meaning = {"category": 2, "mode": 1}
        signal = json.loads(json.dumps(alice.exchange(0, encode=meaning)))["signal"]
        claim = {
            "event": "alice:1",
            "peer": "alice",
            "domain": "bell",
            "stage": 0,
            "action": 3,
        }
        assert bob.exchange(1, decode=signal, claim=claim) == {
            "meaning": meaning,
            "ready_for_probe": [],
        }
        key = {"domain": "bell", "stage": 0}
        assert bob.exchange(2, rule=key) == {
            "action": None,
            "ready_for_probe": ["alice:1"],
        }
        bob.advice.record_probe("alice:1", 2, next_stage=1, hazard=False)
        assert bob.exchange(3, rule=key)["action"] == 3
        assert alice.exchange(3, rule=key)["action"] is None


def test_worker_discards_all_traces_of_an_evicted_context():
    w = Worker(9, capacity=1)
    w.observe("past", 0, 2, True, 0, 6)
    w.rest()
    w.action("present", 0, 6)
    assert ("past", 0) not in w.known and len(w.attempts) == 1
    with pytest.raises(ValueError):
        w.action("present", 0, 7)
