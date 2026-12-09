"""Seven independent v2 probes. The archived code supplies worlds and scoring fixtures."""

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from neuromod2.association import AssociationIndex
from neuromod2.attention import PurposeCourse, attend
from neuromod2.rehearsal import Forecast, Repertoire, rehearse
from neuromod2.society import Advice, AdviceDesk, Worker
from radio_trial import radio

from neuromod2 import Memory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference/python/v2.0.0"))
from homeostatic_division_of_labor import HomeostaticColonyWorld
from interior_simulation_theater import (
    ACTIONS,
    TRAIN_SCENARIOS,
    UNSEEN_COMPOUND_CRISES,
    ScenarioState,
    UnfoldmentPhysics,
)
from intuition_engine import SubtleClueWorld
from multi_agent_society import MultiDomainSocietyWorld
from purpose_aligned_intuition import PURPOSES, MultiPurposeSubtleWorld


def society(seed):
    world = MultiDomainSocietyWorld(seed)
    rng = np.random.default_rng(seed)
    keys = [(d, s) for d in world.domains for s in range(world.num_stages)]

    def find_action(d, s):
        for raw in rng.permutation(world.num_actions):
            action = int(raw)
            if world.step(d, s, action).stage_after == s + 1:
                return action
        raise AssertionError("no advancing action")

    def verify(desk, tick):
        for c in desk.pending(tick, limit=100):
            observed = world.step(c.domain, c.stage, c.action)
            desk.record_probe(
                c.event,
                tick,
                next_stage=observed.stage_after,
                hazard=observed.is_hazard,
            )

    with TemporaryDirectory() as tmp:
        db = Path(tmp) / "peer.sqlite"
        old = {}
        with Memory(db) as memory:
            desk = AdviceDesk(memory)
            for d, s in keys:
                a = find_action(d, s)
                old[d, s] = a
                desk.receive(Advice(f"scout-{d}-{s}", "scout", d, s, a, 0))
                desk.receive(Advice(f"echo-{d}-{s}", "echo", d, s, (a + 1) % 6, 0))
            assert desk.pending(0) == []
            verify(desk, 1)
        with Memory(db) as memory:
            desk = AdviceDesk(memory)
            initial = sum(desk.rule(*k) == old[k] for k in keys)
            trusts = [
                round(desk.reputation(peer, world.domains[0]), 3)
                for peer in ("scout", "echo")
            ]
            world.trigger_causal_shift(("alchemy", "optics"))
            changed = 0
            for d, s in keys:
                a = old[d, s]
                changed += world.step(d, s, a).stage_after != s + 1
                desk.receive(Advice(f"revisit-{d}-{s}", "scout", d, s, a, 2))
            verify(desk, 3)
            revoked = sum(desk.rule(*k) is None for k in keys)
            for d, s in keys:
                if desk.rule(d, s) is None:
                    desk.receive(
                        Advice(f"repair-{d}-{s}", "scout", d, s, find_action(d, s), 4)
                    )
            verify(desk, 5)
            final = sum(
                world.step(d, s, desk.rule(d, s)).stage_after == s + 1 for d, s in keys
            )
    return {
        "initial": initial,
        "rules": len(keys),
        "trust_scout_echo": trusts,
        "changed": changed,
        "revoked": revoked,
        "final": final,
    }


def colony(seed):
    def run(adaptive):
        world = HomeostaticColonyWorld(seed)
        crew = [Worker(seed + i, energy=0.50 + 0.13 * i) for i in range(4)]
        roles = Counter()
        mixed = consolidations = 0
        for tick in range(120):
            if tick == 60:
                world.trigger_midlife_catastrophe()
            assigned = []
            for w in crew:
                role = w.choose_role() if adaptive else "explore"
                roles[role] += 1
                assigned.append(role)
                if role == "sleep":
                    consolidations += len(w.traces)
                    w.rest()
                    continue
                if role == "forage":
                    domain, stage = "forage", 0
                elif role == "verify":
                    domain, stage = w.due_check
                else:
                    domain = world.domains[1 + int(w.rng.integers(3))]
                    stage = int(w.rng.integers(3))
                a = w.action(domain, stage, 6)
                out, delta = world.step(domain, stage, a)
                w.observe(domain, stage, a, out.stage_after == stage + 1, delta, 6)
                if w.energy < 0.25:
                    w.energy += world.draw_colony_energy(0.12)
                if w.energy <= 0:
                    w.starvations += 1
                    w.energy = 0.65
            mixed += int(len(set(assigned)) > 1)
        # Score retained rules against the world after all actions. No lookup while acting.
        verified = {
            (d, s)
            for w in crew
            for (d, s), a in (w.known | w.traces).items()
            if d != "forage" and world.step(d, s, a)[0].stage_after == s + 1
        }
        return {
            "roles": dict(sorted(roles.items())),
            "mixed_ticks": mixed,
            "starvations": sum(w.starvations for w in crew),
            "discovered_of_9": len(verified),
            "traces_consolidated": consolidations,
        }

    return {"adaptive": run(True), "explore_only": run(False)}


def theater(seed):
    def forecast(state, action):
        result = UnfoldmentPhysics.unfold(state, action)
        return Forecast(
            result.next_state,
            result.immediate_reward,
            result.next_state.vault_opened,
            result.next_state.failed,
        )

    # Only mix attributes encountered in the four training situations.
    combinations = list(
        itertools.product(
            sorted({s.chamber for s in TRAIN_SCENARIOS}),
            sorted({s.peer_stance for s in TRAIN_SCENARIOS}),
        )
    )
    np.random.default_rng(seed).shuffle(combinations)
    solved = cold = idle = online = 0
    with Memory(":memory:") as db:
        repertoire = Repertoire(db)
        for chamber, stance in combinations:
            scene = ScenarioState(chamber, stance, False, False, 0)
            plan = rehearse(scene, ACTIONS, forecast)
            idle += plan.expansions
            repertoire.keep(scene.signature(), plan)
        for scene in UNSEEN_COMPOUND_CRISES:
            cold += int(rehearse(scene, ACTIONS, forecast, budget=1).reaches_goal)

            def checked(s, a):
                nonlocal online
                online += 1
                return forecast(s, a)

            actions = repertoire.suggest(scene.signature(), scene, checked)
            current = scene
            for action in actions:
                current = UnfoldmentPhysics.unfold(current, action).next_state
                if current.failed or current.vault_opened:
                    break
            solved += int(current.vault_opened)
    return {
        "solved": solved,
        "cold": cold,
        "total": 4,
        "idle_forecasts": idle,
        "online_forecasts": online,
    }


def association(seed):
    rng = np.random.default_rng(seed)
    names = [f"m{i}" for i in rng.permutation(12)]
    cases = []
    with TemporaryDirectory() as temp:
        db = Path(temp) / "association.sqlite"
        with Memory(db) as memory:
            index = AssociationIndex(memory, 20)
            for i in range(4):
                a, b, t = names[3 * i : 3 * i + 3]
                x, y = f"cue{i}-1", f"cue{i}-2"
                for name, tags in [(a, [x]), (b, [y]), (t, [f"target{i}"])]:
                    index.store(name, tags, protected=True)
                index.connect(a, t)
                index.connect(b, t)
                cases.append(((x, y), t))
            for i in range(90):
                index.store(f"noise{i}", [f"noise-tag{i}"])
        with Memory(db) as memory:
            index = AssociationIndex(memory, 20)
            indirect = sum(index.recall(q, limit=1)[0][0] == t for q, t in cases)
            direct = sum(index.recall(q, hops=0, limit=1)[0][0] == t for q, t in cases)
            requested = {q[0] for q, _ in cases[:3]}
            blend = index.blend(requested, limit=3)
            return {
                "indirect": indirect,
                "direct": direct,
                "total": 4,
                "retained": memory.db.execute(
                    "SELECT count(*) FROM n2_memory"
                ).fetchone()[0],
                "blend_sources": len(blend.sources),
                "blend_matches": len(blend.matched),
                "blend_missing": len(blend.missing),
            }


def intuition(seed):
    world = SubtleClueWorld(seed)
    dictionary = {
        token: (sector, kind)
        for kind, table in (
            ("opportunity", world.opp_cues),
            ("danger", world.danger_cues),
        )
        for sector, words in table.items()
        for token in words
    }
    hits = hazards = first_hazards = abstain = veto = red = 0
    for i in range(40):
        scene = world.sample_episode(force_red_herring=i % 6 == 0)
        red += scene.is_red_herring
        r = attend(
            scene.ambient_ticks,
            dictionary,
            "opportunity",
            warning=scene.surface_warning_sector,
        )
        hits += r.chosen == scene.treasure_sector
        hazards += r.chosen == scene.ambush_sector
        first_hazards += r.first == scene.ambush_sector
        abstain += r.chosen is None
        veto += r.vetoed
    return {
        "episodes": 40,
        "red": red,
        "treasure": hits,
        "hazards": hazards,
        "first_hazards": first_hazards,
        "abstained": abstain,
        "veto": veto,
    }


def purpose(seed):
    world = MultiPurposeSubtleWorld(seed)
    words = {
        token: (s, kind if kind != "AMBUSH" else "danger")
        for (s, kind), tokens in world.cues_by_kind.items()
        for token in tokens
    }
    hits = veto = hazards = fixed = 0
    counts = Counter()
    with TemporaryDirectory() as temp:
        for half in range(2):
            with Memory(Path(temp) / "course.sqlite") as db:
                course = PurposeCourse(db, "resident", PURPOSES)
                for i in range(15 * half, 15 * (half + 1)):
                    active = course.active
                    scene = world.sample_episode(active, force_red_herring=i % 7 == 0)
                    r = attend(
                        scene.ambient_ticks,
                        words,
                        active,
                        warning=scene.surface_warning_sector,
                    )
                    control = attend(
                        scene.ambient_ticks,
                        words,
                        PURPOSES[0],
                        warning=scene.surface_warning_sector,
                    )
                    outcome = scene.sector_contents.get(r.chosen, "pass")
                    fixed += scene.sector_contents.get(control.chosen) == active
                    hits += outcome == active
                    hazards += outcome == "AMBUSH"
                    veto += r.vetoed
                    counts[active] += 1
                    course.observe(str(i), outcome)
    return {
        "hits": hits,
        "total": 30,
        "fixed_purpose_hits": fixed,
        "veto": veto,
        "hazards": hazards,
        "turns_per_goal": dict(counts),
    }


PROBES = (society, radio, colony, theater, association, intuition, purpose)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 36, 42, 99])
    parser.add_argument("--only", choices=[fn.__name__ for fn in PROBES])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        for fn in PROBES:
            if args.only is None or args.only == fn.__name__:
                print(
                    json.dumps(
                        {"seed": seed, "probe": fn.__name__, "result": fn(seed)},
                        sort_keys=True,
                    ),
                    flush=True,
                )
