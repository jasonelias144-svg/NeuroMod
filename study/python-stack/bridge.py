"""A route-choice experiment using the public Open Worlds grid kernel."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch

from probe import SEEDS, ModuleMemoryDB, examples, neuron, train_neuron

CORE_SHA256 = "9fbff327a88921deaf3d2127c683cf2f92a482a15bd601f1e11b50f60f3d4a29"
START, GATE, HOME = (0, 1), (2, 1), (4, 1)
# Each condition uses the same public cues, recorded episodes of its own, and movement code.
CONDITIONS = {
    "fresh": (False, False, True),
    "weights": (True, False, True),
    "memory": (False, True, True),
    "both": (True, True, True),
    "crossings-only": (True, True, False),
}
CEDAR = {
    "before": [("first-open", True), ("first-closure", False)],
    "return": [("still-closed", False), ("first-reopening", True), ("return-open", True)],
    "restart": [("restart-open", True)],
}


class Resident:
    """One actor. Route choice uses the cue and their own last observation of this site."""
    def __init__(self, model, db, memory, observe_detour):
        self.model = model
        self.db = db
        self.memory = memory
        self.observe_detour = observe_detour
        self.route = None
        self.prior = None
        self.evidence = None
        self.attempted_gate = False
        self.diverted = False

    def observe_gate(self, site, obs, is_open, source):
        if self.evidence is None:
            self.evidence = {"open": is_open, "source": source,
                             "tick": obs.tick, "position": list(obs.position)}
            if self.memory is not None:
                self.memory.store_experience(site, self.evidence, verified=True)

    def act(self, obs):
        from world.core import Move
        sign = json.loads(obs.orientation)
        site = sign["site"]
        x, y = obs.position
        if self.route is None:
            if self.db is not None:
                row = self.db.execute(
                    "SELECT output_json FROM episodes WHERE task=? AND verified=1 "
                    "ORDER BY id DESC LIMIT 1", (site,)
                ).fetchone()
                if row:
                    self.prior = json.loads(row[0])
            with torch.inference_mode():
                self.logit = self.model(torch.tensor(sign["cue"], dtype=torch.float64)).item()
            use_shortcut = self.prior["open"] if self.prior is not None else self.logit >= 0
            self.route = "shortcut" if use_shortcut else "detour"

        if self.attempted_gate:
            if obs.position == GATE:
                self.observe_gate(site, obs, True, "crossed")
            elif obs.position == (1, 1) and obs.occupied(GATE):
                self.observe_gate(site, obs, False, "blocked crossing")
                self.diverted = True
            else:
                raise RuntimeError("Unexpected outcome of the attempted crossing")
            self.attempted_gate = False

        if self.route == "detour" or self.diverted:
            if (x, y) == (2, 0) and self.observe_detour:
                self.observe_gate(site, obs, not obs.occupied(GATE), "view from detour")
            if y == 1:
                return Move(0, -1)
            return Move(1, 0) if x < HOME[0] else Move(0, 1)

        self.attempted_gate = (x, y) == (1, 1)
        return Move(1, 0)


class ClosedGate:
    def act(self, obs):
        from world.core import Wait
        return Wait()


def walk(seed, phase, site, cue, is_open, resident):
    from world.core import World
    # The sign contains exactly the public site ID and cue; gate occupancy is kernel state.
    sign = {"site": site, "cue": cue.tolist()}
    world = World(5, 2, seed=seed, view_radius=1, orientation=json.dumps(sign),
                  rules_version="neuromod-bridge-1")
    world.add("resident", resident, START)
    if not is_open:
        world.add("closed-gate", ClosedGate(), GATE)
    for _ in range(10):
        world.step()
        if world.position("resident") == HOME:
            break
    if world.position("resident") != HOME or not World.verify_log(world.log):
        raise RuntimeError("Incomplete walk or broken kernel log")
    if any(e["kind"] in ("agent_error", "invalid_action") for e in world.log):
        raise RuntimeError("Kernel recorded a failed agent or invalid action")
    moves = [e["data"]["to"] for e in world.log if e["kind"] == "moved" and e["agent"] == "resident"]
    blocked = sum(e["kind"] == "blocked" and e["agent"] == "resident" for e in world.log)
    route = {(1, 1): "shortcut", (0, 0): "detour"}[tuple(moves[0])]
    if route != resident.route or moves[-1] != list(HOME) or len(moves) + blocked != world.tick:
        raise RuntimeError("Resident report disagrees with resolved actions")
    return dict(seed=seed, phase=phase, sign=sign, gate_open=is_open, route=route,
                ticks=world.tick, blocked=blocked, logit=resident.logit, prior=resident.prior,
                evidence=resident.evidence, log=world.log)


def cedar_visits(phase, extra_closed):
    visits = list(CEDAR[phase])
    if phase == "return":
        visits[1:1] = [(f"extra-closed-{i + 1}", False) for i in range(extra_closed)]
    return visits


def phase_worker(root, phase, extra_closed):
    for seed in SEEDS:
        train_rng, test_rng, cedar_rng = np.random.SeedSequence(seed).spawn(3)
        rows, targets = examples(test_rng, 16)
        cedar_cue = examples(cedar_rng, 1)[0]
        cedar_cue = cedar_cue[cedar_cue[:, 0] > 0][0]
        folder = root / str(seed)
        if phase == "before":
            folder.mkdir()
            model, _ = train_neuron(*examples(train_rng, 32))
            torch.save(model.state_dict(), folder / "weights.pt")
        visits = []
        if phase == "before":
            visits.extend(("ordinary", f"junction-{i}", row, bool(label))
                          for i, (row, label) in enumerate(zip(rows, targets)))
        visits.extend((name, "Cedar", cedar_cue, is_open) for name, is_open in cedar_visits(phase, extra_closed))
        for condition, (trained, recall, observe_detour) in CONDITIONS.items():
            with ExitStack() as stack:
                model = neuron()
                if trained:
                    model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
                model.eval()
                db = memory = None
                if recall:
                    path = folder / f"{condition}.db"
                    memory = stack.enter_context(closing(ModuleMemoryDB(str(path))))
                    db = stack.enter_context(closing(sqlite3.connect(path)))
                for name, site, cue, is_open in visits:
                    actor = Resident(model, db, memory, observe_detour)
                    record = walk(seed, name, site, cue, is_open, actor)
                    print(json.dumps(dict(condition=condition, **record), separators=(",", ":")))


def summarize(records, dest, extra_closed):
    from world.core import World
    stats = {name: Counter() for name in CONDITIONS}
    traces = {}
    previous = {}
    visits_seen = set()
    for r in records:
        if not World.verify_log(r["log"]):
            raise ValueError("Invalid kernel log in receipt")
        name = r["condition"]
        seed, site = r["seed"], r["sign"]["site"]
        key = (name, seed, site)
        visit = (*key, r["phase"])
        if visit in visits_seen:
            raise ValueError(f"Duplicate visit {visit}")
        visits_seen.add(visit)
        _, recall, _ = CONDITIONS[name]
        entered = [e for e in r["log"] if e["kind"] == "entered"]
        gate_occupied = any(e["data"]["pos"] == list(GATE) for e in entered)
        if r["gate_open"] == gate_occupied:
            raise ValueError(f"Gate label disagrees with the world at {visit}")
        if r["prior"] != previous.get(key):
            raise ValueError(f"Wrong previous experience at {visit}")
        evidence = r["evidence"]
        if evidence is not None and recall:
            previous[key] = evidence
        events = [e for e in r["log"] if e["agent"] == "resident"]
        positions = [e["data"]["to"] for e in events if e["kind"] == "moved"]
        collisions = sum(e["kind"] == "blocked" for e in events)
        first_step = [1, 1] if r["route"] == "shortcut" else [0, 0]
        if (not positions or positions[0] != first_step or positions[-1] != list(HOME) or
                len(positions) + collisions != r["ticks"] or collisions != r["blocked"]):
            raise ValueError(f"Arrival or cost disagrees with kernel log at {visit}")
        if evidence is not None:
            pos = list(START)
            for event in events:
                if event["kind"] == "moved" and event["tick"] < evidence["tick"]:
                    pos = event["data"]["to"]
            locations = {"crossed": list(GATE), "blocked crossing": [1, 1],
                         "view from detour": [2, 0]}
            if (pos != evidence["position"] or pos != locations[evidence["source"]]
                    or evidence["open"] == gate_occupied):
                raise ValueError(f"Unsubstantiated bridge observation at {visit}")
        stats[name]["home"] += 1
        stats[name]["ticks"] += r["ticks"]
        stats[name]["blocked"] += r["blocked"]
        if r["phase"] == "ordinary":
            stats[name]["new_sites"] += 1
            stats[name]["new_correct"] += int((r["route"] == "shortcut") == r["gate_open"])
        else:
            traces.setdefault((name, r["seed"]), []).append(r)

    phases = [label for phase in CEDAR for label, _ in cedar_visits(phase, extra_closed)]
    for name in CONDITIONS:
        if stats[name]["new_sites"] != len(SEEDS) * 32:
            raise ValueError(f"Incomplete set of ordinary junctions for {name}")
        for seed in SEEDS:
            if any((name, seed, f"junction-{i}", "ordinary") not in visits_seen for i in range(32)):
                raise ValueError(f"Missing ordinary junction for {name}, seed {seed}")
            if [r["phase"] for r in traces[name, seed]] != phases:
                raise ValueError(f"Incomplete Cedar itinerary for {name}, seed {seed}")
    with (dest / "cedar.tsv").open("w") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(["condition", "seed", "visit", "gate", "prior", "route", "ticks",
                         "blocked", "observation", "log_head"])
        for (name, seed), visits in traces.items():
            for r in visits:
                prior, evidence = r["prior"], r["evidence"]
                writer.writerow([name, seed, r["phase"], "open" if r["gate_open"] else "closed",
                                 ("open" if prior["open"] else "closed") if prior else "none",
                                 r["route"], r["ticks"], r["blocked"],
                                 evidence["source"] if evidence else "none", r["log"][-1]["hash"]])
    return stats


def digest_ledger(receipts, dest, extra_closed):
    with gzip.open(receipts, "rt") as ledger:
        stats = summarize((json.loads(line) for line in ledger), dest, extra_closed)
    (dest / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def replay(folder, extra_closed):
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        stats = digest_ledger(folder / "walks.jsonl.gz", dest, extra_closed)
        for filename in ("cedar.tsv", "summary.json"):
            if (folder / filename).read_bytes() != (dest / filename).read_bytes():
                raise ValueError(f"Replay disagrees with {filename}")
    print(f"Verified {sum(counts['home'] for counts in stats.values())} walks")


def run(worlds, dest, extra_closed):
    dest.mkdir(parents=True, exist_ok=False)
    receipts = dest / "walks.jsonl.gz"
    with ExitStack() as stack:
        scratch = stack.enter_context(tempfile.TemporaryDirectory())
        compressed = stack.enter_context(gzip.GzipFile(str(receipts), "wb", mtime=0))
        ledger = stack.enter_context(io.TextIOWrapper(compressed, encoding="utf-8", newline="\n"))
        for phase in CEDAR:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--open-worlds", str(worlds),
                   "--phase", phase, "--work", scratch, "--extra-closed", str(extra_closed)]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
                for line in proc.stdout:
                    ledger.write(line)
                if proc.wait():
                    raise RuntimeError(f"Study phase failed: {phase}")
    print(json.dumps(digest_ledger(receipts, dest, extra_closed), indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--open-worlds", required=True, type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    cli.add_argument("--extra-closed", type=int, default=0, help="Additional return visits during closure")
    cli.add_argument("--phase", choices=CEDAR)
    cli.add_argument("--work", type=Path)
    args = cli.parse_args()
    if args.extra_closed < 0:
        cli.error("--extra-closed must be nonnegative")
    worlds = args.open_worlds.resolve()
    if hashlib.sha256((worlds / "world/core.py").read_bytes()).hexdigest() != CORE_SHA256:
        cli.error("Expected the Open Worlds core identified in bridge.md")
    sys.path.insert(0, str(worlds))
    if args.phase and args.work:
        phase_worker(args.work, args.phase, args.extra_closed)
    elif args.replay and not args.phase:
        replay(args.replay, args.extra_closed)
    elif args.out and not args.phase:
        run(worlds, args.out, args.extra_closed)
    else:
        cli.error("Specify --out with a new results directory")
