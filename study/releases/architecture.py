"""Count restorable PyTorch role checkpoints and the historical executive in two releases."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from torch import nn
from neuromod2.control import MotorBank
from load_models import load


def modules(value):
    if isinstance(value, nn.Module):
        yield value
    elif isinstance(value, MotorBank):
        yield from value.motors
    elif isinstance(value, tuple):
        for item in value:
            yield from modules(item)


def census(path):
    by_seed = {}
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:

        def document(name):
            blob, digest = db.execute(
                "SELECT data,sha256 FROM documents WHERE name=?", (name,)
            ).fetchone()
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError(name)
            return json.loads(blob)

        executive = document("executive_weights.json")
        blueprint = document("blueprint.json")
        ladder = document("benchmarks.json")
        seeds = [
            s for (s,) in db.execute("SELECT DISTINCT seed FROM states ORDER BY seed")
        ]
        rows = db.execute("SELECT COUNT(*) FROM states").fetchone()[0]
        for seed in seeds:
            roles = [
                r
                for (r,) in db.execute(
                    "SELECT role FROM states WHERE seed=? ORDER BY role", (seed,)
                )
            ]
            counted = {}
            for role in roles:
                resident = load(role, seed, path)
                group = list(modules(resident))
                if not group:
                    continue
                params = {id(p): p for m in group for p in m.parameters()}
                buffers = {id(b): b for m in group for b in m.buffers()}
                counted[role] = {
                    "trainable_scalars": sum(
                        p.numel() for p in params.values() if p.requires_grad
                    ),
                    "frozen_scalars": sum(
                        p.numel() for p in params.values() if not p.requires_grad
                    ),
                    "buffer_scalars": sum(b.numel() for b in buffers.values()),
                }
                if role in (
                    "systems.amplifier",
                    "poetics.foundation",
                    "commons.reader",
                    "plaza.entry",
                    "errand.return",
                    "presence.entry",
                    "greeting.coarse",
                    "greeting.return",
                    "timing.entry",
                    "rendezvous.warm",
                    "rendezvous.consolidated",
                    "metric.entry",
                    "survey.paced",
                    "survey.mapped",
                    "buffer.entry",
                    "window.adapted",
                    "ear.entry",
                    "counterpoint.grown",
                    "canary.entry",
                    "yard.grown",
                    "director.entry",
                    "exchange.grown",
                    "coder.entry",
                    "bench.grown",
                ):
                    counted[role]["graph"] = resident.architecture()
            by_seed[str(seed)] = {
                "roles": len(roles),
                "torch_roles": len(counted),
                "by_role": counted,
                **{
                    k: sum(row[k] for row in counted.values())
                    for k in ("trainable_scalars", "frozen_scalars", "buffer_scalars")
                },
            }
    neurons = executive["order1_policy"]["neurons"]
    return {
        "version": ladder["version"],
        "original": {
            "orders": blueprint["order"],
            "order1_neurons": len(neurons),
            "order1_q_values": sum(len(n["q_weights"]) for n in neurons),
            "gate_q_values": sum(
                len(row)
                for gate in ("order2_inner_gate", "order3_outer_gate")
                for row in executive[gate]["gate_q"].values()
            ),
            "rungs": len(ladder["rungs"]),
        },
        "sqlite_states": rows,
        "native_by_seed": by_seed,
    }


def compare(previous, current_db):
    with TemporaryDirectory() as temp, ZipFile(previous) as z:
        db = Path(temp) / "previous.sqlite"
        db.write_bytes(z.read(previous.stem + "/model.sqlite"))
        return {
            "scope": "Each seed counted separately. Count PyTorch Parameters and registered buffers from public role loaders, including control and before/after snapshots. Separate historical executive. Plain-data records and non-PyTorch coefficients excluded. These totals describe saved checkpoints, not one active network.",
            "previous": census(db),
            "current": census(current_db),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--previous", type=Path, required=True, help="Previous full release ZIP"
    )
    p.add_argument(
        "--database", type=Path, default=Path(__file__).with_name("model.sqlite")
    )
    args = p.parse_args()
    print(json.dumps(compare(args.previous, args.database), indent=2, sort_keys=True))
