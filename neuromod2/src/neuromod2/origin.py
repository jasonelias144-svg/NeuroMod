"""A v33 resident with a trainable v144 fast-path decision and a shared evidence board."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn

from .growing_coder import GrowingCoder, restore, state
from .portable_coder import PortableCoder

SEEDS = (7, 19, 36, 42, 99)
PREFIX = "NeuroMod2-v33.0.0-full/"
PARENT_DB_SHA256 = "dc8ad7278bb5bfe08eb1514ea83b6418a7bc6312dad6cee420004ef07e67a853"


@contextmanager
def parent_database(archive):
    with ZipFile(archive) as z:
        data = z.read(PREFIX + "model.sqlite")
    if hashlib.sha256(data).hexdigest() != PARENT_DB_SHA256:
        raise ValueError("Unexpected v33 resident database")
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(data)
        del data
        yield db


class OriginResident(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.router = nn.Sequential(
            nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    @classmethod
    def from_parent(cls, db, seed):
        words = state(db, seed, "dojo.coder")["vocabulary"]
        data = state(db, seed, "portable.coder")
        base = PortableCoder(
            GrowingCoder(len(words), data["width"]), {w: i for i, w in enumerate(words)}
        )
        restore(db, base, data["tensors"])
        restore(db, base.priority, state(db, seed, "bench.probes")["tensors"])
        return cls(base).eval()

    @torch.no_grad()
    def trust(self, signals):
        values = torch.as_tensor(signals, dtype=torch.float32)
        if (
            values.shape[-1:] != (8,)
            or not torch.isfinite(values).all()
            or ((values < 0) | (values > 1)).any()
        ):
            raise ValueError("Expected eight finite signals between zero and one")
        return self.router(values).squeeze(-1).sigmoid()


def load_route(overlay, resident, seed, phase):
    restore(
        overlay, resident.router, state(overlay, seed, "origin." + phase)["tensors"]
    )
    return resident.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path.cwd())
    p.add_argument("--seed", type=int, choices=SEEDS, default=7)
    p.add_argument("--phase", choices=["course", "commons"], default="commons")
    p.add_argument("--signals", type=float, nargs=8, default=[1.0] * 8)
    p.add_argument(
        "--desk", choices=["garden", "gallery", "observatory"], default="garden"
    )
    p.add_argument("--prompt", default="def pulse(n):")
    a = p.parse_args()
    torch.set_num_threads(1)
    with (
        parent_database(a.directory / "parent.zip") as parent,
        closing(
            sqlite3.connect(
                (a.directory / "resident.sqlite").resolve().as_uri() + "?mode=ro",
                uri=True,
            )
        ) as overlay,
    ):
        m = load_route(
            overlay, OriginResident.from_parent(parent, a.seed), a.seed, a.phase
        )
        prob = float(m.trust(a.signals))
        with torch.no_grad():
            codes = m.base.coder(m.base.encode(a.prompt))[0].topk(5).indices.tolist()
        vocab = sorted(m.base.tokens, key=m.base.tokens.get)
        print(
            json.dumps(
                {
                    "resident": a.seed,
                    "phase": a.phase,
                    "fast_path_score": prob,
                    "route": "reuse" if prob >= 0.5 else "measure",
                    "switch_order": m.base.probe_order(a.desk),
                    "next_tokens": [vocab[i] for i in codes],
                }
            )
        )


if __name__ == "__main__":
    main()
