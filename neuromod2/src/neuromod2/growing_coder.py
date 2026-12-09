"""A growing next-token coder, a small workshop readout and explicit SQLite weights."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import torch
from torch import nn

LEX = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|==|!=|<=|>=|->|\*\*|//|\n|[ \t]+|."
)
GATES = ("AND", "OR", "XOR")
SYMBOLS = ("&", "|", "^")
WIDTHS = (192, 224, 256, 320, 384, 448, 512, 576, 640, 768)


class GrowingCoder(nn.Module):
    def __init__(self, vocabulary=1024, hidden=192, embedding=96, context=6):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocabulary, embedding)
        self.input = nn.Linear(context * embedding, hidden)
        self.residual = nn.Linear(hidden, hidden)
        self.output = nn.Linear(hidden, vocabulary)

    def features(self, ids):
        first = self.input(self.embedding(ids).flatten(1)).tanh()
        return first + self.residual(first).tanh()

    def forward(self, ids):
        return self.output(self.features(ids))

    @torch.no_grad()
    def widen(self, width):
        old = self.input.out_features
        if width < old:
            raise ValueError("Cannot shrink an occupied coder")
        if width == old:
            return

        def linear(n, m):
            return nn.Linear(
                n, m, device=self.input.weight.device, dtype=self.input.weight.dtype
            )

        first = linear(self.input.in_features, width)
        middle = linear(width, width)
        last = linear(width, self.output.out_features)
        first.weight[:old].copy_(self.input.weight)
        first.bias[:old].copy_(self.input.bias)
        middle.weight[:old].zero_()
        middle.weight[:old, :old].copy_(self.residual.weight)
        middle.bias[:old].copy_(self.residual.bias)
        last.weight.zero_()
        last.weight[:, :old].copy_(self.output.weight)
        last.bias.copy_(self.output.bias)
        self.input, self.residual, self.output = first, middle, last

    @classmethod
    def from_numpy_release(cls, arrays):
        """Map all seven NumPy parameter arrays into the equivalent PyTorch graph."""
        vocab, embedding = arrays["E"].shape
        model = cls(
            vocab, arrays["b1"].size, embedding, arrays["W1"].shape[0] // embedding
        )
        mapping = {
            "embedding.weight": "E",
            "input.weight": "W1",
            "input.bias": "b1",
            "residual.weight": "W2",
            "residual.bias": "b2",
            "output.weight": "W_out",
            "output.bias": "b_out",
        }
        model.load_state_dict(
            {
                key: torch.from_numpy(
                    arrays[name].T.copy()
                    if name.startswith("W")
                    else arrays[name].copy()
                )
                for key, name in mapping.items()
            }
        )
        return model


class WorkshopCoder(nn.Module):
    """Use the dojo coder's features to select one of three gate instructions."""

    def __init__(self, coder, token_ids):
        super().__init__()
        self.coder = coder
        self.tokens = token_ids
        self.readout = nn.Linear(coder.input.out_features, len(GATES))
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def encode(self, cue):
        ids = [self.tokens.get(t, self.tokens["<UNK>"]) for t in LEX.findall(cue)]
        return torch.tensor(
            ([self.tokens["<PAD>"]] * self.coder.context + ids)[-self.coder.context :]
        ).unsqueeze(0)

    def scores(self, cue):
        h = self.coder.features(self.encode(cue))
        base = self.coder.output(h)[:, [self.tokens[t] for t in SYMBOLS]]
        return base + self.readout(h)

    @torch.no_grad()
    def learn_examples(self, examples):
        # Minimum-norm residual fitted to the observed workbench gate labels.
        h = torch.cat([self.coder.features(self.encode(c)) for c, _ in examples])
        x = torch.cat((h, torch.ones((len(h), 1))), dim=1).double()
        targets = (
            torch.nn.functional.one_hot(
                torch.tensor([GATES.index(g) for _, g in examples]), 3
            )
            * 8.0
        )
        base = self.coder.output(h)[:, [self.tokens[t] for t in SYMBOLS]]
        beta = torch.linalg.lstsq(
            x, (targets - base).double(), driver="gelsd"
        ).solution.float()
        self.readout.weight.copy_(beta[:-1].T)
        self.readout.bias.copy_(beta[-1])


def sqlite_tensors(db, module):
    """Deduplicate exact little-endian tensors across round snapshots."""
    db.execute(
        "CREATE TABLE IF NOT EXISTS coder_tensors(sha TEXT PRIMARY KEY, data BLOB NOT NULL)"
    )
    inventory = {}
    for name, tensor in module.state_dict().items():
        array = tensor.detach().cpu().numpy().astype("<f4", copy=False)
        raw = array.tobytes()
        digest = hashlib.sha256(raw).hexdigest()
        db.execute("INSERT OR IGNORE INTO coder_tensors VALUES(?,?)", (digest, raw))
        inventory[name] = [list(array.shape), digest]
    return inventory


def restore(db, model, inventory):
    state = {}
    for name, (shape, digest) in inventory.items():
        raw = db.execute(
            "SELECT data FROM coder_tensors WHERE sha=?", (digest,)
        ).fetchone()[0]
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Damaged tensor " + name)
        state[name] = torch.from_numpy(
            np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        )
    model.load_state_dict(state, strict=True)


def record(db, seed, role, obj):
    raw = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    db.execute(
        "INSERT INTO states VALUES(?,?,?,?)",
        (seed, role, raw, hashlib.sha256(raw).hexdigest()),
    )


def state(db, seed, role):
    row = db.execute(
        "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
    ).fetchone()
    if not row:
        raise KeyError((seed, role))
    if hashlib.sha256(row[0]).hexdigest() != row[1]:
        raise ValueError("Damaged state " + role)
    return json.loads(row[0])


def load_coder(database, seed=7, workshop=False):
    path = Path(database).resolve().as_uri() + "?mode=ro"
    from contextlib import closing

    with closing(sqlite3.connect(path, uri=True)) as db:
        data = state(db, seed, "dojo.coder")
        net = GrowingCoder(len(data["vocabulary"]), data["hidden"])
        restore(db, net, data["tensors"])
        model = WorkshopCoder(net, {v: i for i, v in enumerate(data["vocabulary"])})
        if workshop:
            restore(db, model.readout, state(db, seed, "workshop.coder")["readout"])
        return model.eval()
