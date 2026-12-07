"""A learned perspective, a critic/partner pair, and bounded inquiry journals."""

import json
from importlib.resources import files

import numpy as np
import torch
from torch import nn


class Perspective(nn.Module):
    """Four logits over a progressively available ten-component observation."""

    def __init__(self, stage):
        super().__init__()
        if stage not in (1, 2, 3, 4):
            raise ValueError("stage must be 1 through 4")
        self.stage = stage
        self.head = nn.Linear(10, 4, bias=False, dtype=torch.float64)

    def features(self, raw, context):
        x = torch.as_tensor(raw, dtype=torch.float64)
        sign = 2 * context - 1
        return torch.stack(
            [
                x.new_tensor(1.0),
                *x[:4],
                *(x[4:6] * (self.stage >= 2)),
                (x[6] * x[8] + x[7] * x[9]) * (self.stage >= 3),
                *(x[10:12] * sign * (self.stage >= 4)),
            ]
        )

    @torch.no_grad()
    def fit(self, samples):
        x = torch.stack([self.features(raw, ctx) for raw, ctx, _ in samples])
        y = nn.functional.one_hot(
            torch.tensor([label for _, _, label in samples]), 4
        ).to(x)
        ridge = torch.eye(x.shape[1], dtype=x.dtype) * 0.12
        self.head.weight.copy_(torch.linalg.solve(x.T @ x + ridge, x.T @ y).T)
        return self

    @torch.inference_mode()
    def predict(self, raw, context):
        return int(self.head(self.features(raw, context)).argmax())

    def snapshot(self):
        return {"stage": self.stage, "weights": self.head.weight.tolist()}

    @classmethod
    def restore(cls, data):
        model = cls(data["stage"])
        model.head.load_state_dict(
            {"weight": torch.tensor(data["weights"], dtype=torch.float64)}
        )
        return model.eval()

    @classmethod
    def shipped(cls):
        return cls.restore(
            json.loads(files("neuromod2").joinpath("perspective.json").read_bytes())
        )


class Journal:
    """Pin the first and most recent entries. Keep salient intermediate evidence."""

    def __init__(self, limit=10):
        if limit < 2:
            raise ValueError("a journal needs room for an anchor and a current entry")
        self.limit = limit
        self.entries = []

    def add(self, value, salience):
        self.entries.append((value, float(salience)))
        if len(self.entries) > self.limit:
            del self.entries[
                min(range(1, len(self.entries) - 1), key=lambda i: self.entries[i][1])
            ]


def synthesize(thesis, proposals, limits, *, partner=True):
    """Retain one admissible addition per turn using only public counterexamples."""
    position = np.array(thesis, dtype=float)
    for dim, limit in limits.items():
        if abs(position[dim]) > limit:
            position[dim] = 0
    if partner:
        for proposal in proposals:
            candidates = [
                d
                for d, x in enumerate(proposal)
                if abs(x) > 0.18 and abs(x) <= limits.get(d, float("inf"))
            ]
            if candidates:
                d = max(
                    candidates,
                    key=lambda i: abs(proposal[i]) * abs(proposal[i] - position[i]),
                )
                position[d] = proposal[d]
    return position.tolist()


def contemplate(state, origin, revisited, turn):
    traps, depths = np.array(state[:4]), np.array(state[4:])
    if (
        not revisited
        and turn >= 6
        and float(np.mean(traps)) < np.mean(origin[:4]) * 0.45
    ):
        return "SPIRAL_REVISIT", None, None
    if max(traps) > 0.3:
        return "CRITIC_CONTRACT", int(traps.argmax()), None
    return "PARTNER_EXPAND", None, int(depths.argmin())


class CommonsSteward:
    def __init__(self):
        self.extractions = {}

    def choose(self, neighbors, commons):
        for key, vitality, action, distress in neighbors:
            self.extractions[key] = (
                min(3, self.extractions.get(key, 0) + 1)
                if action == "EXTRACT_GREEDY"
                else self.extractions.get(key, 0)
            )
        distressed = [
            n
            for n in neighbors
            if n[3] > 0.52 and n[1] < 0.65 and n[2] != "EXTRACT_GREEDY"
        ]
        if distressed:
            return "MUTUAL_AID", min(distressed, key=lambda n: n[1])[0]
        for key, _, action, _ in neighbors:
            if action == "EXTRACT_GREEDY" and self.extractions[key] >= 2:
                return "ENFORCE_BOUNDARY", key
        return ("RESTORE_COMMONS" if commons < 0.55 else "CONTRIBUTE_FAIR"), None


def chapter_choice(anchor, current, shift, shock, journal):
    if shock:
        prior = next(
            (
                item["chapter"]
                for item, _ in reversed(journal.entries)
                if item["choice"] == "grow"
            ),
            None,
        )
        return "recover", prior
    core = np.asarray(current) + shift[:3]
    alignment = float(core @ anchor) / (
        np.linalg.norm(core) * np.linalg.norm(anchor) + 1e-12
    )
    return ("grow" if alignment >= 0.90 else "decline"), None


class LibrarySearch:
    """Beam traversal with bounded, post-answer corrections for recurring queries."""

    def __init__(self, width=3):
        self.width = width
        self.bridges = []

    def query(self, nodes, vector, use_bridges=True):
        q = np.asarray(vector)
        cost = 0
        if use_bridges and self.bridges:
            similarities = [float(q @ signature) for signature, _ in self.bridges]
            cost += len(similarities)
            i = int(np.argmax(similarities))
            if similarities[i] >= 0.91:
                return self.bridges[i][1], cost
        frontier = ["ROOT"]
        for _ in range(4):
            children = [child for key in frontier for child in nodes[key].children_ids]
            cost += len(children)
            frontier = sorted(
                children, key=lambda k: float(q @ nodes[k].signature), reverse=True
            )[: self.width]
        return frontier[0], cost

    def correct(self, vector, answer):
        self.bridges.append((list(vector), answer))
        self.bridges = self.bridges[-12:]


class PerspectiveLedger:
    """Write-once observations and a separate series of interpretations in resident SQLite."""

    def __init__(self, db):
        self.db = db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS n5_observation(
                id TEXT PRIMARY KEY, context INTEGER NOT NULL, raw TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS n5_reading(
                observation TEXT NOT NULL REFERENCES n5_observation(id),
                stage INTEGER NOT NULL, prediction INTEGER NOT NULL,
                PRIMARY KEY(observation,stage));
        """)

    def observe(self, ident, context, raw):
        encoded = json.dumps(list(raw), separators=(",", ":"), allow_nan=False)
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO n5_observation VALUES(?,?,?)",
                (ident, context, encoded),
            )
            existing = self.db.execute(
                "SELECT context,raw FROM n5_observation WHERE id=?", (ident,)
            ).fetchone()
            if existing != (context, encoded):
                raise ValueError("an archived observation cannot change")

    def revisit(self, model):
        with self.db:
            for ident, context, raw in self.db.execute(
                "SELECT id,context,raw FROM n5_observation ORDER BY id"
            ):
                prediction = model.predict(json.loads(raw), context)
                self.db.execute(
                    "INSERT OR IGNORE INTO n5_reading VALUES(?,?,?)",
                    (ident, model.stage, prediction),
                )
                existing = self.db.execute(
                    "SELECT prediction FROM n5_reading WHERE observation=? AND stage=?",
                    (ident, model.stage),
                ).fetchone()
                if existing != (prediction,):
                    raise ValueError("this stage already has another interpretation")

    def records(self):
        for ident, ctx, raw in self.db.execute(
            "SELECT id,context,raw FROM n5_observation ORDER BY id"
        ):
            readings = self.db.execute(
                "SELECT prediction FROM n5_reading WHERE observation=? ORDER BY stage",
                (ident,),
            )
            yield {
                "id": ident,
                "context": ctx,
                "x": json.loads(raw),
                "predictions": [r[0] for r in readings],
            }
