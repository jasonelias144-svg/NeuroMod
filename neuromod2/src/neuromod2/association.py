"""A bounded resident-owned associative index with source-preserving recall."""

import json
from dataclasses import dataclass

import torch

from .storage import Memory


@dataclass(frozen=True)
class Association:
    sources: tuple[str, ...]
    matched: frozenset[str]
    missing: frozenset[str]


class AssociationIndex:
    def __init__(self, memory: Memory, capacity=48):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.db = memory.db
        self.capacity = capacity
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS n2_memory(
                id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, tags TEXT NOT NULL,
                protected INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS n2_link(
                source TEXT REFERENCES n2_memory(name) ON DELETE CASCADE,
                target TEXT REFERENCES n2_memory(name) ON DELETE CASCADE,
                strength REAL NOT NULL, PRIMARY KEY(source,target));
        """)
        if self.db.execute("SELECT count(*) FROM n2_memory").fetchone()[0] > capacity:
            raise ValueError("capacity is smaller than the existing index")

    def store(self, name, tags, *, protected=False):
        tags = sorted(set(tags))
        if not name or not tags or not all(isinstance(t, str) and t for t in tags):
            raise ValueError("a memory needs a name and nonempty string tags")
        with self.db:
            self.db.execute(
                """INSERT INTO n2_memory(name,tags,protected) VALUES(?,?,?)
                ON CONFLICT(name) DO UPDATE SET tags=excluded.tags,protected=excluded.protected""",
                (name, json.dumps(tags), int(protected)),
            )
            count = self.db.execute("SELECT count(*) FROM n2_memory").fetchone()[0]
            if count > self.capacity:
                deleted = self.db.execute("""DELETE FROM n2_memory WHERE id=(
                    SELECT id FROM n2_memory WHERE protected=0 ORDER BY id LIMIT 1)""")
                if deleted.rowcount == 0:
                    raise ValueError("all memory slots are protected")
        return (
            self.db.execute("SELECT 1 FROM n2_memory WHERE name=?", (name,)).fetchone()
            is not None
        )

    def connect(self, source, target, strength=1.0):
        if source == target or not 0 < strength <= 1:
            raise ValueError("link requires distinct endpoints and a strength in (0,1]")
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO n2_link VALUES(?,?,?)",
                (source, target, strength),
            )

    def recall(self, cues, *, hops=2, limit=3):
        if hops < 0 or limit < 0:
            raise ValueError("negative recall bound")
        cues = set(cues)
        # Read nodes and edges from the same SQLite snapshot during concurrent eviction.
        graph = self.db.execute("""
            SELECT m.name,m.tags,l.target,l.strength FROM n2_memory m
            LEFT JOIN n2_link l ON l.source=m.name ORDER BY m.name,l.target
        """).fetchall()
        rows = list({name: tags for name, tags, _, _ in graph}.items())
        names = {name: i for i, (name, _) in enumerate(rows)}
        wave = torch.tensor(
            [len(cues.intersection(json.loads(t))) for _, t in rows],
            dtype=torch.float64,
        )
        best = wave.clone()
        edges = torch.zeros((len(rows), len(rows)), dtype=torch.float64)
        for source, _, target, weight in graph:
            if target is not None:
                edges[names[source], names[target]] = weight
        for _ in range(hops):
            wave = 0.8 * (wave @ edges)
            best = torch.maximum(best, wave)
        return [
            (rows[i][0], best[i].item())
            for i in best.argsort(descending=True, stable=True).tolist()[:limit]
            if best[i] > 0
        ]

    def blend(self, cues, limit=3):
        if limit < 0:
            raise ValueError("negative source limit")
        requested = set(cues)
        missing = set(requested)
        sources = []
        tags = {
            k: set(json.loads(v))
            for k, v in self.db.execute("SELECT name,tags FROM n2_memory ORDER BY name")
        }
        while missing and tags and len(sources) < limit:
            best = max(tags, key=lambda k: len(tags[k] & missing))
            gained = tags.pop(best) & missing
            if not gained:
                break
            sources.append(best)
            missing -= gained
        return Association(
            tuple(sources), frozenset(requested - missing), frozenset(missing)
        )
