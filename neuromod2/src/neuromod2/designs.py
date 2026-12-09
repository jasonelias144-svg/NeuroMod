"""Generate temporary combinations, then commission an independent check per brief."""

import itertools
import json
import random


def proposals(slots, seed):
    """Visit the finite product without replacement, using constant extra permutation state."""
    import math

    pools = [tuple(pool) for pool in slots]
    if not pools or any(not pool for pool in pools):
        return
    n = math.prod(map(len, pools))
    rng = random.Random(seed)
    index = rng.randrange(n)
    step = rng.randrange(1, n + 1)
    while math.gcd(step, n) != 1:
        step = step % n + 1
    for _ in range(n):
        x = index
        combination = []
        for pool in pools:
            x, offset = divmod(x, len(pool))
            combination.append(pool[offset])
        yield tuple(combination)
        index = (index + step) % n


class DesignDesk:
    def __init__(self, memory, capacity=24):
        if capacity < 1:
            raise ValueError("positive archive capacity required")
        self.db = memory.db
        self.capacity = capacity
        self.db.execute("""CREATE TABLE IF NOT EXISTS n3_design(
            id INTEGER PRIMARY KEY, brief TEXT UNIQUE NOT NULL, parts TEXT NOT NULL)""")

    def search(self, brief, ideas, verify, *, side_briefs=(), budget=400):
        """Nothing is filed unless the host verifies it for that specific brief."""
        if budget < 0:
            raise ValueError("negative search budget")
        tasks = list(dict.fromkeys([brief, *side_briefs]))
        best = {}
        tried = 0
        for idea in itertools.islice(ideas, budget):
            tried += 1
            for task in tasks:
                score = verify(task, idea)
                if score is not None and (task not in best or score > best[task][0]):
                    best[task] = (score, idea)
        with self.db:
            # A fresh search may abstain. Retain older entries only if still verifiable.
            for task in tasks:
                old = self.recall(task)
                if old is not None:
                    score = verify(task, old)
                    if score is None:
                        self.db.execute("DELETE FROM n3_design WHERE brief=?", (task,))
                    elif task not in best or score >= best[task][0]:
                        best[task] = (score, old)
                if task in best:
                    self.db.execute(
                        "INSERT OR REPLACE INTO n3_design(brief,parts) VALUES(?,?)",
                        (task, json.dumps(best[task][1])),
                    )
            self.db.execute(
                "DELETE FROM n3_design WHERE id IN (SELECT id FROM n3_design ORDER BY id DESC LIMIT -1 OFFSET ?)",
                (self.capacity,),
            )
        return {task: idea for task, (_, idea) in best.items()}, tried

    def recall(self, brief):
        row = self.db.execute(
            "SELECT parts FROM n3_design WHERE brief=?", (brief,)
        ).fetchone()
        return tuple(json.loads(row[0])) if row else None
