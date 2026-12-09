"""Experiment selection, peer perspectives, teaching examples and delayed planning."""

import numpy as np


def contrasts(rows):
    x = np.asarray([r[0] for r in rows])
    y = np.asarray([r[1] for r in rows])
    return [
        float(y[x[:, i] == 1].mean() - y[x[:, i] == 0].mean())
        for i in range(x.shape[1])
    ]


def investigate(observations, intervene, budget):
    """Balanced arms, with passive nuisance regressions fitted without the assigned lever."""
    if budget < 8 or budget % 8:
        raise ValueError("budget must be a positive multiple of eight")
    x = np.asarray([row[0] for row in observations])
    y = np.asarray([row[1] for row in observations])
    effects = []
    trials = []
    for lever in range(4):
        others = [i for i in range(4) if i != lever]
        cov = x[:, others]
        a = np.column_stack((np.ones(len(cov)), cov))
        nuisance = np.linalg.solve(a.T @ a + np.eye(4) * 0.15, a.T @ y)
        arms = [[], []]
        for _ in range(budget // 8):
            for value in (0, 1):
                features, outcome = intervene(lever, value)
                adjusted = outcome - np.asarray(features)[others] @ nuisance[1:]
                arms[value].append(adjusted)
                trials.append([lever, value, list(features), outcome])
        # Trim both tails identically to limit single-sensor glitches in small arms.
        cut = len(arms[0]) // 6

        def trimmed(arm):
            return float(np.mean(sorted(arm)[cut : len(arm) - cut]))

        effects.append(trimmed(arms[1]) - trimmed(arms[0]))
    return effects, trials


def room_matrix(rooms, facts):
    matrix = np.asarray(rooms, dtype=float).copy()
    for fact, delta in (
        ("hazard_room", (-1.35, 0, 0)),
        ("collapsed_room", (-1.5, -0.9, 0)),
        ("shortcut_room", (0, 0.95, 0)),
        ("relic_room", (0, 0, 1.05)),
    ):
        if fact in facts and 0 <= facts[fact] < len(matrix):
            matrix[facts[fact]] += delta
    return matrix


class PeerPerspective:
    def __init__(self, archetypes, traces):
        self.archetypes = np.asarray(archetypes)
        loss = np.zeros(len(archetypes))
        for rooms, facts, observed in traces:
            scores = room_matrix(rooms, facts) @ self.archetypes.T
            loss += scores.max(axis=0) - scores[observed]
        mass = np.exp(-8 * (loss - loss.min()))
        self.posterior = mass / mass.sum()

    def choice(self, rooms, facts):
        utilities = room_matrix(rooms, facts) @ self.archetypes.T
        votes = np.bincount(
            utilities.argmax(0), weights=self.posterior, minlength=len(rooms)
        )
        return int(votes.argmax())

    def message(self, rooms, beliefs, world_facts):
        actual = room_matrix(rooms, world_facts) @ self.archetypes.T

        def gain(key):
            revised = {**beliefs, key: world_facts[key]}
            choices = (room_matrix(rooms, revised) @ self.archetypes.T).argmax(0)
            return self.posterior @ actual[choices, np.arange(len(choices))]

        return max(world_facts, key=gain)


def choose_example(vectors, hypotheses, truth, rule):
    """Favor a contradiction shared by several remaining candidate rules."""
    return max(
        vectors, key=lambda v: sum(rule(h, v) != rule(truth, v) for h in hypotheses)
    )


def plan(reservoir, pipeline, forecast, actions, step, width=5):
    """Receding-horizon beam search. Only the supplied forecast is visible."""
    if not forecast:
        raise ValueError("forecast must include the current step")
    beam = [(0.0, reservoir, pipeline, None)]
    for weather in forecast:
        pool = []
        for reward, r, pipe, first in beam:
            for act in actions:
                nxt, queued, yielded, failed = step(r, pipe, act, weather)
                if failed:
                    continue
                earned = reward + yielded - max(0.0, 42 - nxt) * 0.7
                pool.append((earned, nxt, queued, first or act))
        if not pool:
            return beam[0][3] or actions[-1]

        def score(item):
            earned, r, queued, _ = item
            return earned - 0.85 * max(0.0, sum(queued) - max(0.0, r - 46))

        beam = sorted(pool, key=score, reverse=True)[:width]
    return beam[0][3]


class LessonBank:
    """Keep up to sixteen of the most salient observed lessons; keep newer ties."""

    def __init__(self):
        self.entries = []
        self.sequence = 0

    def observe(self, salience, lesson):
        self.sequence += 1
        entry = (float(salience), self.sequence, lesson)
        if len(self.entries) < 16:
            self.entries.append(entry)
            return
        oldest_min = min(range(16), key=lambda i: self.entries[i][:2])
        if entry[:2] > self.entries[oldest_min][:2]:
            self.entries[oldest_min] = entry

    def snapshot(self):
        return [
            {"salience": s, "sequence": i, "lesson": lesson}
            for s, i, lesson in sorted(self.entries, key=lambda entry: entry[1])
        ]
