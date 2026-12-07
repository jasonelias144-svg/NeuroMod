"""Revise a verse form using a supplied lexicon, meter, and examples to avoid copying."""

import itertools
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Word:
    word: str
    pos: str
    syllables: int
    rhyme: str
    theme: str


@dataclass(frozen=True)
class Form:
    theme: str
    meter: tuple
    scheme: tuple
    initials: str = ""

    def __post_init__(self):
        if (
            not self.meter
            or len(self.meter) != len(self.scheme)
            or min(self.meter) < 1
            or (self.initials and len(self.initials) != len(self.meter))
        ):
            raise ValueError("inconsistent verse form")


def line_text(line):
    return " ".join(w.word for w in line)


class VerseEditor:
    def __init__(self, words, examples=(), seed=7):
        self.words = tuple(words)
        self.examples = {s.casefold() for s in examples}
        self.rng = random.Random(seed)

    def draft(self, form):
        pool = [w for w in self.words if w.theme == form.theme]
        return tuple(
            tuple(
                self.rng.choice([w for w in pool if w.pos == pos])
                for pos in ("ADJ", "NOUN", "VERB", "NOUN")
            )
            for _ in form.meter
        )

    def _lines(self, form, i, initial, limit):
        # Preserve a suitable original. Keep only one alternative per ending word.
        # Distinct endings suffice for the rhyme search across lines.
        themed = [w for w in self.words if w.theme == form.theme]
        letter = form.initials[i].casefold() if form.initials else ""
        starts = [w for w in themed if w.pos == "ADJ" and w.word.startswith(letter)]
        if not starts:
            starts = [
                w for w in self.words if w.pos == "ADJ" and w.word.startswith(letter)
            ]
        groups = [
            starts,
            [w for w in themed if w.pos == "NOUN"],
            [w for w in themed if w.pos == "VERB"],
            [w for w in themed if w.pos in ("ADV", "NOUN", "VERB")],
        ]
        for group in groups:
            self.rng.shuffle(group)
        result = []
        seen = set()
        for line in itertools.chain(
            [initial], itertools.islice(itertools.product(*groups), limit)
        ):
            if (
                not line
                or sum(w.syllables for w in line) != form.meter[i]
                or not line[0].word.startswith(letter)
            ):
                continue
            if (
                sum(w.theme == form.theme for w in line) < 0.75 * len(line)
                or line_text(line).casefold() in self.examples
            ):
                continue
            end = line[-1].word
            if end not in seen:
                result.append(line)
                seen.add(end)
        return result

    def revise(self, form, draft, *, limit=12000, search_budget=6000):
        """Return a complete candidate or None when the constraints exceed the budget."""
        if len(draft) != len(form.meter) or min(limit, search_budget) < 0:
            raise ValueError("invalid draft size or search limit")
        options = [self._lines(form, i, line, limit) for i, line in enumerate(draft)]
        remaining = search_budget

        def extend(lines):
            nonlocal remaining
            i = len(lines)
            if i == len(options):
                return tuple(lines)
            for line in options[i]:
                if remaining == 0:
                    return None
                remaining -= 1
                if any(line_text(other) == line_text(line) for other in lines):
                    continue
                tag = form.scheme[i]
                if tag is not None and any(
                    (line[-1].rhyme == other[-1].rhyme) != (form.scheme[j] == tag)
                    or line[-1].word == other[-1].word
                    for j, other in enumerate(lines)
                    if form.scheme[j] is not None
                ):
                    continue
                final = extend([*lines, line])
                if final is not None:
                    return final
            return None

        return extend([])
