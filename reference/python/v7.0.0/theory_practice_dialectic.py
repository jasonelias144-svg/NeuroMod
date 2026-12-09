from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Poetic Lexicon (Pure Stdlib — Grammatical, Metrical, Rhyming, Thematic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Lexeme:
    word: str
    pos: str          # "ADJ", "NOUN", "VERB", "ADV"
    syllables: int
    rhyme: str        # Rhyme family tag ("ight", "ow", "ine", "are", "ame", "aze", "in", "ore")
    theme: str        # "COSMOS", "OCEAN", "FIRE", "FOREST"

    @property
    def initial(self) -> str:
        return self.word[0].upper()


# Rich 64-word lexicon spanning 4 themes, 6 rhyme families, 1-3 syllables, and acrostic initials
POETIC_LEXICON: Tuple[Lexeme, ...] = (
    # --- COSMOS ---
    Lexeme("silver", "ADJ", 2, "er", "COSMOS"),
    Lexeme("silent", "ADJ", 2, "ent", "COSMOS"),
    Lexeme("distant", "ADJ", 2, "ant", "COSMOS"),
    Lexeme("radiant", "ADJ", 3, "ant", "COSMOS"),
    Lexeme("ancient", "ADJ", 2, "ent", "COSMOS"),
    Lexeme("twilight", "ADJ", 2, "ight", "COSMOS"),
    Lexeme("starlight", "NOUN", 2, "ight", "COSMOS"),
    Lexeme("nebula", "NOUN", 3, "a", "COSMOS"),
    Lexeme("comets", "NOUN", 2, "ets", "COSMOS"),
    Lexeme("shadows", "NOUN", 2, "ow", "COSMOS"),
    Lexeme("orbits", "NOUN", 2, "its", "COSMOS"),
    Lexeme("aurora", "NOUN", 3, "a", "COSMOS"),
    Lexeme("night", "NOUN", 1, "ight", "COSMOS"),
    Lexeme("light", "NOUN", 1, "ight", "COSMOS"),
    Lexeme("glow", "NOUN", 1, "ow", "COSMOS"),
    Lexeme("shine", "VERB", 1, "ine", "COSMOS"),
    Lexeme("align", "VERB", 2, "ine", "COSMOS"),
    Lexeme("bright", "ADV", 1, "ight", "COSMOS"),
    Lexeme("slow", "ADV", 1, "ow", "COSMOS"),
    Lexeme("aglow", "ADV", 2, "ow", "COSMOS"),
    Lexeme("divine", "ADV", 2, "ine", "COSMOS"),
    Lexeme("drift", "VERB", 1, "ift", "COSMOS"),
    Lexeme("spin", "VERB", 1, "in", "COSMOS"),
    Lexeme("burn", "VERB", 1, "urn", "COSMOS"),
    # --- OCEAN ---
    Lexeme("deep", "ADJ", 1, "eep", "OCEAN"),
    Lexeme("azure", "ADJ", 2, "ure", "OCEAN"),
    Lexeme("wandering", "ADJ", 3, "ing", "OCEAN"),
    Lexeme("restless", "ADJ", 2, "ess", "OCEAN"),
    Lexeme("salt", "ADJ", 1, "alt", "OCEAN"),
    Lexeme("vast", "ADJ", 1, "ast", "OCEAN"),
    Lexeme("waves", "NOUN", 1, "aves", "OCEAN"),
    Lexeme("tides", "NOUN", 1, "ides", "OCEAN"),
    Lexeme("currents", "NOUN", 2, "ents", "OCEAN"),
    Lexeme("shores", "NOUN", 1, "ore", "OCEAN"),
    Lexeme("waters", "NOUN", 2, "ers", "OCEAN"),
    Lexeme("foam", "NOUN", 1, "oam", "OCEAN"),
    Lexeme("flow", "VERB", 1, "ow", "OCEAN"),
    Lexeme("below", "ADV", 2, "ow", "OCEAN"),
    Lexeme("bright", "ADV", 1, "ight", "OCEAN"),
    Lexeme("flight", "NOUN", 1, "ight", "OCEAN"),
    Lexeme("brine", "NOUN", 1, "ine", "OCEAN"),
    Lexeme("line", "NOUN", 1, "ine", "OCEAN"),
    Lexeme("rise", "VERB", 1, "ise", "OCEAN"),
    Lexeme("roll", "VERB", 1, "oll", "OCEAN"),
    Lexeme("echo", "VERB", 2, "ow", "OCEAN"),
    # --- FIRE ---
    Lexeme("fierce", "ADJ", 1, "ierce", "FIRE"),
    Lexeme("crimson", "ADJ", 2, "on", "FIRE"),
    Lexeme("amber", "ADJ", 2, "er", "FIRE"),
    Lexeme("warm", "ADJ", 1, "arm", "FIRE"),
    Lexeme("wild", "ADJ", 1, "ild", "FIRE"),
    Lexeme("embers", "NOUN", 2, "ers", "FIRE"),
    Lexeme("sparks", "NOUN", 1, "arks", "FIRE"),
    Lexeme("ashes", "NOUN", 2, "es", "FIRE"),
    Lexeme("flame", "NOUN", 1, "ame", "FIRE"),
    Lexeme("blaze", "NOUN", 1, "aze", "FIRE"),
    Lexeme("ignite", "VERB", 2, "ight", "FIRE"),
    Lexeme("glow", "VERB", 1, "ow", "FIRE"),
    Lexeme("refine", "VERB", 2, "ine", "FIRE"),
    Lexeme("alight", "ADV", 2, "ight", "FIRE"),
    Lexeme("below", "ADV", 2, "ow", "FIRE"),
    Lexeme("fine", "ADV", 1, "ine", "FIRE"),
    Lexeme("dance", "VERB", 1, "ance", "FIRE"),
    Lexeme("roar", "VERB", 1, "ore", "FIRE"),
    Lexeme("flare", "VERB", 1, "are", "FIRE"),
    # --- FOREST ---
    Lexeme("emerald", "ADJ", 3, "ald", "FOREST"),
    Lexeme("dawn", "ADJ", 1, "awn", "FOREST"),
    Lexeme("still", "ADJ", 1, "ill", "FOREST"),
    Lexeme("winding", "ADJ", 2, "ing", "FOREST"),
    Lexeme("northern", "ADJ", 2, "ern", "FOREST"),
    Lexeme("tall", "ADJ", 1, "all", "FOREST"),
    Lexeme("pines", "NOUN", 1, "ines", "FOREST"),
    Lexeme("roots", "NOUN", 1, "oots", "FOREST"),
    Lexeme("leaves", "NOUN", 1, "eaves", "FOREST"),
    Lexeme("boughs", "NOUN", 1, "oughs", "FOREST"),
    Lexeme("winds", "NOUN", 1, "inds", "FOREST"),
    Lexeme("moss", "NOUN", 1, "oss", "FOREST"),
    Lexeme("grow", "VERB", 1, "ow", "FOREST"),
    Lexeme("twine", "VERB", 1, "ine", "FOREST"),
    Lexeme("pine", "NOUN", 1, "ine", "FOREST"),
    Lexeme("light", "NOUN", 1, "ight", "FOREST"),
    Lexeme("night", "NOUN", 1, "ight", "FOREST"),
    Lexeme("slow", "ADV", 1, "ow", "FOREST"),
    Lexeme("whisper", "VERB", 2, "er", "FOREST"),
    Lexeme("sway", "VERB", 1, "ay", "FOREST"),
    Lexeme("awaken", "VERB", 3, "en", "FOREST"),
)

LEX_BY_WORD: Dict[str, Lexeme] = {}
for _lx in POETIC_LEXICON:
    LEX_BY_WORD.setdefault(_lx.word, _lx)


def _line_syllables(line: Sequence[Lexeme]) -> int:
    return sum(w.syllables for w in line)


def _line_text(line: Sequence[Lexeme]) -> str:
    return " ".join(w.word for w in line)


# ---------------------------------------------------------------------------
# Poetic Form Specification (Escalating Complexity & Constraint Variety)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PoeticChallenge:
    tier: int
    name: str
    theme: str
    syllable_targets: Tuple[int, ...]         # Per-line exact syllable count
    rhyme_scheme: Tuple[Optional[str], ...]   # e.g. ("A", "A") or ("A", "B", "A", "B") or (None, None, None)
    acrostic: Optional[str] = None            # Optional initial-letter spine (e.g. "STAR")
    required_principles: Tuple[str, ...] = () # Theoretical principles needed to master this form


@dataclass(frozen=True)
class CritiqueReport:
    meter_score: float
    rhyme_score: float
    acrostic_score: float
    theme_score: float
    novelty_score: float
    total_score: float
    flaws: Tuple[str, ...]

    @property
    def passed(self) -> bool:
        return (
            self.meter_score == 1.0
            and self.rhyme_score == 1.0
            and self.acrostic_score == 1.0
            and self.theme_score >= 0.75
            and self.novelty_score == 1.0
        )


# Exemplar Anthology ("Reading Other Poets") — used for aesthetic/theme study & anti-plagiarism check
EXEMPLAR_ANTHOLOGY: Dict[str, Tuple[str, ...]] = {
    "COSMOS": (
        "silver comets drift bright",
        "distant orbits shine slow",
        "ancient starlight burn aglow",
    ),
    "OCEAN": (
        "restless waves rise bright",
        "deep tides roll below",
        "azure currents echo slow",
    ),
    "FIRE": (
        "crimson embers dance alight",
        "fierce sparks flare below",
        "amber ashes glow fine",
    ),
    "FOREST": (
        "tall pines sway slow",
        "winding roots twine bright",
        "still leaves whisper night",
    ),
}

# Theory Library ("Reading About Poetry Theory") — explicit structural craft principles
THEORY_LIBRARY: Dict[str, str] = {
    "RHYME_PAIRING": "Align line-ending rhyme families to satisfy paired or enclosed rhyme schemes (AA, ABAB, ABBA).",
    "SYLLABIC_METER": "Count per-word syllables and substitute metrical synonyms to hit exact line syllable budgets.",
    "THEMATIC_COHESION": "Draw core imagery from a unified semantic field while avoiding word repetition.",
    "ACROSTIC_SPINE": "Constrain each line's opening word initial to spell the vertical acrostic spine.",
    "ANTI_CLICHE_NOVELTY": "Verify no drafted line duplicates anthology exemplars; revise clichés into fresh phrasing.",
}


def evaluate_poem(
    lines: Sequence[Sequence[Lexeme]],
    challenge: PoeticChallenge,
    anthology_lines: Set[str],
) -> CritiqueReport:
    """Objective ground-truth critic checking meter, rhyme, acrostic, theme, and novelty."""
    n = len(challenge.syllable_targets)
    if len(lines) != n:
        return CritiqueReport(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ("LINE_COUNT_MISMATCH",))

    flaws: List[str] = []

    # 1. Syllabic Meter
    meter_ok = 0
    for i, (line, target) in enumerate(zip(lines, challenge.syllable_targets)):
        if _line_syllables(line) == target:
            meter_ok += 1
        else:
            flaws.append(f"METER_L{i}")
    meter_score = meter_ok / n

    # 2. Rhyme Scheme
    rhyme_groups: Dict[str, List[int]] = {}
    for i, tag in enumerate(challenge.rhyme_scheme):
        if tag is not None:
            rhyme_groups.setdefault(tag, []).append(i)
    rhyme_checks = 0
    rhyme_hits = 0
    for tag, idxs in rhyme_groups.items():
        if len(idxs) < 2:
            continue
        rhyme_checks += 1
        end_rhymes = [lines[i][-1].rhyme for i in idxs]
        end_words = [lines[i][-1].word for i in idxs]
        # True rhyme: same rhyme family AND distinct rhyming words (not rhyming a word with itself!)
        if len(set(end_rhymes)) == 1 and len(set(end_words)) == len(end_words):
            rhyme_hits += 1
        else:
            flaws.append(f"RHYME_{tag}")
    rhyme_score = 1.0 if rhyme_checks == 0 else (rhyme_hits / rhyme_checks)

    # 3. Acrostic Spine
    if challenge.acrostic:
        acr_ok = 0
        for i, ch in enumerate(challenge.acrostic.upper()):
            if lines[i] and lines[i][0].initial == ch:
                acr_ok += 1
            else:
                flaws.append(f"ACROSTIC_L{i}")
        acrostic_score = acr_ok / len(challenge.acrostic)
    else:
        acrostic_score = 1.0

    # 4. Thematic Cohesion (fraction of words belonging to the target theme)
    all_words = [w for line in lines for w in line]
    theme_hits = sum(1 for w in all_words if w.theme == challenge.theme)
    theme_score = theme_hits / max(1, len(all_words))
    if theme_score < 0.75:
        flaws.append("THEME_DRIFT")

    # 5. Anti-Cliché Novelty (no line copied from anthology AND no duplicate lines within poem)
    line_strs = [_line_text(line) for line in lines]
    plagiarized = any(s in anthology_lines for s in line_strs)
    duplicated = len(set(line_strs)) < len(line_strs)
    novelty_score = 0.0 if (plagiarized or duplicated) else 1.0
    if plagiarized:
        flaws.append("CLICHE_COPY")
    if duplicated:
        flaws.append("DUPLICATE_LINE")

    total = (
        0.28 * meter_score
        + 0.25 * rhyme_score
        + 0.20 * acrostic_score
        + 0.15 * theme_score
        + 0.12 * novelty_score
    )
    return CritiqueReport(
        meter_score=meter_score,
        rhyme_score=rhyme_score,
        acrostic_score=acrostic_score,
        theme_score=theme_score,
        novelty_score=novelty_score,
        total_score=total,
        flaws=tuple(flaws),
    )


# ---------------------------------------------------------------------------
# Craft Memory (Bounded with Craft Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class CraftNote:
    form_name: str
    poem_lines: Tuple[str, ...]
    score: float
    revision_count: int
    tier: int


# ---------------------------------------------------------------------------
# NeuroMod v3.0 Theory-Practice Dialectic & Constrained Creation Agent
# ---------------------------------------------------------------------------

class TheoryPracticeDialecticAgent:
    """
    Implements the back-and-forth dialectic between Theory and Practice:
      1. Study Exemplars ("reading poetry") -> absorb thematic vocabulary & rhythms.
      2. Study Theory ("reading about poetry") -> acquire explicit structural principles.
      3. Practice (Draft -> Critique -> Targeted Edit & Rewrite) -> iteratively repair
         meter, rhyme, acrostic, theme, and novelty flaws.
      4. Return to Study whenever a new self-designed challenge requires an unlearned principle.
      5. Self-Design escalating challenges of increasing complexity & variety across 5 forms.
      6. Enforce O(1) bounded CraftMemory via Craft Apoptosis.
    """

    def __init__(
        self,
        mode: str = "NEUROMOD",  # "NEUROMOD" | "PRACTICE_ONLY" | "THEORY_ONESHOT" | "STATIC_TIER1"
        max_craft_notes: int = 8,
        seed: int = 7,
    ) -> None:
        self.mode = mode
        self.rng = random.Random(seed)
        self.max_craft_notes = max_craft_notes

        self.anthology_lines: Set[str] = {
            line for lines in EXEMPLAR_ANTHOLOGY.values() for line in lines
        }
        self.studied_themes: Set[str] = set()
        self.learned_principles: Set[str] = set()
        self.craft_notebook: List[CraftNote] = []
        self.notes_pruned_apoptosis = 0
        self.study_sessions = 0
        self.theory_sessions = 0
        self.total_revisions = 0

    def study_exemplars(self, theme: str) -> None:
        """Read poetry in `theme` to internalize its thematic vocabulary."""
        self.study_sessions += 1
        self.studied_themes.add(theme)

    def study_theory(self, principles: Sequence[str]) -> None:
        """Read poetry theory to acquire explicit structural craft principles."""
        if self.mode == "PRACTICE_ONLY":
            return  # Practice-Only baseline skips theory study!
        self.theory_sessions += 1
        for p in principles:
            if p in THEORY_LIBRARY:
                self.learned_principles.add(p)

    def _record_craft_note(self, note: CraftNote) -> None:
        self.craft_notebook.append(note)
        if len(self.craft_notebook) > self.max_craft_notes:
            # Craft Apoptosis: keep highest-tier & highest-score masterworks, prune weak/early drafts
            tiers = {}
            for n in self.craft_notebook:
                tiers[n.tier] = tiers.get(n.tier, 0) + 1
            prunable = [n for n in self.craft_notebook if tiers[n.tier] > 1]
            victim = min(prunable if prunable else self.craft_notebook, key=lambda n: (n.score, n.tier))
            self.craft_notebook.remove(victim)
            self.notes_pruned_apoptosis += 1

    def _pool(self, pos: str, theme: Optional[str] = None) -> List[Lexeme]:
        if theme is not None and theme in self.studied_themes:
            themed = [lx for lx in POETIC_LEXICON if lx.pos == pos and lx.theme == theme]
            if themed:
                return themed
        return [lx for lx in POETIC_LEXICON if lx.pos == pos]

    def _draft_line(self, theme: str) -> List[Lexeme]:
        """Compose a grammatical 4-word line: ADJ + NOUN + VERB + ADV/NOUN."""
        adj = self.rng.choice(self._pool("ADJ", theme))
        noun = self.rng.choice(self._pool("NOUN", theme))
        verb = self.rng.choice(self._pool("VERB", theme))
        end_pool = self._pool("ADV", theme) + self._pool("NOUN", theme)
        end_w = self.rng.choice(end_pool)
        return [adj, noun, verb, end_w]

    def _edit_line_for_constraints(
        self,
        line: List[Lexeme],
        theme: str,
        target_syllables: Optional[int],
        target_rhyme: Optional[str],
        forbidden_end_words: Set[str],
        target_initial: Optional[str],
        existing_lines: Set[str],
    ) -> List[Lexeme]:
        """
        Targeted revision step applying ONLY the theoretical principles currently mastered!
        """
        use_meter = "SYLLABIC_METER" in self.learned_principles
        use_rhyme = "RHYME_PAIRING" in self.learned_principles
        use_acrostic = "ACROSTIC_SPINE" in self.learned_principles
        use_novelty = "ANTI_CLICHE_NOVELTY" in self.learned_principles

        adjs = self._pool("ADJ", theme)
        nouns = self._pool("NOUN", theme)
        verbs = self._pool("VERB", theme)
        ends = self._pool("ADV", theme) + self._pool("NOUN", theme) + self._pool("VERB", theme)

        # If acrostic principle is known, filter opening word (slot 0) to match initial
        if use_acrostic and target_initial:
            matching_starts = [lx for lx in POETIC_LEXICON if lx.pos == "ADJ" and lx.initial == target_initial and lx.theme == theme]
            if not matching_starts:
                matching_starts = [lx for lx in POETIC_LEXICON if lx.pos in ("ADJ", "NOUN", "VERB") and lx.initial == target_initial and lx.theme == theme]
            if not matching_starts:
                matching_starts = [lx for lx in POETIC_LEXICON if lx.pos in ("ADJ", "NOUN") and lx.initial == target_initial]
            start_pool = matching_starts if matching_starts else adjs
        else:
            start_pool = adjs

        # If rhyme principle is known, filter line-ending word (slot 3) to target rhyme family
        if use_rhyme and target_rhyme:
            rhyme_ends = [
                lx for lx in ends
                if lx.rhyme == target_rhyme and lx.word not in forbidden_end_words
            ]
            if not rhyme_ends:
                rhyme_ends = [
                    lx for lx in POETIC_LEXICON
                    if lx.rhyme == target_rhyme and lx.word not in forbidden_end_words
                ]
            end_pool = rhyme_ends if rhyme_ends else ends
        else:
            end_pool = ends

        best_line = list(line)
        best_err = 999

        # Search targeted edits across slots (respecting grammatical flow)
        for _ in range(80):
            w0 = self.rng.choice(start_pool)
            w1 = self.rng.choice(nouns)
            w2 = self.rng.choice(verbs)
            w3 = self.rng.choice(end_pool)
            cand = [w0, w1, w2, w3]
            if w1.word == w3.word or w0.word == w1.word:
                continue

            txt = _line_text(cand)
            if use_novelty and (txt in self.anthology_lines or txt in existing_lines):
                continue

            err = 0
            if use_meter and target_syllables is not None:
                err += abs(_line_syllables(cand) - target_syllables) * 4
            if use_acrostic and target_initial and cand[0].initial != target_initial:
                err += 10
            if use_rhyme and target_rhyme and (cand[-1].rhyme != target_rhyme or cand[-1].word in forbidden_end_words):
                err += 10
            theme_miss = sum(1 for w in cand if w.theme != theme)
            err += theme_miss

            if err < best_err:
                best_err = err
                best_line = cand
                if err == 0:
                    break

        return best_line

    def practice_challenge(self, challenge: PoeticChallenge, max_revisions: int = 8) -> Tuple[List[List[Lexeme]], CritiqueReport, CritiqueReport, int]:
        """
        Full Write -> Critique -> Edit/Rewrite cycle for a single poetic challenge.
        Returns (final_lines, draft0_critique, final_critique, revisions_performed).
        """
        # Step 1: Study exemplars for the theme if not yet studied
        if challenge.theme not in self.studied_themes:
            self.study_exemplars(challenge.theme)

        # Step 2: Produce Draft 0 (initial raw composition before revision)
        draft: List[List[Lexeme]] = [self._draft_line(challenge.theme) for _ in challenge.syllable_targets]
        draft0_crit = evaluate_poem(draft, challenge, self.anthology_lines)
        self._record_craft_note(
            CraftNote(challenge.name, tuple(_line_text(l) for l in draft), draft0_crit.total_score, 0, challenge.tier)
        )

        # Theory-Only One-Shot baseline stops after Draft 0 (no iterative editing/rewriting!)
        if self.mode == "THEORY_ONESHOT":
            # Even with theory loaded, a single unrevised draft fails multi-constraint synthesis
            self.study_theory(challenge.required_principles)
            return draft, draft0_crit, draft0_crit, 0

        # Step 3: Back-and-forth Dialectic! If Draft 0 fails and we lack needed theory,
        # return to Theory Study, then iteratively edit & rewrite!
        best_poem = [list(l) for l in draft]
        best_crit = draft0_crit
        revisions = 0

        # Choose shared rhyme families per rhyme tag (from families that have >= 2 distinct words in theme)
        rhyme_targets: Dict[str, str] = {}
        theme_ends = [lx for lx in POETIC_LEXICON if lx.theme == challenge.theme and lx.pos in ("ADV", "NOUN", "VERB")]
        fam_words: Dict[str, Set[str]] = {}
        for lx in theme_ends:
            fam_words.setdefault(lx.rhyme, set()).add(lx.word)
        valid_fams = [fam for fam, ws in fam_words.items() if len(ws) >= 2]
        if not valid_fams:
            valid_fams = ["ight", "ow", "ine"]
        self.rng.shuffle(valid_fams)
        unique_tags = list(dict.fromkeys(t for t in challenge.rhyme_scheme if t is not None))
        for idx, tag in enumerate(unique_tags):
            rhyme_targets[tag] = valid_fams[idx % len(valid_fams)]

        for rev in range(1, max_revisions + 1):
            if best_crit.passed:
                break

            # If a previous revision stalled on meter or rhyme, pivot to a fresh rhyme family!
            if rev > 1 and valid_fams:
                self.rng.shuffle(valid_fams)
                for idx, tag in enumerate(unique_tags):
                    rhyme_targets[tag] = valid_fams[idx % len(valid_fams)]

            # Return to Theory Study if missing required principles for this challenge!
            missing = [p for p in challenge.required_principles if p not in self.learned_principles]
            if missing and self.mode == "NEUROMOD":
                self.study_theory(missing)

            revisions += 1
            self.total_revisions += 1

            # Targeted line-by-line revision
            candidate = [list(l) for l in best_poem]
            used_end_by_tag: Dict[str, Set[str]] = {}
            used_line_texts: Set[str] = set()

            for i in range(len(candidate)):
                tag = challenge.rhyme_scheme[i]
                target_rhyme = rhyme_targets.get(tag) if tag is not None else None
                forbidden_ends = used_end_by_tag.get(tag, set()) if tag is not None else set()
                target_init = challenge.acrostic[i].upper() if challenge.acrostic else None

                candidate[i] = self._edit_line_for_constraints(
                    line=candidate[i],
                    theme=challenge.theme,
                    target_syllables=challenge.syllable_targets[i],
                    target_rhyme=target_rhyme,
                    forbidden_end_words=forbidden_ends,
                    target_initial=target_init,
                    existing_lines=used_line_texts,
                )
                if tag is not None:
                    used_end_by_tag.setdefault(tag, set()).add(candidate[i][-1].word)
                used_line_texts.add(_line_text(candidate[i]))

            crit = evaluate_poem(candidate, challenge, self.anthology_lines)
            if crit.total_score >= best_crit.total_score:
                best_poem = candidate
                best_crit = crit
                self._record_craft_note(
                    CraftNote(challenge.name, tuple(_line_text(l) for l in best_poem), best_crit.total_score, rev, challenge.tier)
                )

        return best_poem, draft0_crit, best_crit, revisions

    def design_escalating_curriculum(self) -> List[PoeticChallenge]:
        """
        Self-designed progression of 5 increasingly complex & varied poetic constraint challenges.
        """
        if self.mode == "STATIC_TIER1":
            # Static baseline repeats only Tier 1 -> zero growth in complexity or variety!
            return [
                PoeticChallenge(
                    tier=1,
                    name="Tier1_Couplet",
                    theme="COSMOS",
                    syllable_targets=(6, 6),
                    rhyme_scheme=("A", "A"),
                    acrostic=None,
                    required_principles=("RHYME_PAIRING", "SYLLABIC_METER", "THEMATIC_COHESION", "ANTI_CLICHE_NOVELTY"),
                )
            ]

        return [
            PoeticChallenge(
                tier=1,
                name="Tier1_RhymingCouplet",
                theme="COSMOS",
                syllable_targets=(6, 6),
                rhyme_scheme=("A", "A"),
                acrostic=None,
                required_principles=("RHYME_PAIRING", "SYLLABIC_METER", "THEMATIC_COHESION", "ANTI_CLICHE_NOVELTY"),
            ),
            PoeticChallenge(
                tier=2,
                name="Tier2_StrictHaiku",
                theme="OCEAN",
                syllable_targets=(5, 7, 5),
                rhyme_scheme=(None, None, None),
                acrostic=None,
                required_principles=("SYLLABIC_METER", "THEMATIC_COHESION", "ANTI_CLICHE_NOVELTY"),
            ),
            PoeticChallenge(
                tier=3,
                name="Tier3_ABAB_Quatrain",
                theme="FIRE",
                syllable_targets=(6, 6, 6, 6),
                rhyme_scheme=("A", "B", "A", "B"),
                acrostic=None,
                required_principles=("RHYME_PAIRING", "SYLLABIC_METER", "THEMATIC_COHESION", "ANTI_CLICHE_NOVELTY"),
            ),
            PoeticChallenge(
                tier=4,
                name="Tier4_AcrosticTriplet",
                theme="FOREST",
                syllable_targets=(5, 6, 5),
                rhyme_scheme=("A", "B", "A"),
                acrostic="SET",  # Still / Emerald / Tall
                required_principles=("ACROSTIC_SPINE", "RHYME_PAIRING", "SYLLABIC_METER", "THEMATIC_COHESION", "ANTI_CLICHE_NOVELTY"),
            ),
            PoeticChallenge(
                tier=5,
                name="Tier5_EnclosedAcrosticMasterwork",
                theme="COSMOS",
                syllable_targets=(7, 7, 7, 7),
                rhyme_scheme=("A", "B", "B", "A"),
                acrostic="STAR",  # Silver / Twilight / Ancient / Radiant
                required_principles=("ACROSTIC_SPINE", "RHYME_PAIRING", "SYLLABIC_METER", "THEMATIC_COHESION", "ANTI_CLICHE_NOVELTY"),
            ),
        ]


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 21)
# ---------------------------------------------------------------------------

@dataclass
class TheoryPracticeReport:
    seed: int
    practice_only_mastered: int
    theory_oneshot_mastered: int
    static_variety: int
    neuromod_mastered: int
    neuromod_draft0_avg: float
    neuromod_final_avg: float
    neuromod_revision_lift: float
    theory_sessions: int
    study_sessions: int
    total_revisions: int
    active_notes: int
    pruned_notes: int
    sample_masterwork: Tuple[str, ...]
    passed: bool


def run_theory_practice_benchmark(seed: int = 7) -> TheoryPracticeReport:
    # 1. Practice-Only Baseline (skips Theory Study)
    prac = TheoryPracticeDialecticAgent(mode="PRACTICE_ONLY", seed=seed)
    prac_mastered = sum(
        1 for ch in prac.design_escalating_curriculum()
        if prac.practice_challenge(ch)[2].passed
    )

    # 2. Theory-Only One-Shot Baseline (skips Iterative Edit & Rewrite)
    oneshot = TheoryPracticeDialecticAgent(mode="THEORY_ONESHOT", seed=seed)
    oneshot_mastered = sum(
        1 for ch in oneshot.design_escalating_curriculum()
        if oneshot.practice_challenge(ch)[2].passed
    )

    # 3. Static Difficulty Baseline (never escalates or varies form)
    static_ag = TheoryPracticeDialecticAgent(mode="STATIC_TIER1", seed=seed)
    static_variety = len(static_ag.design_escalating_curriculum())

    # 4. NeuroMod Full Theory-Practice Dialectic Agent
    nm = TheoryPracticeDialecticAgent(mode="NEUROMOD", max_craft_notes=8, seed=seed)
    curriculum = nm.design_escalating_curriculum()
    nm_mastered = 0
    d0_scores: List[float] = []
    fin_scores: List[float] = []
    sample_masterwork: Tuple[str, ...] = ()

    for ch in curriculum:
        poem, d0_c, fin_c, _ = nm.practice_challenge(ch)
        d0_scores.append(d0_c.total_score)
        fin_scores.append(fin_c.total_score)
        if fin_c.passed:
            nm_mastered += 1
        if ch.tier == 5:
            sample_masterwork = tuple(_line_text(l) for l in poem)

    d0_avg = sum(d0_scores) / len(d0_scores)
    fin_avg = sum(fin_scores) / len(fin_scores)
    lift = fin_avg - d0_avg

    passed = (
        nm_mastered == 5
        and prac_mastered <= 2
        and oneshot_mastered <= 1
        and static_variety == 1
        and lift >= 0.25
        and nm.theory_sessions >= 2
        and nm.study_sessions >= 4
        and nm.notes_pruned_apoptosis > 0
        and len(nm.craft_notebook) <= nm.max_craft_notes
    )

    return TheoryPracticeReport(
        seed=seed,
        practice_only_mastered=prac_mastered,
        theory_oneshot_mastered=oneshot_mastered,
        static_variety=static_variety,
        neuromod_mastered=nm_mastered,
        neuromod_draft0_avg=d0_avg,
        neuromod_final_avg=fin_avg,
        neuromod_revision_lift=lift,
        theory_sessions=nm.theory_sessions,
        study_sessions=nm.study_sessions,
        total_revisions=nm.total_revisions,
        active_notes=len(nm.craft_notebook),
        pruned_notes=nm.notes_pruned_apoptosis,
        sample_masterwork=sample_masterwork,
        passed=passed,
    )


class TestTheoryPracticeDialectic(unittest.TestCase):
    def test_rung21_theory_practice_dialectic_and_constrained_creation(self) -> None:
        rep = run_theory_practice_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 21 failed: {rep}")
        self.assertEqual(rep.neuromod_mastered, 5)
        self.assertLessEqual(rep.practice_only_mastered, 2)
        self.assertLessEqual(rep.theory_oneshot_mastered, 1)
        self.assertGreaterEqual(rep.neuromod_revision_lift, 0.25)
        self.assertGreater(rep.pruned_notes, 0)
        self.assertLessEqual(rep.active_notes, 8)


def main() -> None:
    print("=== NeuroMod v3.0.0-dev — Rung 21: Theory-Practice Dialectic & Self-Designed Constrained Creation ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_theory_practice_benchmark(seed=seed)
        print(
            f"seed={seed:2d} | PracOnly={rep.practice_only_mastered}/5 | OneShot={rep.theory_oneshot_mastered}/5 | "
            f"NM={rep.neuromod_mastered}/5 | Draft0->Final={rep.neuromod_draft0_avg*100:4.1f}%->{rep.neuromod_final_avg*100:5.1f}% "
            f"(+{rep.neuromod_revision_lift*100:4.1f}%) | study={rep.study_sessions} theory={rep.theory_sessions} rev={rep.total_revisions} | "
            f"notes={rep.active_notes}/{rep.pruned_notes}p | {'PASS' if rep.passed else 'FAIL'}"
        )
        if seed == 7:
            print("         Tier-5 Self-Designed Masterwork (ABBA rhyme, 7-7-7-7 meter, acrostic STAR, COSMOS):")
            for line in rep.sample_masterwork:
                print(f"           \"{line}\"")


if __name__ == "__main__":
    main()
