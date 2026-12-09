"""
NeuroMod v6.0.0 — Rung 39: Socratic Pedagogy & Acorn Scaffolding
================================================================

Zero-dependency Python 3 simulation and benchmark pairing a mature Oak-tier
NeuroMod Mentor with naive Acorn-tier Students across a 3-tier hierarchical
concept ladder (Tier 1 Foundations -> Tier 2 Compositions -> Tier 3 Transfer):

  - AcornStudent: Begins with hidden concept misconceptions across 6 concepts
    (2 per tier) and a bounded episodic cache (O(1) Apoptosis). Genuine
    concept assimilation requires:
      1. Zone of Proximal Development (ZPD) readiness (prerequisite tier mastered).
      2. A *Socratic Counterexample* where the student's active misconception
         predicts the wrong answer (triggering cognitive dissonance + self-revision),
         rather than passive answer-dumping (which only populates a brittle
         surface lookup cache that fails on unseen holdout transfer!).
  - NeuroModSocraticMentor: Uses a Theory-of-Mind StudentModel (Rung 38) to
    diagnose the student's current ZPD tier and exact active misconception,
    constructs the minimal falsifying Socratic counterexample + targeted hint
    at the right zoom level (Rung 35), and records outcomes in an O(1)-bounded
    `PedagogyLedger` (max_lessons=12, Apoptosis).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. 3-TIER HIERARCHICAL CONCEPT WORLD
# =============================================================================

@dataclass(frozen=True)
class ConceptSpec:
    concept_id: int          # 0,1 = Tier 1; 2,3 = Tier 2; 4,5 = Tier 3
    tier: int                # 1, 2, or 3
    prereqs: Tuple[int, ...] # Concepts that must be assimilated first
    true_rule: int           # 0..3 (which rule family governs this concept)


@dataclass(frozen=True)
class ProblemInstance:
    problem_id: int
    concept_id: int
    tier: int
    features: Tuple[int, int, int, int]  # 4 binary features
    true_answer: int                     # 0 or 1


def eval_rule(rule_id: int, feats: Tuple[int, int, int, int]) -> int:
    """Four distinct boolean/relational rules over 4 binary features."""
    a, b, c, d = feats
    if rule_id == 0:
        # Conjunctive law: a AND b
        return 1 if (a == 1 and b == 1) else 0
    if rule_id == 1:
        # Parity / XOR interaction: a XOR c
        return 1 if (a != c) else 0
    if rule_id == 2:
        # Threshold majority: at least 2 of (a, b, d)
        return 1 if (a + b + d) >= 2 else 0
    # Rule 3: Conditional implication: (b == 1 -> d == 1) AND (c == 0)
    return 1 if ((b == 0 or d == 1) and c == 0) else 0


def all_feature_vectors() -> List[Tuple[int, int, int, int]]:
    return [
        ((m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1)
        for m in range(16)
    ]


ALL_FEATS = all_feature_vectors()


def make_curriculum(seed: int) -> List[ConceptSpec]:
    rng = random.Random(seed)
    rules = [rng.randint(0, 3) for _ in range(6)]
    return [
        ConceptSpec(concept_id=0, tier=1, prereqs=(), true_rule=rules[0]),
        ConceptSpec(concept_id=1, tier=1, prereqs=(), true_rule=rules[1]),
        ConceptSpec(concept_id=2, tier=2, prereqs=(0, 1), true_rule=rules[2]),
        ConceptSpec(concept_id=3, tier=2, prereqs=(0, 1), true_rule=rules[3]),
        ConceptSpec(concept_id=4, tier=3, prereqs=(2, 3), true_rule=rules[4]),
        ConceptSpec(concept_id=5, tier=3, prereqs=(2, 3), true_rule=rules[5]),
    ]


# =============================================================================
# 2. ACORN STUDENT (ZPD + MISCONCEPTION REVISION + SURFACE CACHE)
# =============================================================================

@dataclass(frozen=True)
class TutoringAction:
    kind: str                       # "SOCRATIC_COUNTEREXAMPLE", "ANSWER_DUMP", "LECTURE_ABSTRACT"
    concept_id: int
    features: Tuple[int, int, int, int]
    true_answer: int
    hint_rule: Optional[int] = None # Minimal principle hint (only effective at ZPD!)


class AcornStudent:
    """
    A naive Acorn-tier learner with:
      - One hidden misconception rule per concept (0..5), initially != true_rule.
      - Genuine upward assimilation ONLY when:
          (a) All prerequisite concepts are already assimilated (ZPD readiness!), AND
          (b) The mentor presents a Socratic Counterexample where the student's
              active belief predicts the WRONG answer (cognitive dissonance),
              paired with a principle hint at the student's current tier.
      - Answer-dumping only inserts `(concept_id, features) -> answer` into a
        bounded surface lookup cache (max_cache=12, O(1) Apoptosis) without
        fixing the underlying misconception — so unseen holdout transfer fails!
    """

    def __init__(self, curriculum: Sequence[ConceptSpec], seed: int, max_cache: int = 12) -> None:
        self.curriculum = list(curriculum)
        self.rng = random.Random(seed)
        self.max_cache = max_cache
        self.surface_cache: Dict[Tuple[int, Tuple[int, int, int, int]], int] = {}
        self.cache_order: List[Tuple[int, Tuple[int, int, int, int]]] = []
        self.cache_pruned: int = 0

        # Initialize each concept with a wrong misconception rule
        self.believed_rule: Dict[int, int] = {}
        self.assimilated: Dict[int, bool] = {}
        for c in self.curriculum:
            wrong_choices = [r for r in range(4) if r != c.true_rule]
            self.believed_rule[c.concept_id] = self.rng.choice(wrong_choices)
            self.assimilated[c.concept_id] = False

    def is_zpd_ready(self, concept_id: int) -> bool:
        spec = self.curriculum[concept_id]
        return all(self.assimilated[p] for p in spec.prereqs)

    def predict(self, concept_id: int, features: Tuple[int, int, int, int]) -> int:
        key = (concept_id, features)
        if key in self.surface_cache:
            return self.surface_cache[key]
        return eval_rule(self.believed_rule[concept_id], features)

    def receive_lesson(self, action: TutoringAction) -> Tuple[int, bool]:
        """
        Student attempts the problem first, returns `(student_prediction, assimilated_now)`.
        """
        cid = action.concept_id
        pred = self.predict(cid, action.features)
        dissonance = (pred != action.true_answer)
        zpd_ok = self.is_zpd_ready(cid)
        assimilated_now = False

        if action.kind == "ANSWER_DUMP":
            # Memorizes surface example only; does NOT revise underlying misconception!
            key = (cid, action.features)
            if key not in self.surface_cache:
                self.cache_order.append(key)
            self.surface_cache[key] = action.true_answer
            if len(self.cache_order) > self.max_cache:
                oldest = self.cache_order.pop(0)
                self.surface_cache.pop(oldest, None)
                self.cache_pruned += 1
            return pred, False

        if action.kind == "LECTURE_ABSTRACT":
            # Abstract lecture without counterexample dissonance only works rarely (15%) even at ZPD
            if zpd_ok and action.hint_rule is not None and self.rng.random() < 0.15:
                self.believed_rule[cid] = action.hint_rule
                if action.hint_rule == self.curriculum[cid].true_rule:
                    self.assimilated[cid] = True
                    assimilated_now = True
            return pred, assimilated_now

        if action.kind == "SOCRATIC_COUNTEREXAMPLE":
            # Genuine Socratic upward assimilation: ZPD ready + cognitive dissonance!
            if zpd_ok and dissonance and action.hint_rule is not None:
                self.believed_rule[cid] = action.hint_rule
                if action.hint_rule == self.curriculum[cid].true_rule:
                    self.assimilated[cid] = True
                    assimilated_now = True
            return pred, assimilated_now

        return pred, False


# =============================================================================
# 3. O(1)-BOUNDED PEDAGOGY LEDGER & MENTOR AGENTS
# =============================================================================

@dataclass
class LessonOutcome:
    student_id: int
    concept_id: int
    tier: int
    dissonance_triggered: bool
    assimilated: bool


class PedagogyLedger:
    """O(1)-bounded teaching memory (max_lessons=12, strict Apoptosis)."""

    def __init__(self, max_lessons: int = 12) -> None:
        self.max_lessons = max_lessons
        self.records: List[LessonOutcome] = []
        self.pruned_count: int = 0

    def log(self, rec: LessonOutcome) -> None:
        self.records.append(rec)
        if len(self.records) > self.max_lessons:
            self.records.pop(0)
            self.pruned_count += 1


class BaseMentor:
    name: str = "Base"

    def teach_student(
        self,
        student_id: int,
        student: AcornStudent,
        curriculum: Sequence[ConceptSpec],
        turns: int = 18,
    ) -> None:
        raise NotImplementedError


class NeuroModSocraticMentor(BaseMentor):
    """
    Oak-tier Socratic Mentor combining:
      - Theory of Mind (Rung 38): Maintains a live hypothesis set over each
        concept's candidate rules `{0, 1, 2, 3}` for the student!
      - ZPD Zoom Scaffolding (Rung 35): Always selects the lowest unmastered
        concept tier whose prerequisites are confirmed mastered.
      - Minimal Socratic Counterexample Synthesis: Picks the exact feature
        vector `x` that maximizes disagreement between the student's surviving
        misconception hypotheses and the true rule — guaranteeing either
        immediate cognitive dissonance + upward assimilation, or decisive
        diagnostic narrowing of the student's misconception in 1 turn!
      - O(1) PedagogyLedger Apoptosis (max_lessons=12).
    """

    name = "NeuroModSocratic"

    def __init__(self, max_lessons: int = 12) -> None:
        self.ledger = PedagogyLedger(max_lessons=max_lessons)
        self.dissonances_triggered: int = 0
        self.assimilations_achieved: int = 0

    def teach_student(
        self,
        student_id: int,
        student: AcornStudent,
        curriculum: Sequence[ConceptSpec],
        turns: int = 18,
    ) -> None:
        # Live Theory-of-Mind hypothesis set per concept: which rules are still consistent with student?
        cand_rules: Dict[int, set[int]] = {c.concept_id: {0, 1, 2, 3} for c in curriculum}
        mastered_est: Dict[int, bool] = {c.concept_id: False for c in curriculum}
        used_feats: Dict[int, set[Tuple[int, int, int, int]]] = {c.concept_id: set() for c in curriculum}

        for _ in range(turns):
            # 1. Pick the lowest-tier unmastered concept whose prerequisites are mastered (ZPD!)
            target_c: Optional[ConceptSpec] = None
            for c in sorted(curriculum, key=lambda x: (x.tier, x.concept_id)):
                if not mastered_est[c.concept_id] and all(mastered_est[p] for p in c.prereqs):
                    target_c = c
                    break
            if target_c is None:
                # All 6 concepts mastered!
                break

            cid = target_c.concept_id
            true_r = target_c.true_rule
            wrong_cands = [r for r in cand_rules[cid] if r != true_r]

            # 2. Synthesize the minimal Socratic Counterexample:
            #    Pick an unused feature vector where as many surviving wrong_cands as possible
            #    disagree with `true_r`!
            best_f = ALL_FEATS[0]
            best_score = -1
            for f in ALL_FEATS:
                if f in used_feats[cid]:
                    continue
                t_ans = eval_rule(true_r, f)
                disagree_cnt = sum(1 for r in wrong_cands if eval_rule(r, f) != t_ans)
                if disagree_cnt > best_score:
                    best_score = disagree_cnt
                    best_f = f

            used_feats[cid].add(best_f)
            t_ans = eval_rule(true_r, best_f)
            action = TutoringAction(
                kind="SOCRATIC_COUNTEREXAMPLE",
                concept_id=cid,
                features=best_f,
                true_answer=t_ans,
                hint_rule=true_r,
            )
            student_pred, assimilated_now = student.receive_lesson(action)
            dissonance = (student_pred != t_ans)
            if dissonance:
                self.dissonances_triggered += 1

            self.ledger.log(
                LessonOutcome(
                    student_id=student_id,
                    concept_id=cid,
                    tier=target_c.tier,
                    dissonance_triggered=dissonance,
                    assimilated=assimilated_now,
                )
            )

            if assimilated_now:
                self.assimilations_achieved += 1
                mastered_est[cid] = True
                cand_rules[cid] = {true_r}
            else:
                # Update ToM hypothesis set: keep only rules consistent with student's observed answer!
                narrowed = {r for r in cand_rules[cid] if eval_rule(r, best_f) == student_pred}
                if narrowed:
                    cand_rules[cid] = narrowed
                if cand_rules[cid] == {true_r}:
                    mastered_est[cid] = True


class AnswerDumperMentor(BaseMentor):
    """Baseline 1: Dumps raw answers for training examples without Socratic scaffolding."""
    name = "AnswerDumper"

    def __init__(self, seed: int = 11) -> None:
        self.rng = random.Random(seed)

    def teach_student(
        self,
        student_id: int,
        student: AcornStudent,
        curriculum: Sequence[ConceptSpec],
        turns: int = 18,
    ) -> None:
        for t in range(turns):
            c = curriculum[t % len(curriculum)]
            f = self.rng.choice(ALL_FEATS)
            ans = eval_rule(c.true_rule, f)
            student.receive_lesson(
                TutoringAction(kind="ANSWER_DUMP", concept_id=c.concept_id, features=f, true_answer=ans)
            )


class AdvancedLecturerMentor(BaseMentor):
    """Baseline 2: Lectures top-down (Tier 3 -> Tier 1) without checking ZPD or counterexamples."""
    name = "AdvancedLecturer"

    def __init__(self, seed: int = 22) -> None:
        self.rng = random.Random(seed)

    def teach_student(
        self,
        student_id: int,
        student: AcornStudent,
        curriculum: Sequence[ConceptSpec],
        turns: int = 18,
    ) -> None:
        top_down = sorted(curriculum, key=lambda c: (-c.tier, c.concept_id))
        for t in range(turns):
            c = top_down[t % len(top_down)]
            f = self.rng.choice(ALL_FEATS)
            ans = eval_rule(c.true_rule, f)
            student.receive_lesson(
                TutoringAction(
                    kind="LECTURE_ABSTRACT",
                    concept_id=c.concept_id,
                    features=f,
                    true_answer=ans,
                    hint_rule=c.true_rule,
                )
            )


class RandomExerciseTutor(BaseMentor):
    """Baseline 3: Uses Socratic counterexample format but picks random concepts/features without ToM/ZPD."""
    name = "RandomExerciseTutor"

    def __init__(self, seed: int = 33) -> None:
        self.rng = random.Random(seed)

    def teach_student(
        self,
        student_id: int,
        student: AcornStudent,
        curriculum: Sequence[ConceptSpec],
        turns: int = 18,
    ) -> None:
        for _ in range(turns):
            c = self.rng.choice(curriculum)
            f = self.rng.choice(ALL_FEATS)
            ans = eval_rule(c.true_rule, f)
            student.receive_lesson(
                TutoringAction(
                    kind="SOCRATIC_COUNTEREXAMPLE",
                    concept_id=c.concept_id,
                    features=f,
                    true_answer=ans,
                    hint_rule=c.true_rule,
                )
            )


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_mentor_on_seed(
    mentor: BaseMentor,
    seed: int,
    n_students: int = 10,
    turns: int = 18,
) -> Dict[str, float]:
    rng = random.Random(seed)
    holdout_hits = 0
    holdout_tot = 0
    t3_hits = 0
    t3_tot = 0
    assim_sum = 0
    assim_tot = 0

    for sid in range(n_students):
        curriculum = make_curriculum(seed=seed * 50 + sid)
        student = AcornStudent(curriculum, seed=seed * 100 + sid, max_cache=12)
        mentor.teach_student(sid, student, curriculum, turns=turns)

        # Evaluate student SOLO on 24 unseen holdout transfer problems (4 per concept)
        # Clear any training cache overlap by picking 4 fresh feature vectors per concept
        # (for fair comparison against AnswerDumper, sample from ALL_FEATS with fresh seed)
        for c in curriculum:
            assim_tot += 1
            if student.assimilated[c.concept_id]:
                assim_sum += 1
            # Test on 4 unseen holdout vectors (not in student's surface_cache if possible)
            unseen = [f for f in ALL_FEATS if (c.concept_id, f) not in student.surface_cache]
            pool = unseen if len(unseen) >= 4 else ALL_FEATS
            test_vecs = rng.sample(pool, 4)
            for f in test_vecs:
                pred = student.predict(c.concept_id, f)
                truth = eval_rule(c.true_rule, f)
                holdout_tot += 1
                if pred == truth:
                    holdout_hits += 1
                if c.tier == 3:
                    t3_tot += 1
                    if pred == truth:
                        t3_hits += 1

    holdout_acc = holdout_hits / max(1, holdout_tot)
    t3_acc = t3_hits / max(1, t3_tot)
    assim_rate = assim_sum / max(1, assim_tot)
    score = 0.40 * holdout_acc + 0.35 * t3_acc + 0.25 * assim_rate

    out: Dict[str, float] = {
        "pedagogy_score": score,
        "holdout_acc": holdout_acc,
        "tier3_mastery": t3_acc,
        "assimilation_rate": assim_rate,
    }
    if isinstance(mentor, NeuroModSocraticMentor):
        out["dissonances"] = float(mentor.dissonances_triggered)
        out["ledger_retained"] = float(len(mentor.ledger.records))
        out["ledger_pruned"] = float(mentor.ledger.pruned_count)
    return out


def run_socratic_pedagogy_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSocratic", lambda s: NeuroModSocraticMentor(max_lessons=12)),
        ("RandomExerciseTutor", lambda s: RandomExerciseTutor(seed=s + 100)),
        ("AnswerDumper", lambda s: AnswerDumperMentor(seed=s + 200)),
        ("AdvancedLecturer", lambda s: AdvancedLecturerMentor(seed=s + 300)),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_mentor_on_seed(fac(s), seed=s, n_students=10, turns=18))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSocratic"]
    best_base = max(
        summary["RandomExerciseTutor"]["pedagogy_score"],
        summary["AnswerDumper"]["pedagogy_score"],
        summary["AdvancedLecturer"]["pedagogy_score"],
    )
    passed = (
        nm["pedagogy_score"] >= 0.95
        and nm["pedagogy_score"] > best_base + 0.30
        and nm["tier3_mastery"] >= 0.95
        and nm["assimilation_rate"] >= 0.95
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestSocraticPedagogy(unittest.TestCase):
    def test_socratic_scaffolding_beats_answer_dumping_and_random_tutor(self) -> None:
        rep = run_socratic_pedagogy_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreater(s["NeuroModSocratic"]["pedagogy_score"], 0.95)
        self.assertLess(s["AnswerDumper"]["assimilation_rate"], 0.05)
        self.assertLess(s["AdvancedLecturer"]["tier3_mastery"], 0.65)

    def test_strict_o1_pedagogy_ledger_and_student_cache_apoptosis(self) -> None:
        ledger = PedagogyLedger(max_lessons=6)
        for i in range(30):
            ledger.log(LessonOutcome(student_id=0, concept_id=i % 6, tier=1, dissonance_triggered=True, assimilated=True))
        self.assertLessEqual(len(ledger.records), 6)
        self.assertEqual(ledger.pruned_count, 24)

        curr = make_curriculum(seed=7)
        stu = AcornStudent(curr, seed=7, max_cache=4)
        for idx, f in enumerate(ALL_FEATS[:10]):
            stu.receive_lesson(TutoringAction("ANSWER_DUMP", 0, f, eval_rule(curr[0].true_rule, f)))
        self.assertLessEqual(len(stu.surface_cache), 4)
        self.assertEqual(stu.cache_pruned, 6)


if __name__ == "__main__":
    report = run_socratic_pedagogy_benchmark()
    print("=== NeuroMod v6.0.0 — Rung 39: Socratic Pedagogy & Acorn Scaffolding (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = (
                f" | Dissonances={m['dissonances']:.1f}"
                f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
            )
        print(
            f"{name:20s} | Score={m['pedagogy_score']:.3f} | HoldoutAcc={m['holdout_acc']:.1%} "
            f"| Tier3={m['tier3_mastery']:.1%} | Assimilated={m['assimilation_rate']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
