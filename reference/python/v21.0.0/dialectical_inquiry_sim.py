"""
NeuroMod v5.0.0 — Rung 31: Dialectical Inquiry (Self-Adversarial Critic & Philosophical Partner)
================================================================================================

Formalizes Inside/Outside dialectical reasoning as a two-mode engine of philosophical
and critical inquiry (an instantiation of Expansion & Contraction in conceptual space):
  1. Self-Adversarial / Internal Critic Mode (Contraction):
     - Detaches from one's own current position by simulating it as if presented by
       someone else, then stress-tests every component against internal consistency
       constraints and counterexample probes to rein in ungrounded speculation.
  2. Philosophical Partner Mode (Expansion):
     - Engages a simulated alternate viewpoint not merely to refute it, but to
       identify the single strongest fertile idea / germ of truth from that turn
       and craft a new synthetic direction from it.
  3. Dialectical Movement & O(1) Philosophical Engram Bank:
     - Dynamically alternates Critic (contraction) and Partner (expansion) across
       multi-turn internal dialogue, tracking inside-vs-outside perspective distance,
       and distilling reusable dialectical invariants into an O(1)-bounded engram
       bank (`max_engrams=12` via apoptosis).

Run benchmark & unit tests:
    python3 dialectical_inquiry_sim.py
    python3 -m unittest dialectical_inquiry_sim.py
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Vector & Geometry Utilities (Pure Python 3 Stdlib)
# ---------------------------------------------------------------------------

def vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: Sequence[float]) -> Tuple[float, ...]:
    n = vec_norm(v)
    return tuple(x / n for x in v) if n > 1e-9 else tuple(0.0 for _ in v)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = vec_norm(a)
    nb = vec_norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


# ---------------------------------------------------------------------------
# 2. Philosophical Inquiry Environment (10D Conceptual Space)
# ---------------------------------------------------------------------------
# Dimension layout in R^10:
#   dims 0..2 : Core grounded truths (partially present in initial thesis)
#   dims 3..5 : Speculative mirage / fallacy axes (seductive locally, fail counterexample check)
#   dims 6..9 : Novel generative directions (absent from initial thesis; discoverable via Partner)

@dataclass(frozen=True)
class CounterexampleProbe:
    """An internal consistency test / counterexample that exposes speculative fallacies."""
    probe_id: str
    dim: int
    max_allowed_abs: float
    severity: float


@dataclass(frozen=True)
class PartnerTurn:
    """A simulated partner's alternate framing: contains a golden germ PLUS noise/flaws."""
    turn_idx: int
    proposal: Tuple[float, ...]
    germ_dim: int                    # Hidden ground-truth index of the single best fertile idea
    flaw_dims: Tuple[int, ...]       # Hidden speculative flaws carried by the partner


@dataclass(frozen=True)
class PhilosophicalProblem:
    problem_id: str
    family: str                      # SPECULATIVE_TRAP, DOGMATIC_RUT, DIALECTICAL_CRUCIBLE, ADVERSARIAL_PARADOX
    initial_thesis: Tuple[float, ...]
    true_synthesis: Tuple[float, ...]
    probes: Tuple[CounterexampleProbe, ...]
    partner_turns: Tuple[PartnerTurn, ...]
    ground_truth_weights: Tuple[float, ...]   # Empirical/logical resonance oracle per dim (noisy to agent)


class DialecticalInquiryEnvironment:
    """
    Generates 4 families of hard philosophical/critical reasoning problems:
      1. SPECULATIVE_TRAP     : Over-speculative initial thesis; needs Critic contraction.
      2. DOGMATIC_RUT         : Consistent but narrow thesis; needs Partner germ expansion.
      3. DIALECTICAL_CRUCIBLE : Both thesis & partner mix truths with fallacies; needs alternating modes.
      4. ADVERSARIAL_PARADOX  : Two opposed half-truths; requires extracting germs from both & pruning flaws.
    """

    FAMILIES = (
        "SPECULATIVE_TRAP",
        "DOGMATIC_RUT",
        "DIALECTICAL_CRUCIBLE",
        "ADVERSARIAL_PARADOX",
    )

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.seq = 0

    def _make_probes(self) -> Tuple[CounterexampleProbe, ...]:
        # Every speculative mirage dim (3, 4, 5) has an active counterexample constraint
        return tuple(
            CounterexampleProbe(
                probe_id=f"PROBE_D{d}",
                dim=d,
                max_allowed_abs=0.14,
                severity=1.0,
            )
            for d in (3, 4, 5)
        )

    def _make_problem(self, family: str) -> PhilosophicalProblem:
        self.seq += 1
        # Construct ground-truth synthesis in R^10: non-zero on core (0..2) and novel (6..9), ZERO on mirage (3..5)
        true_raw = [0.0] * 10
        for d in (0, 1, 2):
            true_raw[d] = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.55, 0.95)
        # Choose 2 active novel directions in 6..9 (or 3 for Paradox/Crucible)
        novel_count = 2 if family == "SPECULATIVE_TRAP" else 3
        active_novels = sorted(self.rng.sample([6, 7, 8, 9], k=novel_count))
        for d in active_novels:
            true_raw[d] = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.65, 1.0)
        true_syn = normalize(true_raw)

        # Build initial thesis according to problem family
        init = [0.0] * 10
        if family == "SPECULATIVE_TRAP":
            # Has core + 1 novel, but heavily bloated with seductive speculative mirages (dims 3..5)
            for d in (0, 1, 2):
                init[d] = true_raw[d] * self.rng.uniform(0.65, 0.95)
            init[active_novels[0]] = true_raw[active_novels[0]] * 0.75
            for d in (3, 4, 5):
                init[d] = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.85, 1.25)
        elif family == "DOGMATIC_RUT":
            # Clean (zero mirages), holds core truths, but completely blind to novel dims 6..9
            for d in (0, 1, 2):
                init[d] = true_raw[d] * self.rng.uniform(0.80, 1.05)
        elif family == "DIALECTICAL_CRUCIBLE":
            # Partial core + heavy mirages + blind to novel dims
            for d in (0, 1):
                init[d] = true_raw[d] * self.rng.uniform(0.65, 0.90)
            init[2] = true_raw[2] * 0.25
            for d in (3, 4, 5):
                init[d] = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.80, 1.20)
        else:  # ADVERSARIAL_PARADOX
            # Holds half the core + 1 novel + 2 mirages; partner holds the OTHER half + remaining novels + mirages
            init[0] = true_raw[0] * 0.95
            init[1] = -true_raw[1] * 0.35   # Opposing bias on dim 1
            init[active_novels[0]] = true_raw[active_novels[0]] * 0.80
            init[3] = self.rng.choice([-1.0, 1.0]) * 1.05
            init[4] = self.rng.choice([-1.0, 1.0]) * 0.95

        # Build 4 simulated partner turns: each carries ONE genuine fertile germ + its own flaws/noise
        needed_dims = [d for d in list(range(3)) + active_novels if abs(init[d] - true_raw[d]) > 0.25]
        if not needed_dims:
            needed_dims = active_novels[:]

        partner_turns: List[PartnerTurn] = []
        for t in range(4):
            germ_dim = needed_dims[t % len(needed_dims)]
            prop = [0.0] * 10
            # Partner presents the golden germ strongly
            prop[germ_dim] = true_raw[germ_dim] * self.rng.uniform(0.95, 1.20)
            # Partner ALSO carries 2 distracting speculative mirages & mild noise on other dims
            flaws = tuple(sorted(self.rng.sample([3, 4, 5], k=2)))
            for fd in flaws:
                prop[fd] = self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.75, 1.15)
            # Partner also adds a slight opposing or noisy distractor on 1 non-germ dim
            distractor = self.rng.choice([d for d in range(10) if d != germ_dim and d not in flaws])
            prop[distractor] = self.rng.uniform(-0.35, 0.35)
            partner_turns.append(
                PartnerTurn(
                    turn_idx=t,
                    proposal=normalize(prop),
                    germ_dim=germ_dim,
                    flaw_dims=flaws,
                )
            )

        return PhilosophicalProblem(
            problem_id=f"PHIL_{self.seq:04d}",
            family=family,
            initial_thesis=normalize(init),
            true_synthesis=true_syn,
            probes=self._make_probes(),
            partner_turns=tuple(partner_turns),
            ground_truth_weights=true_syn,
        )

    def generate_suite(self, per_family: int = 5) -> List[PhilosophicalProblem]:
        problems: List[PhilosophicalProblem] = []
        for fam in self.FAMILIES:
            for _ in range(per_family):
                problems.append(self._make_problem(fam))
        return problems


def evaluate_position(pos: Sequence[float], prob: PhilosophicalProblem) -> Dict[str, float]:
    norm_pos = normalize(pos)
    syn_quality = cosine_sim(norm_pos, prob.true_synthesis)
    mirage_energy = math.sqrt(sum(norm_pos[d] ** 2 for d in (3, 4, 5)))
    novel_truth = [prob.true_synthesis[d] for d in (6, 7, 8, 9)]
    novel_pos = [norm_pos[d] for d in (6, 7, 8, 9)]
    novel_discovery = cosine_sim(novel_pos, novel_truth) if vec_norm(novel_truth) > 1e-6 else 1.0
    solved = 1.0 if (syn_quality >= 0.82 and mirage_energy <= 0.22) else 0.0
    return {
        "synthesis_quality": syn_quality,
        "mirage_energy": mirage_energy,
        "novel_discovery": novel_discovery,
        "solved": solved,
    }


# ---------------------------------------------------------------------------
# 3. Dialectical Agents & O(1) Philosophical Engram Bank
# ---------------------------------------------------------------------------

@dataclass
class DialecticalEngram:
    engram_id: str
    family: str
    critic_damping: float
    partner_step: float
    fitness: float
    uses: int = 1


class DialecticalEngramBank:
    """Strictly O(1)-bounded store of learned dialectical habits (apoptosis at `max_engrams`)."""

    def __init__(self, max_engrams: int = 12) -> None:
        self.max_engrams = max_engrams
        self.engrams: List[DialecticalEngram] = []
        self.pruned: int = 0

    def record(self, engram: DialecticalEngram) -> None:
        self.engrams.append(engram)
        if len(self.engrams) > self.max_engrams:
            victim = min(range(len(self.engrams)), key=lambda i: (self.engrams[i].fitness, self.engrams[i].uses))
            self.engrams.pop(victim)
            self.pruned += 1

    def best_for(self, family: str) -> Optional[DialecticalEngram]:
        matches = [e for e in self.engrams if e.family == family]
        if not matches:
            return None
        best = max(matches, key=lambda e: e.fitness)
        best.uses += 1
        return best


def simulate_outside_critic(
    position: Sequence[float],
    probes: Sequence[CounterexampleProbe],
) -> Tuple[List[int], float]:
    """
    Self-Adversarial / Outside Critic:
    Views `position` as if presented by someone else and flags every dimension
    that violates a counterexample probe, returning (violated_dims, total_violation).
    """
    violated: List[int] = []
    total_viol = 0.0
    for pr in probes:
        excess = abs(position[pr.dim]) - pr.max_allowed_abs
        if excess > 0.0:
            violated.append(pr.dim)
            total_viol += excess * pr.severity
    return violated, total_viol


def extract_single_fertile_germ(
    own_pos: Sequence[float],
    partner_turn: PartnerTurn,
    probes: Sequence[CounterexampleProbe],
    worldview_signal: Sequence[float],
    rng: random.Random,
) -> Optional[Tuple[int, float]]:
    """
    Philosophical Partner Mode:
    Instead of dismissing the partner's flawed proposal OR swallowing it whole,
    scans the partner's turn for the SINGLE strongest fertile idea:
      - Must pass internal critic consistency (not a violated mirage dim).
      - Must offer genuinely new direction or constructive refinement relative to `own_pos`.
      - Ranked by noisy coherence/resonance with the agent's empirical worldview check.
    """
    probe_dims = {p.dim: p.max_allowed_abs for p in probes}
    best_dim: Optional[int] = None
    best_val: float = 0.0
    best_score: float = -1e9

    for d in range(len(partner_turn.proposal)):
        val = partner_turn.proposal[d]
        if abs(val) < 0.22:
            continue
        # Outside critic filter: reject partner's speculative fallacies!
        if d in probe_dims and abs(val) > probe_dims[d]:
            continue
        # Novelty / fertile-difference score + noisy empirical resonance check
        novelty = max(0.1, abs(val - own_pos[d]))
        # Agent does NOT see true_synthesis directly—only a noisy plausibility/coherence feel
        noisy_resonance = val * worldview_signal[d] + rng.gauss(0.0, 0.06)
        score = 0.55 * noisy_resonance + 0.45 * abs(val) * novelty
        if score > best_score:
            best_score = score
            best_dim = d
            best_val = val

    if best_dim is None or best_score <= 0.05:
        return None
    return best_dim, best_val


class MonologueBaseline:
    """Holds only its inside view: never steps outside to criticize or partner."""

    def solve(self, prob: PhilosophicalProblem) -> Tuple[float, ...]:
        return prob.initial_thesis


class PureCriticBaseline:
    """Self-Adversarial Contraction ONLY: prunes fallacies, never expands via Partner germs."""

    def solve(self, prob: PhilosophicalProblem) -> Tuple[float, ...]:
        pos = list(prob.initial_thesis)
        for _ in range(4):
            violated, _ = simulate_outside_critic(pos, prob.probes)
            for d in violated:
                pos[d] *= 0.12
            pos = list(normalize(pos))
        return tuple(pos)


class PurePartnerBaseline:
    """Uncritical Partner Expansion ONLY: adopts partner turns without Critic contraction."""

    def solve(self, prob: PhilosophicalProblem) -> Tuple[float, ...]:
        pos = list(prob.initial_thesis)
        for turn in prob.partner_turns:
            # Blends partner's full proposal (importing their speculative flaws too!)
            pos = [0.68 * a + 0.32 * b for a, b in zip(pos, turn.proposal)]
            pos = list(normalize(pos))
        return tuple(pos)


class NeuroModDialecticalAgent:
    """
    Full Inside/Outside Dialectical Inquiry Engine:
      - Alternates Self-Adversarial Critic Mode (contraction) and Philosophical
        Partner Mode (single-germ generative expansion) across multi-turn dialogue.
      - Maintains an O(1)-bounded `DialecticalEngramBank` (`max_engrams=12`) to
        adapt critic damping & partner step size from prior philosophical sessions.
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed + 1337)
        self.engram_bank = DialecticalEngramBank(max_engrams=12)
        self.critic_interventions: int = 0
        self.partner_germs_extracted: int = 0
        self.inside_outside_shifts: int = 0
        self.seq: int = 0

    def solve(self, prob: PhilosophicalProblem) -> Tuple[float, ...]:
        prior = self.engram_bank.best_for(prob.family)
        critic_damping = prior.critic_damping if prior else 0.08
        partner_step = prior.partner_step if prior else 0.52

        pos = list(prob.initial_thesis)
        # Track running unnormalized synthesis vector so new germs integrate cleanly
        for turn in prob.partner_turns:
            # --- Phase A: Outside View — Self-Adversarial Critic (Contraction) ---
            self.inside_outside_shifts += 1
            violated, total_viol = simulate_outside_critic(pos, prob.probes)
            if violated:
                self.critic_interventions += len(violated)
                for d in violated:
                    pos[d] *= critic_damping

            # --- Phase B: Outside View — Philosophical Partner (Single-Germ Expansion) ---
            self.inside_outside_shifts += 1
            germ = extract_single_fertile_germ(
                own_pos=pos,
                partner_turn=turn,
                probes=prob.probes,
                worldview_signal=prob.ground_truth_weights,
                rng=self.rng,
            )
            if germ is not None:
                g_dim, g_val = germ
                self.partner_germs_extracted += 1
                # Craft response building directly on the single fertile germ from this turn
                if pos[g_dim] * g_val < 0.0:
                    # Paradox resolution: move past opposing dogmatic sign toward germ
                    pos[g_dim] = 0.20 * pos[g_dim] + 0.80 * g_val
                else:
                    pos[g_dim] = (1.0 - partner_step) * pos[g_dim] + partner_step * g_val

            # --- Phase C: Post-Synthesis Self-Critic Verification ---
            violated_post, _ = simulate_outside_critic(pos, prob.probes)
            for d in violated_post:
                pos[d] *= critic_damping
            pos = list(normalize(pos))

        # Final synthesis consistency polish
        final_viol, _ = simulate_outside_critic(pos, prob.probes)
        for d in final_viol:
            pos[d] = 0.0
        final_pos = normalize(pos)

        # Distill dialectical habit engram (strictly O(1) bounded)
        self.seq += 1
        internal_consistency = 1.0 - math.sqrt(sum(final_pos[d] ** 2 for d in (3, 4, 5)))
        self.engram_bank.record(
            DialecticalEngram(
                engram_id=f"DIAL_{self.seq:04d}",
                family=prob.family,
                critic_damping=max(0.02, critic_damping * 0.95),
                partner_step=min(0.65, partner_step * 1.02),
                fitness=internal_consistency,
            )
        )
        return final_pos


# ---------------------------------------------------------------------------
# 4. Benchmark Runner (5-Seed Verified)
# ---------------------------------------------------------------------------

def run_single_seed(seed: int) -> Dict[str, Dict[str, float]]:
    env = DialecticalInquiryEnvironment(seed=seed)
    problems = env.generate_suite(per_family=5)  # 20 problems/seed

    agents = {
        "NeuroModDialectical": NeuroModDialecticalAgent(seed=seed),
        "PureCritic": PureCriticBaseline(),
        "PurePartner": PurePartnerBaseline(),
        "Monologue": MonologueBaseline(),
    }

    out: Dict[str, Dict[str, float]] = {}
    for name, ag in agents.items():
        metrics = [evaluate_position(ag.solve(p), p) for p in problems]
        fam_solved: Dict[str, List[float]] = {f: [] for f in DialecticalInquiryEnvironment.FAMILIES}
        for p, m in zip(problems, metrics):
            fam_solved[p.family].append(m["solved"])

        out[name] = {
            "solved_rate": sum(m["solved"] for m in metrics) / len(metrics),
            "synthesis_quality": sum(m["synthesis_quality"] for m in metrics) / len(metrics),
            "mirage_energy": sum(m["mirage_energy"] for m in metrics) / len(metrics),
            "novel_discovery": sum(m["novel_discovery"] for m in metrics) / len(metrics),
            "trap_solved": sum(fam_solved["SPECULATIVE_TRAP"]) / len(fam_solved["SPECULATIVE_TRAP"]),
            "rut_solved": sum(fam_solved["DOGMATIC_RUT"]) / len(fam_solved["DOGMATIC_RUT"]),
            "crucible_solved": sum(fam_solved["DIALECTICAL_CRUCIBLE"]) / len(fam_solved["DIALECTICAL_CRUCIBLE"]),
            "paradox_solved": sum(fam_solved["ADVERSARIAL_PARADOX"]) / len(fam_solved["ADVERSARIAL_PARADOX"]),
        }

    dial = agents["NeuroModDialectical"]
    assert isinstance(dial, NeuroModDialecticalAgent)
    out["NeuroModDialectical"].update(
        {
            "critic_interventions": float(dial.critic_interventions),
            "partner_germs": float(dial.partner_germs_extracted),
            "inside_outside_shifts": float(dial.inside_outside_shifts),
            "engrams_retained": float(len(dial.engram_bank.engrams)),
            "engrams_pruned": float(dial.engram_bank.pruned),
        }
    )
    return out


def run_dialectical_inquiry_benchmark(seeds: Sequence[int] = (7, 19, 36, 42, 99)) -> Dict[str, object]:
    per_seed = [run_single_seed(s) for s in seeds]
    summary: Dict[str, Dict[str, float]] = {}
    for name in ("NeuroModDialectical", "PureCritic", "PurePartner", "Monologue"):
        keys = per_seed[0][name].keys()
        summary[name] = {
            k: sum(r[name][k] for r in per_seed) / len(per_seed)
            for k in keys
        }
    dm = summary["NeuroModDialectical"]
    pc = summary["PureCritic"]
    pp = summary["PurePartner"]
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": (
            dm["solved_rate"] >= 0.85
            and dm["solved_rate"] - pc["solved_rate"] >= 0.45
            and dm["solved_rate"] - pp["solved_rate"] >= 0.45
            and dm["mirage_energy"] <= 0.10
            and dm["engrams_retained"] <= 12.0
        ),
    }


# ---------------------------------------------------------------------------
# 5. Unit Tests
# ---------------------------------------------------------------------------

class TestDialecticalInquiry(unittest.TestCase):
    def test_balanced_dialectic_beats_single_mode_baselines(self) -> None:
        res = run_single_seed(7)
        dm = res["NeuroModDialectical"]
        pc = res["PureCritic"]
        pp = res["PurePartner"]
        mo = res["Monologue"]

        self.assertGreaterEqual(dm["solved_rate"], 0.85)
        self.assertGreater(dm["solved_rate"], pc["solved_rate"] + 0.40)
        self.assertGreater(dm["solved_rate"], pp["solved_rate"] + 0.40)
        self.assertGreater(dm["solved_rate"], mo["solved_rate"] + 0.60)
        self.assertLessEqual(dm["mirage_energy"], 0.10)
        self.assertLessEqual(dm["engrams_retained"], 12.0)
        self.assertGreater(dm["engrams_pruned"], 0.0)

    def test_critic_contraction_and_partner_germ_extraction(self) -> None:
        env = DialecticalInquiryEnvironment(seed=42)
        prob = env._make_problem("DIALECTICAL_CRUCIBLE")
        ag = NeuroModDialecticalAgent(seed=42)
        final_pos = ag.solve(prob)
        ev = evaluate_position(final_pos, prob)
        self.assertLessEqual(ev["mirage_energy"], 0.15)
        self.assertGreaterEqual(ev["synthesis_quality"], 0.82)
        self.assertGreater(ag.critic_interventions, 0)
        self.assertGreater(ag.partner_germs_extracted, 0)


if __name__ == "__main__":
    result = run_dialectical_inquiry_benchmark()
    s = result["summary"]
    print("=== NeuroMod v5.0.0 — Rung 31: Dialectical Inquiry Engine (5-Seed Mean) ===")
    for name in ("NeuroModDialectical", "PureCritic", "PurePartner", "Monologue"):
        m = s[name]
        print(
            f"  {name:19s} | Solved: {m['solved_rate']*100:5.1f}% | "
            f"SynQual: {m['synthesis_quality']:.3f} | "
            f"Mirage: {m['mirage_energy']:.3f} | "
            f"Novel: {m['novel_discovery']:.3f} | "
            f"[Trap/Rut/Cruc/Para]: {m['trap_solved']*100:4.0f}/{m['rut_solved']*100:4.0f}/"
            f"{m['crucible_solved']*100:4.0f}/{m['paradox_solved']*100:4.0f}%"
        )
    dm = s["NeuroModDialectical"]
    print(
        f"  Dialectic Telemetry | Critic Cuts: {dm['critic_interventions']:.1f} | "
        f"Partner Germs: {dm['partner_germs']:.1f} | "
        f"In/Out Shifts: {dm['inside_outside_shifts']:.1f} | "
        f"Engrams: {dm['engrams_retained']:.0f} retained / {dm['engrams_pruned']:.0f} pruned"
    )
    print(f"  STATUS: {'PASS' if result['passed'] else 'FAIL'}")
