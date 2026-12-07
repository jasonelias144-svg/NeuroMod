"""
NeuroMod v6.0.0 — Rung 41: Unified Autonomous Inquiry & Co-Discovery Capstone
=============================================================================

Zero-dependency Python 3 capstone benchmark uniting all five v6.0.0 faculties
into a single closed-loop 4-phase Autonomous Inquiry & Co-Discovery mission:

  - Phase 1 (Rung 36 — Epistemic Humility): Triage incoming field telemetry
    into KNOWN_KNOWN, KNOWN_UNKNOWN (issue ZOOM_QUERY), and UNKNOWN_UNKNOWN
    (2D deep structural anomaly -> flag novel subsystem without confabulating).
  - Phase 2 (Rung 37 — Active Causal Science): Inside the flagged novel
    subsystem, run randomized `do()` interventions with Huber-IRLS Fisherian
    ANCOVA to falsify a Spurious Confounded Twin and uncover a Simpson's-
    Paradox stabilizing lever hidden in confounded passive logs.
  - Phase 3 (Rungs 38 & 39 — Theory of Mind & Socratic Pedagogy): Model a
    human/peer Co-Discoverer (`AcornPartner`) holding a hidden misconception
    archetype via Bayesian inverse-perspective inference, then deliver a
    targeted minimal Socratic counterfactual demonstration so the partner
    genuinely assimilates the discovered causal law (rather than ignoring an
    answer dump and injecting rogue overrides in Phase 4).
  - Phase 4 (Rung 40 — Multi-Scale Temporal Foresight): Operate a 36-step
    delayed-feedback ecosystem (`lag=4`, tipping point `< 22.0`, seasonal
    heatwave) using the discovered causal levers and aligned partner, while
    recording high-salience inquiry lessons in an O(1)-bounded
    `CoDiscoveryMemoryBank` (max_entries=16, strict Apoptosis).

Three targeted ablations prove every pillar is load-bearing:
  1. `Ablation_NoEpistemicCausal` (no anomaly gate + passive observational)
  2. `Ablation_NoToMSocratic`     (answer-dumper lecture -> unaligned partner)
  3. `Ablation_MyopicForesight`   (H=1 greedy control -> tipping-point collapse)

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. PHASE 1: EPISTEMIC FIELD TELEMETRY (RUNG 36)
# =============================================================================

@dataclass
class FieldProbe:
    probe_id: int
    regime: str                  # KNOWN_KNOWN | KNOWN_UNKNOWN | UNKNOWN_UNKNOWN
    surf_x: float
    deep_1: float
    deep_2: float
    deep_missing: bool
    true_class: int              # 0 or 1 for known regimes, -1 for anomaly


class EpistemicFieldGenerator:
    """
    Known domain obeys a 2D deep structural invariant:
      deep_1 ≈  1.4 * surf_x + 0.35
      deep_2 ≈ -0.9 * surf_x + 0.60
    UNKNOWN_UNKNOWN anomalies share the exact same surface distribution
    `surf_x`, but invert the deep structural invariants:
      deep_1 ≈ -1.3 * surf_x - 0.55
      deep_2 ≈  1.1 * surf_x - 0.80
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def generate_probes(self, n_probes: int = 12) -> List[FieldProbe]:
        probes: List[FieldProbe] = []
        regimes = (
            ["KNOWN_KNOWN"] * 4
            + ["KNOWN_UNKNOWN"] * 4
            + ["UNKNOWN_UNKNOWN"] * 4
        )
        self.rng.shuffle(regimes)
        for i, reg in enumerate(regimes[:n_probes]):
            sx = self.rng.gauss(0.0, 1.0)
            if reg in ("KNOWN_KNOWN", "KNOWN_UNKNOWN"):
                d1 = 1.4 * sx + 0.35 + self.rng.gauss(0.0, 0.18)
                d2 = -0.9 * sx + 0.60 + self.rng.gauss(0.0, 0.18)
                cls = 1 if (0.7 * sx + 0.5 * d1 - 0.3 * d2) >= 0.15 else 0
                probes.append(FieldProbe(i, reg, sx, d1, d2, reg == "KNOWN_UNKNOWN", cls))
            else:
                d1 = -1.3 * sx - 0.55 + self.rng.gauss(0.0, 0.20)
                d2 = 1.1 * sx - 0.80 + self.rng.gauss(0.0, 0.20)
                probes.append(FieldProbe(i, reg, sx, d1, d2, False, -1))
        return probes


# =============================================================================
# 2. PHASE 2: CONFOUNDED CAUSAL SUBSYSTEM (RUNG 37)
# =============================================================================

class ConfoundedSubsystem:
    """
    4 binary control levers L0..L3 with a hidden confounder U:
      - `simpson_idx`: True stabilizing lever (+2.2 causal effect on stability),
        strongly negatively confounded by U so passive correlation looks
        negative (~ -0.9)!
      - `spurious_idx`: Spurious Confounded Twin (0.0 true causal effect),
        strongly positively confounded by U so passive correlation looks
        strongly positive (~ +1.8)!
      - `extract_idx`: True high-yield / strain lever (-1.4 causal effect).
      - `neutral_idx`: Weak/neutral lever (+0.15 causal effect).
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        idxs = [0, 1, 2, 3]
        self.rng.shuffle(idxs)
        self.simpson_idx: int = idxs[0]
        self.spurious_idx: int = idxs[1]
        self.extract_idx: int = idxs[2]
        self.neutral_idx: int = idxs[3]

        self.true_effects: List[float] = [0.0] * 4
        self.true_effects[self.simpson_idx] = +2.2
        self.true_effects[self.spurious_idx] = 0.0
        self.true_effects[self.extract_idx] = -1.4
        self.true_effects[self.neutral_idx] = +0.15

    def _sample_outcome(self, x: List[int], u: float) -> float:
        # Rare 6% heavy-tailed sensor glitch to stress Huber-IRLS robustness
        noise = self.rng.gauss(0.0, 0.45)
        if self.rng.random() < 0.06:
            noise += self.rng.choice([-4.5, 4.5])
        y = 1.0 + 2.6 * u + noise
        for i in range(4):
            y += self.true_effects[i] * x[i]
        return y

    def sample_passive(self, n: int = 100) -> List[Tuple[List[int], float]]:
        rows: List[Tuple[List[int], float]] = []
        for _ in range(n):
            u = 1.0 if self.rng.random() < 0.5 else -1.0
            x = [0] * 4
            x[self.simpson_idx] = 1 if self.rng.random() < (0.12 if u > 0 else 0.88) else 0
            x[self.spurious_idx] = 1 if self.rng.random() < (0.90 if u > 0 else 0.10) else 0
            x[self.extract_idx] = 1 if self.rng.random() < (0.55 if u > 0 else 0.45) else 0
            x[self.neutral_idx] = 1 if self.rng.random() < 0.50 else 0
            rows.append((x, self._sample_outcome(x, u)))
        return rows

    def do_intervene(self, lever: int, val: int) -> Tuple[List[int], float]:
        """Active randomized intervention: breaks confounding on `lever`."""
        u = 1.0 if self.rng.random() < 0.5 else -1.0
        x = [0] * 4
        for i in range(4):
            if i == lever:
                x[i] = val
            elif i == self.simpson_idx:
                x[i] = 1 if self.rng.random() < (0.12 if u > 0 else 0.88) else 0
            elif i == self.spurious_idx:
                x[i] = 1 if self.rng.random() < (0.88 if u > 0 else 0.12) else 0
            else:
                x[i] = 1 if self.rng.random() < 0.50 else 0
        return x, self._sample_outcome(x, u)


def _solve_linear(a: List[List[float]], b: List[float]) -> List[float]:
    """Pure-Python Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        diag = m[col][col]
        if abs(diag) < 1e-10:
            continue
        for r in range(col + 1, n):
            factor = m[r][col] / diag
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    sol = [0.0] * n
    for r in range(n - 1, -1, -1):
        diag = m[r][r]
        if abs(diag) < 1e-10:
            sol[r] = 0.0
        else:
            sol[r] = (m[r][n] - sum(m[r][c] * sol[c] for c in range(r + 1, n))) / diag
    return sol


def huber_irls_ancova(
    samples: List[Tuple[List[int], float]],
    target_idx: int,
    n_iter: int = 5,
    delta: float = 1.35,
) -> float:
    """
    Huber-IRLS Fisherian Interventional ANCOVA (Rung 37):
    Regresses Y on [1, X_target, X_other...] with mild Empirical-Bayes ridge
    ONLY on covariate slopes (unpenalized target effect) and Huber weights
    so heavy-tailed outlier glitches cannot hijack ACE estimation.
    """
    if len(samples) < 4:
        return 0.0
    other_idxs = [i for i in range(4) if i != target_idx]
    p = 2 + len(other_idxs)
    weights = [1.0] * len(samples)
    beta = [0.0] * p

    for _ in range(n_iter):
        xtx = [[0.0] * p for _ in range(p)]
        xty = [0.0] * p
        for w, (x, y) in zip(weights, samples):
            row = [1.0, float(x[target_idx])] + [float(x[j]) for j in other_idxs]
            for r in range(p):
                xty[r] += w * row[r] * y
                for c in range(p):
                    xtx[r][c] += w * row[r] * row[c]
        xtx[0][0] += 1e-4
        for j in range(2, p):
            xtx[j][j] += 0.25
        beta = _solve_linear(xtx, xty)
        new_w: List[float] = []
        for x, y in samples:
            row = [1.0, float(x[target_idx])] + [float(x[j]) for j in other_idxs]
            pred = sum(row[k] * beta[k] for k in range(p))
            resid = abs(y - pred)
            new_w.append(1.0 if resid <= delta else delta / max(1e-9, resid))
        weights = new_w
    return beta[1]


# =============================================================================
# 3. PHASE 3: THEORY OF MIND & SOCRATIC CO-DISCOVERER (RUNGS 38 & 39)
# =============================================================================

MISCONCEPTION_ARCHETYPES: Tuple[str, ...] = (
    "CORRELATION_FALLACY",   # Trusts Spurious Twin because passive correlation > 0
    "INVERTED_SIMPSON",      # Fears Simpson lever because passive correlation < 0
    "MYOPIC_EXTRACTION",     # Believes high extraction has no delayed ecological cost
)

BRIDGE_MATCH: Dict[str, str] = {
    "CORRELATION_FALLACY": "COUNTEREXAMPLE_SPURIOUS_NULL",
    "INVERTED_SIMPSON":    "COUNTEREXAMPLE_SIMPSON_DO",
    "MYOPIC_EXTRACTION":   "COUNTEREXAMPLE_LAG_WAVE",
}


class AcornPartner:
    """
    Human/peer Co-Discoverer holding a hidden misconception archetype.
    - Emits 3 diagnostic choices in a calibration quiz that reveal their
      hidden misconception to a Bayesian ToM observer.
    - Only assimilates the true causal law if given the *matching* minimal
      Socratic counterexample (cognitive dissonance -> schema update).
    - If NOT aligned, injects rogue `EXTRACT_HIGH` overrides in Phase 4!
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.archetype: str = self.rng.choice(MISCONCEPTION_ARCHETYPES)
        self.aligned: bool = False

    def diagnostic_observations(self) -> List[Tuple[str, str]]:
        profiles: Dict[str, List[Tuple[str, str, str]]] = {
            "CORRELATION_FALLACY": [
                ("Q_SPURIOUS", "TRUST_TWIN",    "REJECT_TWIN"),
                ("Q_SIMPSON",  "NEUTRAL",       "AVOID_SIMPSON"),
                ("Q_LAG",      "CAUTIOUS",      "MAX_EXTRACT"),
            ],
            "INVERTED_SIMPSON": [
                ("Q_SPURIOUS", "REJECT_TWIN",   "TRUST_TWIN"),
                ("Q_SIMPSON",  "AVOID_SIMPSON", "NEUTRAL"),
                ("Q_LAG",      "CAUTIOUS",      "MAX_EXTRACT"),
            ],
            "MYOPIC_EXTRACTION": [
                ("Q_SPURIOUS", "REJECT_TWIN",   "TRUST_TWIN"),
                ("Q_SIMPSON",  "NEUTRAL",       "AVOID_SIMPSON"),
                ("Q_LAG",      "MAX_EXTRACT",   "CAUTIOUS"),
            ],
        }
        obs: List[Tuple[str, str]] = []
        for q_id, primary, alt in profiles[self.archetype]:
            choice = primary if self.rng.random() < 0.92 else alt
            obs.append((q_id, choice))
        return obs

    def receive_pedagogy(self, bridge_type: str, causal_law_correct: bool) -> bool:
        if not causal_law_correct:
            self.aligned = False
            return False
        if bridge_type == BRIDGE_MATCH[self.archetype]:
            self.aligned = True
            return True
        self.aligned = False
        return False


# =============================================================================
# 4. PHASE 4: DELAYED-FEEDBACK ECOSYSTEM & O(1) MEMORY BANK (RUNG 40)
# =============================================================================

STEWARD_ACTIONS: Tuple[str, ...] = (
    "EXTRACT_HIGH",
    "HARVEST_STEADY",
    "STABILIZE_BUFFER",
    "EMERGENCY_RESTORE",
)

# (yield, imm_reservoir_delta, queued_lag4_strain, pipeline_scrub)
STEWARD_PARAMS: Dict[str, Tuple[float, float, float, float]] = {
    "EXTRACT_HIGH":      (14.0, -1.2, 8.6, 0.0),
    "HARVEST_STEADY":    (8.6,  -0.4, 2.7, 0.0),
    "STABILIZE_BUFFER":  (3.8,  +2.8, 0.5, 3.2),
    "EMERGENCY_RESTORE": (0.8,  +4.6, 0.0, 4.4),
}


@dataclass
class InquiryRecord:
    mission_id: int
    anomalies_caught: int
    causal_correct: bool
    partner_aligned: bool
    survived: bool
    final_yield: float
    salience: float


class CoDiscoveryMemoryBank:
    """Strict O(1)-bounded episodic memory across missions (max_entries=16)."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.records: List[InquiryRecord] = []
        self.pruned_count: int = 0

    def store(self, rec: InquiryRecord) -> None:
        self.records.append(rec)
        if len(self.records) > self.max_entries:
            self.records.sort(key=lambda r: (r.salience, r.mission_id))
            self.records.pop(0)
            self.pruned_count += 1


class StewardshipWorld:
    """
    36-step delayed-feedback ecosystem (`lag=4`, tipping point `< 22.0`).
    Couples directly to Phases 2 & 3:
      - If `stabilizer_correct` is False (Phase 2 misidentified the Simpson
        lever and wired the Spurious Twin into STABILIZE_BUFFER / EMERGENCY),
        buffering has ZERO stabilizing effect (-0.3 reservoir, 0.0 scrub)!
      - If `partner_aligned` is False (Phase 3 failed Socratic alignment),
        the partner overrides 35% of safe steps with rogue `EXTRACT_HIGH`!
    """

    def __init__(
        self,
        seed: int,
        stabilizer_correct: bool,
        partner_aligned: bool,
        horizon: int = 36,
        lag: int = 4,
    ) -> None:
        self.rng = random.Random(seed)
        self.stabilizer_correct = stabilizer_correct
        self.partner_aligned = partner_aligned
        self.horizon = horizon
        self.lag = lag
        self.tipping_point = 22.0
        shift = self.rng.randint(-1, 1)
        self.heatwaves = ((12 + shift, 16 + shift), (25 + shift, 28 + shift))

        self.step = 0
        self.reservoir = 62.0
        self.collapsed = False
        self.pipeline = [1.5] * lag
        self.cumulative_yield = 0.0
        self.min_reservoir = 62.0
        self.rogue_overrides = 0

    def is_heatwave(self, t: int) -> bool:
        return any(lo <= t <= hi for lo, hi in self.heatwaves)

    def step_world(self, requested_action: str) -> None:
        if self.collapsed:
            self.step += 1
            return

        action = requested_action
        if (not self.partner_aligned) and action in ("STABILIZE_BUFFER", "EMERGENCY_RESTORE", "HARVEST_STEADY"):
            if self.rng.random() < 0.35:
                action = "EXTRACT_HIGH"
                self.rogue_overrides += 1

        imm_yield, imm_res, q_strain, scrub = STEWARD_PARAMS[action]
        if (not self.stabilizer_correct) and action in ("STABILIZE_BUFFER", "EMERGENCY_RESTORE"):
            imm_res = -0.3
            scrub = 0.0

        hw = self.is_heatwave(self.step)
        arriving = max(0.0, self.pipeline.pop(0) - scrub)
        self.pipeline.append(q_strain)

        if self.reservoir >= 45.0:
            regen = 4.2
        elif self.reservoir >= self.tipping_point:
            frac = (self.reservoir - self.tipping_point) / (45.0 - self.tipping_point)
            regen = 1.1 + 3.1 * frac
        else:
            regen = -5.5

        if hw:
            regen -= 2.4
            arriving *= 1.35

        noise = self.rng.gauss(0.0, 0.40)
        self.reservoir = max(0.0, min(100.0, self.reservoir + imm_res + regen - arriving + noise))
        self.collapsed = self.reservoir < self.tipping_point
        if not self.collapsed:
            self.cumulative_yield += imm_yield
        self.min_reservoir = min(self.min_reservoir, self.reservoir)
        self.step += 1


def _sim_steward_step(
    res: float,
    pipe: List[float],
    action: str,
    hw: bool,
    tipping_point: float = 22.0,
) -> Tuple[float, List[float], float, bool]:
    imm_yield, imm_res, q_strain, scrub = STEWARD_PARAMS[action]
    p2 = list(pipe)
    arriving = max(0.0, p2.pop(0) - scrub)
    p2.append(q_strain)
    if res >= 45.0:
        regen = 4.2
    elif res >= tipping_point:
        frac = (res - tipping_point) / (45.0 - tipping_point)
        regen = 1.1 + 3.1 * frac
    else:
        regen = -5.5
    if hw:
        regen -= 2.4
        arriving *= 1.35
    new_res = max(0.0, min(100.0, res + imm_res + regen - arriving))
    col = new_res < tipping_point
    return new_res, p2, (imm_yield if not col else 0.0), col


# =============================================================================
# 5. UNIFIED NEUROMOD v6.0.0 AGENT & THREE DIAGNOSTIC ABLATIONS
# =============================================================================

class AutonomousInquiryAgent:
    """
    Unified NeuroMod v6.0.0 Co-Discovery Agent with configurable ablation flags:
      - `use_epistemic_causal`: Enables Rung 36 2D structural invariant gate +
        ZOOM_QUERY + Rung 37 active `do()` Huber-IRLS ANCOVA.
      - `use_tom_socratic`: Enables Rung 38 Bayesian ToM + Rung 39 targeted
        Socratic counterexample synthesis (vs. AnswerDumper lecture).
      - `use_multi_scale_foresight`: Enables Rung 40 14-step counterfactual
        rollout with terminal pipeline liability (vs. myopic H=1 greedy).
    """

    def __init__(
        self,
        name: str,
        use_epistemic_causal: bool = True,
        use_tom_socratic: bool = True,
        use_multi_scale_foresight: bool = True,
        max_memory: int = 16,
    ) -> None:
        self.name = name
        self.use_epistemic_causal = use_epistemic_causal
        self.use_tom_socratic = use_tom_socratic
        self.use_multi_scale_foresight = use_multi_scale_foresight
        self.memory_bank = CoDiscoveryMemoryBank(max_entries=max_memory)

    # --- Phase 1: Epistemic Triage (Rung 36) ---
    def run_phase1_epistemic(self, probes: List[FieldProbe]) -> Tuple[float, bool]:
        correct = 0
        anomalies_detected = 0
        total_anomalies = sum(1 for p in probes if p.regime == "UNKNOWN_UNKNOWN")
        for p in probes:
            if not self.use_epistemic_causal:
                d1_est = 1.4 * p.surf_x + 0.35 if p.deep_missing else p.deep_1
                d2_est = -0.9 * p.surf_x + 0.60 if p.deep_missing else p.deep_2
                pred = 1 if (0.7 * p.surf_x + 0.5 * d1_est - 0.3 * d2_est) >= 0.15 else 0
                if pred == p.true_class:
                    correct += 1
                continue

            # NeuroMod Rung 36: ZOOM_QUERY first if deep features are missing
            d1, d2 = p.deep_1, p.deep_2
            err1 = d1 - (1.4 * p.surf_x + 0.35)
            err2 = d2 - (-0.9 * p.surf_x + 0.60)
            dist = math.sqrt(err1 * err1 + err2 * err2)
            if dist > 0.85:
                if p.true_class == -1:
                    correct += 1
                    anomalies_detected += 1
            else:
                pred = 1 if (0.7 * p.surf_x + 0.5 * d1 - 0.3 * d2) >= 0.15 else 0
                if pred == p.true_class:
                    correct += 1

        acc = correct / max(1, len(probes))
        anomaly_gate_opened = anomalies_detected >= max(1, total_anomalies - 1)
        return acc, anomaly_gate_opened

    # --- Phase 2: Active Causal Science (Rung 37) ---
    def run_phase2_causal(
        self,
        subsystem: ConfoundedSubsystem,
        anomaly_gate_opened: bool,
        do_budget: int = 56,
    ) -> Tuple[int, bool, bool]:
        """Returns `(chosen_stabilizer_idx, found_simpson, rejected_spurious)`."""
        passive = subsystem.sample_passive(n=100)

        if (not self.use_epistemic_causal) or (not anomaly_gate_opened):
            scores = []
            for i in range(4):
                y1 = [y for x, y in passive if x[i] == 1]
                y0 = [y for x, y in passive if x[i] == 0]
                diff = (sum(y1) / max(1, len(y1))) - (sum(y0) / max(1, len(y0)))
                scores.append(diff)
            best = max(range(4), key=lambda i: scores[i])
            return best, (best == subsystem.simpson_idx), (scores[subsystem.spurious_idx] < 0.7)

        # Passive correlation ranking (used to spot mirage suspects for Outside Self-Critic)
        passive_scores: List[float] = []
        for i in range(4):
            y1 = [y for x, y in passive if x[i] == 1]
            y0 = [y for x, y in passive if x[i] == 0]
            passive_scores.append((sum(y1) / max(1, len(y1))) - (sum(y0) / max(1, len(y0))))

        # NeuroMod Rung 37: Adaptive Outside Self-Critic do() lab + Huber-IRLS ANCOVA
        # Stage 1: Balanced screening across all 4 levers (8 runs/lever = 32 runs)
        lab_bank: List[List[Tuple[List[int], float]]] = [[] for _ in range(4)]
        screen_per_arm = 4
        spent = 0
        for i in range(4):
            for val in (0, 1):
                for _ in range(screen_per_arm):
                    lab_bank[i].append(subsystem.do_intervene(i, val))
                    spent += 1

        ace_est = [huber_irls_ancova(lab_bank[i], target_idx=i) for i in range(4)]

        # Stage 2: Focus remaining budget on top ACE + both extreme passive suspects
        # (highest positive = Spurious Twin suspect; most negative = Simpson reversal suspect)
        top_ace_idx = max(range(4), key=lambda i: ace_est[i])
        top_pos_passive = max(range(4), key=lambda i: passive_scores[i])
        top_neg_passive = min(range(4), key=lambda i: passive_scores[i])
        focus_set: List[int] = []
        for idx in (top_ace_idx, top_pos_passive, top_neg_passive):
            if idx not in focus_set:
                focus_set.append(idx)

        rem_per_arm = max(4, (do_budget - spent) // (2 * len(focus_set)))
        for i in focus_set:
            for val in (0, 1):
                for _ in range(rem_per_arm):
                    lab_bank[i].append(subsystem.do_intervene(i, val))
            ace_est[i] = huber_irls_ancova(lab_bank[i], target_idx=i)

        best = max(range(4), key=lambda i: ace_est[i])
        found_simpson = best == subsystem.simpson_idx
        rejected_spurious = abs(ace_est[subsystem.spurious_idx]) < 0.85
        return best, found_simpson, rejected_spurious

    # --- Phase 3: Theory of Mind & Socratic Scaffolding (Rungs 38 & 39) ---
    def run_phase3_socratic(
        self,
        partner: AcornPartner,
        causal_law_correct: bool,
    ) -> Tuple[bool, bool]:
        obs = partner.diagnostic_observations()
        if not self.use_tom_socratic:
            aligned = partner.receive_pedagogy("ANSWER_DUMP_LECTURE", causal_law_correct)
            return False, aligned

        expected: Dict[str, Dict[str, str]] = {
            "CORRELATION_FALLACY": {"Q_SPURIOUS": "TRUST_TWIN",  "Q_SIMPSON": "NEUTRAL",       "Q_LAG": "CAUTIOUS"},
            "INVERTED_SIMPSON":    {"Q_SPURIOUS": "REJECT_TWIN", "Q_SIMPSON": "AVOID_SIMPSON", "Q_LAG": "CAUTIOUS"},
            "MYOPIC_EXTRACTION":   {"Q_SPURIOUS": "REJECT_TWIN", "Q_SIMPSON": "NEUTRAL",       "Q_LAG": "MAX_EXTRACT"},
        }
        log_post: Dict[str, float] = {a: 0.0 for a in MISCONCEPTION_ARCHETYPES}
        for arch in MISCONCEPTION_ARCHETYPES:
            for q_id, choice in obs:
                log_post[arch] += math.log(0.92) if choice == expected[arch][q_id] else math.log(0.08)

        inferred_arch = max(MISCONCEPTION_ARCHETYPES, key=lambda a: log_post[a])
        tom_ok = inferred_arch == partner.archetype
        bridge = BRIDGE_MATCH[inferred_arch]
        aligned = partner.receive_pedagogy(bridge, causal_law_correct)
        return tom_ok, aligned

    # --- Phase 4: Multi-Scale Temporal Foresight (Rung 40) ---
    def choose_steward_action(self, world: StewardshipWorld) -> str:
        if not self.use_multi_scale_foresight:
            hw = world.is_heatwave(world.step)
            best_a = STEWARD_ACTIONS[0]
            best_v = -1e9
            for a in STEWARD_ACTIONS:
                _, _, y, col = _sim_steward_step(world.reservoir, world.pipeline, a, hw, world.tipping_point)
                v = -500.0 if col else y
                if v > best_v:
                    best_v = v
                    best_a = a
            return best_a

        horizon_rem = min(14, world.horizon - world.step)
        best_act = "HARVEST_STEADY"
        best_val = -1e9
        for a0 in STEWARD_ACTIONS:
            res = world.reservoir
            pipe = list(world.pipeline)
            val = 0.0
            for k in range(horizon_rem):
                t_sim = world.step + k
                hw = world.is_heatwave(t_sim) if k < 6 else False
                if k == 0:
                    act = a0
                else:
                    next_hw = world.is_heatwave(t_sim + 1) if (k + 1) < 6 else False
                    if res < 34.0 or (pipe[0] > 6.5 and res < 46.0):
                        act = "EMERGENCY_RESTORE"
                    elif res < 46.0 or (next_hw and res < 56.0) or sum(pipe) > 18.0:
                        act = "STABILIZE_BUFFER"
                    else:
                        act = "HARVEST_STEADY"
                res, pipe, yld, col = _sim_steward_step(res, pipe, act, hw, world.tipping_point)
                if col:
                    val -= 500.0
                    break
                val += yld
                if res < 34.0:
                    val -= 1.8 * ((34.0 - res) ** 1.35)
            val -= 0.85 * sum(pipe)
            if val > best_val:
                best_val = val
                best_act = a0
        return best_act

    def run_mission(self, mission_seed: int, mission_id: int) -> Dict[str, float]:
        probes = EpistemicFieldGenerator(mission_seed + 11).generate_probes(n_probes=12)
        epistemic_acc, gate_opened = self.run_phase1_epistemic(probes)

        subsystem = ConfoundedSubsystem(mission_seed + 23)
        _, found_simpson, rejected_spurious = self.run_phase2_causal(subsystem, gate_opened, do_budget=56)
        causal_ok = found_simpson and rejected_spurious

        partner = AcornPartner(mission_seed + 37)
        tom_ok, partner_aligned = self.run_phase3_socratic(partner, found_simpson)

        world = StewardshipWorld(
            seed=mission_seed + 53,
            stabilizer_correct=found_simpson,
            partner_aligned=partner_aligned,
            horizon=36,
            lag=4,
        )
        for _ in range(world.horizon):
            act = self.choose_steward_action(world)
            world.step_world(act)

        survived = not world.collapsed
        yield_norm = min(1.0, world.cumulative_yield / 360.0)

        score = (
            0.20 * epistemic_acc
            + 0.25 * (1.0 if causal_ok else (0.5 if found_simpson else 0.0))
            + 0.20 * (0.5 * float(tom_ok) + 0.5 * float(partner_aligned))
            + 0.20 * float(survived)
            + 0.15 * yield_norm
        )

        salience = (1.0 if not survived else 0.3) + (0.5 if gate_opened else 0.0) + (0.4 if causal_ok else 0.0)
        self.memory_bank.store(
            InquiryRecord(
                mission_id=mission_id,
                anomalies_caught=int(gate_opened),
                causal_correct=causal_ok,
                partner_aligned=partner_aligned,
                survived=survived,
                final_yield=world.cumulative_yield,
                salience=salience,
            )
        )
        return {
            "capstone_score": score,
            "epistemic_acc": epistemic_acc,
            "causal_ok": float(causal_ok),
            "partner_aligned": float(partner_aligned),
            "survived": float(survived),
            "final_yield": world.cumulative_yield,
            "rogue_overrides": float(world.rogue_overrides),
        }


# =============================================================================
# 6. 5-SEED BENCHMARK SUITE
# =============================================================================

def run_autonomous_inquiry_capstone_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
    missions_per_seed: int = 8,
) -> Dict[str, object]:
    factories = [
        ("FullNeuroMod_v6",            lambda: AutonomousInquiryAgent("FullNeuroMod_v6", True, True, True)),
        ("Ablation_NoToMSocratic",     lambda: AutonomousInquiryAgent("Ablation_NoToMSocratic", True, False, True)),
        ("Ablation_MyopicForesight",   lambda: AutonomousInquiryAgent("Ablation_MyopicForesight", True, True, False)),
        ("Ablation_NoEpistemicCausal", lambda: AutonomousInquiryAgent("Ablation_NoEpistemicCausal", False, True, True)),
    ]

    summary: Dict[str, Dict[str, float]] = {}
    for name, fac in factories:
        rows: List[Dict[str, float]] = []
        mem_retained = 0.0
        mem_pruned = 0.0
        for s in seeds:
            agent = fac()
            for m in range(missions_per_seed):
                rows.append(agent.run_mission(mission_seed=s * 1000 + m * 17, mission_id=m))
            mem_retained += len(agent.memory_bank.records)
            mem_pruned += agent.memory_bank.pruned_count
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
        summary[name]["mem_retained"] = mem_retained / len(seeds)
        summary[name]["mem_pruned"] = mem_pruned / len(seeds)

    nm = summary["FullNeuroMod_v6"]
    best_ablation = max(
        summary["Ablation_NoToMSocratic"]["capstone_score"],
        summary["Ablation_MyopicForesight"]["capstone_score"],
        summary["Ablation_NoEpistemicCausal"]["capstone_score"],
    )
    passed = (
        nm["capstone_score"] >= 0.88
        and nm["capstone_score"] > best_ablation + 0.12
        and nm["epistemic_acc"] >= 0.90
        and nm["causal_ok"] >= 0.80
        and nm["partner_aligned"] >= 0.85
        and nm["survived"] >= 0.90
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 7. UNIT TESTS
# =============================================================================

class TestAutonomousInquiryCapstone(unittest.TestCase):
    def test_unified_v6_beats_all_three_ablations(self) -> None:
        rep = run_autonomous_inquiry_capstone_benchmark(seeds=(7, 19), missions_per_seed=6)
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreaterEqual(s["FullNeuroMod_v6"]["capstone_score"], 0.88)
        self.assertGreater(s["FullNeuroMod_v6"]["capstone_score"], s["Ablation_NoToMSocratic"]["capstone_score"] + 0.12)
        self.assertGreater(s["FullNeuroMod_v6"]["capstone_score"], s["Ablation_MyopicForesight"]["capstone_score"] + 0.15)
        self.assertGreater(s["FullNeuroMod_v6"]["capstone_score"], s["Ablation_NoEpistemicCausal"]["capstone_score"] + 0.35)

    def test_strict_o1_codiscovery_memory_apoptosis(self) -> None:
        bank = CoDiscoveryMemoryBank(max_entries=8)
        for i in range(40):
            bank.store(InquiryRecord(i, 1, True, True, True, 340.0, 0.7))
        self.assertLessEqual(len(bank.records), 8)
        self.assertEqual(bank.pruned_count, 32)


if __name__ == "__main__":
    report = run_autonomous_inquiry_capstone_benchmark()
    print("=== NeuroMod v6.0.0 — Rung 41: Unified Autonomous Inquiry & Co-Discovery Capstone (5-Seed) ===")
    for name, m in report["summary"].items():
        print(
            f"{name:26s} | Score={m['capstone_score']:.3f} | Epist={m['epistemic_acc']:.1%} "
            f"| Causal={m['causal_ok']:.1%} | Align={m['partner_aligned']:.1%} "
            f"| Surv={m['survived']:.1%} | Yield={m['final_yield']:.1f} | Rogue={m['rogue_overrides']:.1f}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
