"""
NeuroMod v6.0.0 — Rung 37: Active Causal Experimentation & Falsification
========================================================================

Zero-dependency Python 3 simulation and benchmark for active scientific
discovery in confounded causal worlds (Simpson's Paradox + Spurious Common
Causes):

  - ConfoundedCausalWorld: 4 observable binary variables (X0..X3), 1 hidden
    unobserved confounder U, and continuous outcome Y. Every world embeds:
      1. A Simpson's-Paradox true causal lever whose passive observational
         correlation has the *opposite sign* of its true causal effect.
      2. A Spurious Confounded Twin with zero true causal effect but strong
         passive observational correlation driven by hidden U.
      3. A secondary true causal lever (direct or mediated) + a neutral node.
  - NeuroModCausalScientist: Couples Dialectical Inquiry (Partner Mode spawns
    competing {POS, NEG, ZERO} causal hypotheses; Outside Self-Critic designs
    crucial paired `do(X_i=v)` falsification experiments under a strict lab
    budget B=40) with an O(1)-bounded `CausalLawBank` (max_laws=16, strict
    Apoptosis) that commits only experimentally survived causal laws.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. CONFOUNDED CAUSAL WORLD (PEARL DO-CALCULUS SURGERY)
# =============================================================================

@dataclass(frozen=True)
class CausalWorldSpec:
    world_id: int
    true_effects: Tuple[float, float, float, float]   # True causal effect of X_i on Y
    u_to_x: Tuple[float, float, float, float]         # P(X_i=1 | U=1) vs P(X_i=1 | U=0) coupling
    u_to_y: float                                     # Hidden confounder U's direct effect on Y
    simpson_idx: int                                  # Index of Simpson's-Paradox reversed lever
    spurious_idx: int                                 # Index of Spurious Confounded Twin (true=0)
    secondary_idx: int                                # Index of secondary true causal lever


class ConfoundedCausalWorld:
    """
    Structural Causal Model (SCM) with unobserved confounder U in {0, 1}:
      - Passive observation: U ~ Bernoulli(0.5); X_i depends on U; Y = u_to_y*U + sum(w_i*X_i) + eps.
      - Active intervention `do(X_k = v)`: severs U -> X_k, clamps X_k = v, leaves
        all other variables drawn from their structural equations (with U still
        active on Y and non-intervened variables, creating realistic experimental noise!).
    """

    def __init__(self, spec: CausalWorldSpec, seed: int) -> None:
        self.spec = spec
        self.rng = random.Random(seed)
        self.interventions_used: int = 0

    def _draw_x(self, idx: int, u: int) -> int:
        c = self.spec.u_to_x[idx]
        # c > 0 means positively coupled with U; c < 0 means negatively coupled with U
        if c >= 0.0:
            p1 = 0.5 + 0.5 * c if u == 1 else 0.5 - 0.5 * c
        else:
            ac = -c
            p1 = 0.5 - 0.5 * ac if u == 1 else 0.5 + 0.5 * ac
        p1 = max(0.05, min(0.95, p1))
        return 1 if self.rng.random() < p1 else 0

    def sample_observational(self, n: int = 120) -> List[Tuple[Tuple[int, int, int, int], float]]:
        rows: List[Tuple[Tuple[int, int, int, int], float]] = []
        for _ in range(n):
            u = 1 if self.rng.random() < 0.5 else 0
            xs = tuple(self._draw_x(i, u) for i in range(4))
            y = (
                self.spec.u_to_y * (1.0 if u == 1 else -1.0)
                + sum(self.spec.true_effects[i] * xs[i] for i in range(4))
                + self.rng.gauss(0.0, 0.30)
            )
            rows.append((xs, y))
        return rows

    def intervene(self, var_idx: int, value: int) -> Tuple[Tuple[int, int, int, int], float]:
        """Executes Pearl graph surgery `do(X_{var_idx} = value)`."""
        self.interventions_used += 1
        u = 1 if self.rng.random() < 0.5 else 0
        xs_list = [self._draw_x(i, u) for i in range(4)]
        xs_list[var_idx] = 1 if value else 0
        xs = (xs_list[0], xs_list[1], xs_list[2], xs_list[3])
        y = (
            self.spec.u_to_y * (1.0 if u == 1 else -1.0)
            + sum(self.spec.true_effects[i] * xs[i] for i in range(4))
            + self.rng.gauss(0.0, 0.30)
        )
        return xs, y

    def true_do_expectation(self, var_idx: int, value: int) -> float:
        """Exact E[Y | do(X_{var_idx} = value)] for oracle evaluation."""
        # E[U_signed] = 0, E[X_j] = 0.5 for all j != var_idx
        exp_y = 0.0
        for j in range(4):
            if j == var_idx:
                exp_y += self.spec.true_effects[j] * (1.0 if value else 0.0)
            else:
                exp_y += self.spec.true_effects[j] * 0.5
        return exp_y

    def true_signs(self) -> Tuple[int, int, int, int]:
        def sgn(w: float) -> int:
            if w > 0.35:
                return 1
            if w < -0.35:
                return -1
            return 0
        return (
            sgn(self.spec.true_effects[0]),
            sgn(self.spec.true_effects[1]),
            sgn(self.spec.true_effects[2]),
            sgn(self.spec.true_effects[3]),
        )

    def optimal_single_intervention(self) -> Tuple[int, int]:
        best_pair = (0, 1)
        best_val = -1e9
        for i in range(4):
            for v in (0, 1):
                ev = self.true_do_expectation(i, v)
                if ev > best_val:
                    best_val = ev
                    best_pair = (i, v)
        return best_pair


def generate_causal_worlds(seed: int, n_worlds: int = 12) -> List[ConfoundedCausalWorld]:
    rng = random.Random(seed)
    worlds: List[ConfoundedCausalWorld] = []
    for wid in range(n_worlds):
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        simp_i, spur_i, sec_i, neut_i = perm

        # Randomize overall sign polarity so no agent can hardcode "+"
        simp_sign = 1.0 if rng.random() < 0.5 else -1.0
        sec_sign = 1.0 if rng.random() < 0.5 else -1.0

        # True causal effects:
        #   - simp_i: strong true causal lever (magnitude 1.55)
        #   - spur_i: ZERO true causal effect (spurious decoy!)
        #   - sec_i: moderate true causal lever (magnitude 1.05)
        #   - neut_i: zero true causal effect (true neutral)
        eff = [0.0, 0.0, 0.0, 0.0]
        eff[simp_i] = simp_sign * rng.uniform(1.45, 1.75)
        eff[spur_i] = 0.0
        eff[sec_i] = sec_sign * rng.uniform(0.95, 1.20)
        eff[neut_i] = 0.0

        # Hidden confounder U strongly drives Y in the SAME sign as simp_sign,
        # while ANTI-correlating with simp_i -> creates a clean Simpson's Paradox reversal!
        u_to_y = simp_sign * rng.uniform(2.1, 2.5)
        u_to_x = [0.0, 0.0, 0.0, 0.0]
        u_to_x[simp_i] = -0.84      # Anti-coupled with U -> passive corr flips sign!
        u_to_x[spur_i] = 0.88       # Strongly coupled with U -> huge spurious passive corr!
        u_to_x[sec_i] = 0.15 if rng.random() < 0.5 else -0.15
        u_to_x[neut_i] = 0.05

        spec = CausalWorldSpec(
            world_id=wid,
            true_effects=(eff[0], eff[1], eff[2], eff[3]),
            u_to_x=(u_to_x[0], u_to_x[1], u_to_x[2], u_to_x[3]),
            u_to_y=u_to_y,
            simpson_idx=simp_i,
            spurious_idx=spur_i,
            secondary_idx=sec_i,
        )
        worlds.append(ConfoundedCausalWorld(spec, seed=seed * 100 + wid))
    return worlds


# =============================================================================
# 2. O(1)-BOUNDED CAUSAL LAW BANK (APOPTOSIS) & DIALECTICAL EXPERIMENTER
# =============================================================================

@dataclass
class CausalLawRecord:
    world_id: int
    inferred_signs: Tuple[int, int, int, int]
    estimated_ace: Tuple[float, float, float, float]
    mirages_falsified: int
    confidence: float


class CausalLawBank:
    """
    O(1)-bounded Worldview store of experimentally verified causal laws
    (max_laws=16). Enforces strict Apoptosis when capacity is exceeded.
    """

    def __init__(self, max_laws: int = 16) -> None:
        self.max_laws = max_laws
        self.laws: List[CausalLawRecord] = []
        self.pruned_count: int = 0

    def commit(self, record: CausalLawRecord) -> None:
        self.laws.append(record)
        if len(self.laws) > self.max_laws:
            # Evict lowest-confidence oldest law
            self.laws.sort(key=lambda r: (r.confidence, r.world_id))
            self.laws.pop(0)
            self.pruned_count += 1


@dataclass
class ScientificReport:
    inferred_signs: Tuple[int, int, int, int]
    estimated_ace: Tuple[float, float, float, float]
    best_intervention: Tuple[int, int]
    mirages_falsified: int = 0
    experiments_run: int = 0


def compute_observational_contrasts(
    obs_data: Sequence[Tuple[Tuple[int, int, int, int], float]],
) -> List[float]:
    contrasts: List[float] = []
    for i in range(4):
        y1 = [y for xs, y in obs_data if xs[i] == 1]
        y0 = [y for xs, y in obs_data if xs[i] == 0]
        m1 = sum(y1) / len(y1) if y1 else 0.0
        m0 = sum(y0) / len(y0) if y0 else 0.0
        contrasts.append(m1 - m0)
    return contrasts


def _sign_from_effect(val: float, threshold: float = 0.55) -> int:
    if val > threshold:
        return 1
    if val < -threshold:
        return -1
    return 0


# =============================================================================
# 3. SCIENTIST AGENTS (NEUROMOD VS. THREE BASELINES)
# =============================================================================

class BaseCausalScientist:
    name: str = "Base"

    def investigate(
        self,
        world: ConfoundedCausalWorld,
        obs_data: Sequence[Tuple[Tuple[int, int, int, int], float]],
        budget: int = 40,
    ) -> ScientificReport:
        raise NotImplementedError


class NeuroModCausalScientist(BaseCausalScientist):
    """
    Active Causal Experimentation & Falsification Engine:
      - Partner Mode: Screens observational contrasts and initializes a
        skeptical hypothesis space {POS, NEG, ZERO} for every variable.
      - Outside Self-Critic Mode: Designs paired `do(X_i=1)` / `do(X_i=0)`
        crucial experiments under budget B, prioritizing:
          1. Coverage of all 4 variables (1 paired probe each = 8 runs),
             using covariate-adjusted variance reduction (subtracting the
             observational proxy for unobserved U via non-intervened proxies!).
          2. Adaptive falsification allocation of the remaining budget to
             whichever variable has the highest posterior ambiguity or largest
             obs-vs-do discrepancy (actively hunting Simpson's reversals!).
      - CausalLawBank: Commits only experimentally verified causal laws under
        strict O(1) Apoptosis.
    """

    name = "NeuroModCausal"

    def __init__(self, max_laws: int = 16) -> None:
        self.law_bank = CausalLawBank(max_laws=max_laws)
        self.total_mirages_falsified: int = 0

    @staticmethod
    def _solve_linear(A: List[List[float]], b: List[float]) -> List[float]:
        """Pure-Python Gaussian elimination with partial pivoting for k x k linear systems."""
        k = len(b)
        M = [A[r][:] + [b[r]] for r in range(k)]
        for col in range(k):
            piv = max(range(col, k), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            denom = M[col][col]
            if abs(denom) < 1e-9:
                continue
            for r in range(col + 1, k):
                factor = M[r][col] / denom
                for c in range(col, k + 1):
                    M[r][c] -= factor * M[col][c]
        x = [0.0] * k
        for r in range(k - 1, -1, -1):
            denom = M[r][r]
            if abs(denom) < 1e-9:
                x[r] = 0.0
            else:
                x[r] = (M[r][k] - sum(M[r][c] * x[c] for c in range(r + 1, k))) / denom
        return x

    def _fit_control_variates(
        self,
        obs_data: Sequence[Tuple[Tuple[int, int, int, int], float]],
    ) -> Tuple[List[float], Dict[int, Tuple[Tuple[int, int, int], List[float]]]]:
        """
        For each intervened variable i, fits an exact 3x3 ridge OLS predictor of Y
        from the OTHER three variables X_{-i} on passive observational data.
        During `do(X_i = v)`, X_{-i} are non-descendants of X_i, so subtracting
        w_{-i} . (X_{-i} - mu_{-i}) is strictly unbiased for E[Y | do(X_i=1)] - E[Y | do(X_i=0)]
        while canceling both the hidden confounder U and other active causes!
        """
        n = len(obs_data)
        means_x = [sum(xs[j] for xs, _ in obs_data) / n for j in range(4)]
        mean_y = sum(y for _, y in obs_data) / n
        cv_models: Dict[int, Tuple[Tuple[int, int, int], List[float]]] = {}
        for i in range(4):
            others = tuple(j for j in range(4) if j != i)
            A = [[0.0] * 3 for _ in range(3)]
            b = [0.0] * 3
            for xs, y in obs_data:
                d = [xs[j] - means_x[j] for j in others]
                dy = y - mean_y
                for r in range(3):
                    b[r] += d[r] * dy
                    for c in range(3):
                        A[r][c] += d[r] * d[c]
            for r in range(3):
                A[r][r] += 0.5  # light ridge stabilization
            w = self._solve_linear(A, b)
            cv_models[i] = (others, w)
        return means_x, cv_models

    def _adjusted_y(
        self,
        var_idx: int,
        xs: Tuple[int, int, int, int],
        y: float,
        means_x: Sequence[float],
        cv_models: Dict[int, Tuple[Tuple[int, int, int], List[float]]],
    ) -> float:
        others, w = cv_models[var_idx]
        adj = y
        for idx_o, j in enumerate(others):
            adj -= w[idx_o] * (xs[j] - means_x[j])
        return adj

    def investigate(
        self,
        world: ConfoundedCausalWorld,
        obs_data: Sequence[Tuple[Tuple[int, int, int, int], float]],
        budget: int = 40,
    ) -> ScientificReport:
        obs_contrasts = compute_observational_contrasts(obs_data)
        means_x, cv_models = self._fit_control_variates(obs_data)

        # Store raw interventional observations (xs, y) per variable i for Fisherian ANCOVA
        do_runs: Dict[int, List[Tuple[Tuple[int, int, int, int], float]]] = {i: [] for i in range(4)}

        def run_do(i: int, v: int) -> None:
            xs, y = world.intervene(i, v)
            do_runs[i].append((xs, y))

        def estimate_ace_and_se(i: int) -> Tuple[float, float]:
            """
            Huber-IRLS Fisherian Interventional ANCOVA with Empirical-Bayes covariate prior:
              Fits Y = b0 + ACE_i * X_i + sum_{j!=i} gamma_j * (X_j - mu_j)
              directly on the `do(X_i)` runs with 5 iterations of Huber IRLS so
              rare unobserved-U proxy-flip outliers cannot hijack ACE_i!
            """
            runs = do_runs[i]
            n_r = len(runs)
            if n_r < 2:
                return 0.0, 2.5
            others, prior_w = cv_models[i]
            phis = [
                [
                    1.0,
                    float(xs[i]),
                    xs[others[0]] - means_x[others[0]],
                    xs[others[1]] - means_x[others[1]],
                    xs[others[2]] - means_x[others[2]],
                ]
                for xs, _ in runs
            ]
            ys = [y for _, y in runs]
            weights = [1.0] * n_r
            theta = [0.0] * 5
            lam = 0.30
            delta = 0.75
            for _ in range(5):
                A = [[0.0] * 5 for _ in range(5)]
                b = [0.0] * 5
                for phi, y, wt in zip(phis, ys, weights):
                    for r in range(5):
                        b[r] += wt * phi[r] * y
                        for c in range(5):
                            A[r][c] += wt * phi[r] * phi[c]
                for idx_o in range(3):
                    A[2 + idx_o][2 + idx_o] += lam
                    b[2 + idx_o] += lam * prior_w[idx_o]
                theta = self._solve_linear(A, b)
                # Update Huber weights for next IRLS step
                new_w: List[float] = []
                for phi, y in zip(phis, ys):
                    res = abs(y - sum(theta[k] * phi[k] for k in range(5)))
                    new_w.append(1.0 if res <= delta else (delta / res))
                weights = new_w

            ace = theta[1]
            # Weighted residual variance & SE(ACE_i)
            w_rss = 0.0
            w_sum = 0.0
            for phi, y, wt in zip(phis, ys, weights):
                pred = sum(theta[k] * phi[k] for k in range(5))
                w_rss += wt * (y - pred) ** 2
                w_sum += wt
            dof = max(1.0, w_sum - 3.0)
            sigma2 = w_rss / dof
            se = math.sqrt(max(0.03, 4.0 * sigma2 / max(2.0, w_sum)))
            return ace, max(se, 0.10)

        # Phase 1: Crucial falsification sweep — 2 paired probes (do=1, do=0) per variable
        steps = 0
        for _ in range(4):
            for i in range(4):
                if steps + 2 <= budget:
                    run_do(i, 1)
                    run_do(i, 0)
                    steps += 2

        # Phase 2: Adaptive Outside Self-Critic allocation of remaining budget
        # Prioritize variables near the decision boundary or showing obs-vs-do reversal!
        while steps + 2 <= budget:
            best_var = 0
            best_priority = -1.0
            for i in range(4):
                ace, se = estimate_ace_and_se(i)
                # Distance from the zero/non-zero falsification boundary (0.55)
                boundary_dist = abs(abs(ace) - 0.55)
                # Bonus if observational contrast strongly disagrees with interventional ACE
                disagreement = abs(obs_contrasts[i] - ace)
                n_pairs = max(1, len(do_runs[i]) // 2)
                priority = (se / (boundary_dist + 0.35)) + 0.18 * disagreement / max(1, n_pairs)
                if priority > best_priority:
                    best_priority = priority
                    best_var = i
            run_do(best_var, 1)
            run_do(best_var, 0)
            steps += 2

        aces = [estimate_ace_and_se(i)[0] for i in range(4)]
        ses = [estimate_ace_and_se(i)[1] for i in range(4)]
        signs = tuple(
            _sign_from_effect(aces[i], threshold=0.55) if abs(aces[i]) / max(ses[i], 0.12) >= 1.55 else 0
            for i in range(4)
        )

        # Count falsified observational mirages (sign flip or strong obs corr -> zero ACE)
        mirages = 0
        for i in range(4):
            obs_sgn = _sign_from_effect(obs_contrasts[i], threshold=0.60)
            if obs_sgn != 0 and obs_sgn != signs[i]:
                mirages += 1
        self.total_mirages_falsified += mirages

        # Pick optimal single intervention maximizing E[Y | do(X_i=v)] - E[Y]
        best_action = (0, 1)
        best_gain = -1e9
        for i in range(4):
            # Gain of setting X_i=1 vs baseline (0.5) is +0.5 * ACE_i; setting X_i=0 is -0.5 * ACE_i
            if 0.5 * aces[i] > best_gain:
                best_gain = 0.5 * aces[i]
                best_action = (i, 1)
            if -0.5 * aces[i] > best_gain:
                best_gain = -0.5 * aces[i]
                best_action = (i, 0)

        mean_conf = max(0.1, min(0.99, 1.0 - sum(ses) / (4.0 * 1.5)))
        self.law_bank.commit(
            CausalLawRecord(
                world_id=world.spec.world_id,
                inferred_signs=signs,
                estimated_ace=(aces[0], aces[1], aces[2], aces[3]),
                mirages_falsified=mirages,
                confidence=mean_conf,
            )
        )
        return ScientificReport(
            inferred_signs=signs,
            estimated_ace=(aces[0], aces[1], aces[2], aces[3]),
            best_intervention=best_action,
            mirages_falsified=mirages,
            experiments_run=steps,
        )


class PassiveObservationalAgent(BaseCausalScientist):
    """Baseline 1: Relies purely on passive observational contrasts (fooled by U)."""
    name = "PassiveObservational"

    def investigate(
        self,
        world: ConfoundedCausalWorld,
        obs_data: Sequence[Tuple[Tuple[int, int, int, int], float]],
        budget: int = 40,
    ) -> ScientificReport:
        obs_c = compute_observational_contrasts(obs_data)
        signs = tuple(_sign_from_effect(c, threshold=0.55) for c in obs_c)
        best_action = (0, 1)
        best_gain = -1e9
        for i in range(4):
            if 0.5 * obs_c[i] > best_gain:
                best_gain = 0.5 * obs_c[i]
                best_action = (i, 1)
            if -0.5 * obs_c[i] > best_gain:
                best_gain = -0.5 * obs_c[i]
                best_action = (i, 0)
        return ScientificReport(
            inferred_signs=signs,
            estimated_ace=(obs_c[0], obs_c[1], obs_c[2], obs_c[3]),
            best_intervention=best_action,
            mirages_falsified=0,
            experiments_run=0,
        )


class ConfirmationBiasScientist(BaseCausalScientist):
    """
    Baseline 2: Only tests the single variable with the strongest passive
    observational correlation (confirmation bias), leaving the other 3
    variables to unverified observational estimates!
    """
    name = "ConfirmationBias"

    def investigate(
        self,
        world: ConfoundedCausalWorld,
        obs_data: Sequence[Tuple[Tuple[int, int, int, int], float]],
        budget: int = 40,
    ) -> ScientificReport:
        obs_c = compute_observational_contrasts(obs_data)
        fav = max(range(4), key=lambda i: abs(obs_c[i]))
        y1: List[float] = []
        y0: List[float] = []
        for s in range(budget):
            v = 1 if s % 2 == 0 else 0
            _, y = world.intervene(fav, v)
            if v == 1:
                y1.append(y)
            else:
                y0.append(y)
        est = list(obs_c)
        est[fav] = (sum(y1) / len(y1)) - (sum(y0) / len(y0))
        signs = tuple(_sign_from_effect(e, threshold=0.55) for e in est)
        best_action = (0, 1)
        best_gain = -1e9
        for i in range(4):
            if 0.5 * est[i] > best_gain:
                best_gain = 0.5 * est[i]
                best_action = (i, 1)
            if -0.5 * est[i] > best_gain:
                best_gain = -0.5 * est[i]
                best_action = (i, 0)
        return ScientificReport(
            inferred_signs=signs,
            estimated_ace=(est[0], est[1], est[2], est[3]),
            best_intervention=best_action,
            mirages_falsified=0,
            experiments_run=budget,
        )


class UnbalancedRandomDoAgent(BaseCausalScientist):
    """
    Baseline 3: Executes B uniformly random `do(X_i=v)` interventions without
    paired contrast balancing, control-variate variance reduction, or adaptive
    falsification allocation.
    """
    name = "RandomDoExperimenter"

    def __init__(self, seed: int = 123) -> None:
        self.rng = random.Random(seed)

    def investigate(
        self,
        world: ConfoundedCausalWorld,
        obs_data: Sequence[Tuple[Tuple[int, int, int, int], float]],
        budget: int = 40,
    ) -> ScientificReport:
        obs_c = compute_observational_contrasts(obs_data)
        samples: Dict[Tuple[int, int], List[float]] = {(i, v): [] for i in range(4) for v in (0, 1)}
        for _ in range(budget):
            i = self.rng.randint(0, 3)
            v = self.rng.randint(0, 1)
            _, y = world.intervene(i, v)
            samples[(i, v)].append(y)
        est: List[float] = []
        for i in range(4):
            s1, s0 = samples[(i, 1)], samples[(i, 0)]
            if s1 and s0:
                est.append((sum(s1) / len(s1)) - (sum(s0) / len(s0)))
            else:
                est.append(obs_c[i])
        signs = tuple(_sign_from_effect(e, threshold=0.55) for e in est)
        best_action = (0, 1)
        best_gain = -1e9
        for i in range(4):
            if 0.5 * est[i] > best_gain:
                best_gain = 0.5 * est[i]
                best_action = (i, 1)
            if -0.5 * est[i] > best_gain:
                best_gain = -0.5 * est[i]
                best_action = (i, 0)
        return ScientificReport(
            inferred_signs=signs,
            estimated_ace=(est[0], est[1], est[2], est[3]),
            best_intervention=best_action,
            mirages_falsified=0,
            experiments_run=budget,
        )


# =============================================================================
# 4. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_scientist_on_seed(
    agent: BaseCausalScientist,
    seed: int,
    n_worlds: int = 12,
    budget: int = 40,
) -> Dict[str, float]:
    worlds = generate_causal_worlds(seed=seed, n_worlds=n_worlds)

    sign_matches = 0
    total_vars = 0
    simpson_solved = 0
    spurious_rejected = 0
    optimal_policy_hits = 0
    regret_sum = 0.0

    for w in worlds:
        obs_data = w.sample_observational(n=120)
        rep = agent.investigate(w, obs_data, budget=budget)
        true_sgn = w.true_signs()
        for i in range(4):
            total_vars += 1
            if rep.inferred_signs[i] == true_sgn[i]:
                sign_matches += 1
        if rep.inferred_signs[w.spec.simpson_idx] == true_sgn[w.spec.simpson_idx]:
            simpson_solved += 1
        if rep.inferred_signs[w.spec.spurious_idx] == 0:
            spurious_rejected += 1

        opt_i, opt_v = w.optimal_single_intervention()
        opt_val = w.true_do_expectation(opt_i, opt_v)
        chosen_val = w.true_do_expectation(rep.best_intervention[0], rep.best_intervention[1])
        if chosen_val >= opt_val - 1e-6:
            optimal_policy_hits += 1
        regret_sum += max(0.0, opt_val - chosen_val)

    graph_acc = sign_matches / max(1, total_vars)
    simpson_acc = simpson_solved / max(1, n_worlds)
    spurious_acc = spurious_rejected / max(1, n_worlds)
    policy_acc = optimal_policy_hits / max(1, n_worlds)
    composite = 0.35 * graph_acc + 0.30 * policy_acc + 0.20 * simpson_acc + 0.15 * spurious_acc

    out: Dict[str, float] = {
        "science_score": composite,
        "graph_acc": graph_acc,
        "policy_acc": policy_acc,
        "simpson_acc": simpson_acc,
        "spurious_acc": spurious_acc,
        "mean_regret": regret_sum / max(1, n_worlds),
    }
    if isinstance(agent, NeuroModCausalScientist):
        out["mirages_falsified"] = float(agent.total_mirages_falsified)
        out["laws_retained"] = float(len(agent.law_bank.laws))
        out["laws_pruned"] = float(agent.law_bank.pruned_count)
    return out


def run_causal_science_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModCausal", lambda s: NeuroModCausalScientist(max_laws=16)),
        ("RandomDoExperimenter", lambda s: UnbalancedRandomDoAgent(seed=s + 500)),
        ("ConfirmationBias", lambda s: ConfirmationBiasScientist()),
        ("PassiveObservational", lambda s: PassiveObservationalAgent()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_scientist_on_seed(fac(s), seed=s, n_worlds=12, budget=40))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModCausal"]
    best_base = max(
        summary["RandomDoExperimenter"]["science_score"],
        summary["ConfirmationBias"]["science_score"],
        summary["PassiveObservational"]["science_score"],
    )
    passed = (
        nm["science_score"] >= 0.88
        and nm["science_score"] > best_base + 0.20
        and nm["simpson_acc"] >= 0.88
        and nm["spurious_acc"] >= 0.85
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 5. UNIT TESTS
# =============================================================================

class TestCausalScience(unittest.TestCase):
    def test_active_falsification_breaks_simpsons_paradox_and_confounders(self) -> None:
        rep = run_causal_science_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertGreater(s["NeuroModCausal"]["science_score"], 0.88)
        self.assertGreater(s["NeuroModCausal"]["simpson_acc"], 0.88)
        self.assertLess(s["PassiveObservational"]["simpson_acc"], 0.15)
        self.assertLess(s["PassiveObservational"]["spurious_acc"], 0.15)

    def test_strict_o1_causal_law_bank_apoptosis(self) -> None:
        bank = CausalLawBank(max_laws=5)
        for i in range(25):
            bank.commit(
                CausalLawRecord(
                    world_id=i,
                    inferred_signs=(1, 0, -1, 0),
                    estimated_ace=(1.5, 0.0, -1.1, 0.0),
                    mirages_falsified=2,
                    confidence=0.80 + 0.005 * (i % 10),
                )
            )
        self.assertLessEqual(len(bank.laws), 5)
        self.assertEqual(bank.pruned_count, 20)


if __name__ == "__main__":
    report = run_causal_science_benchmark()
    print("=== NeuroMod v6.0.0 — Rung 37: Active Causal Experimentation & Falsification (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "mirages_falsified" in m:
            extra = (
                f" | MiragesFalsified={m['mirages_falsified']:.1f}"
                f" | Laws={m['laws_retained']:.1f} (pruned {m['laws_pruned']:.1f})"
            )
        print(
            f"{name:22s} | Score={m['science_score']:.3f} | GraphAcc={m['graph_acc']:.1%} "
            f"| PolicyAcc={m['policy_acc']:.1%} | Simpson={m['simpson_acc']:.1%} "
            f"| SpuriousRej={m['spurious_acc']:.1%} | Regret={m['mean_regret']:.3f}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
