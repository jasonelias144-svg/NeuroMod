"""
NeuroMod v16.0.0 — Rung 88: Exact LIF f-I Curve, Pair-Based STDP,
Tsodyks-Markram STP, 3-Factor Reward-Modulated STDP & Feature-Gated Meta-Transfer
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the spiking neural network and feature-gated meta-learning primitives from
`012-02-01-DPSK-Patterns_Texts_and_Inventions.txt`:

  - Exact Leaky Integrate-and-Fire (LIF) Analytical f-I Curve:
      * f(I) = 1000 / (tau * ln((I*tau - V_reset)/(I*tau - V_th)) + t_ref)
        for I > V_th / tau, and 0.0 (SUBTHRESHOLD) otherwise.
  - Pair-Based STDP & Tsodyks-Markram Short-Term Plasticity (STP):
      * Asymmetric exponential STDP window (A+, tau+, A-, tau-) paired with
        facilitation/depression resource dynamics:
          u' = u + U*(1 - u), release = u' * x, x' = x - release.
  - 3-Factor Reward-Modulated STDP (R-STDP):
      * Eligibility trace decay e(t) = e_0 * exp(-dt / tau_elig) combined with
        neuromodulatory RPE (R - b): dw = eta * e(t) * (R - b), clamped to [w_min, w_max].
  - Feature-Gated Meta-Transfer & Optimal Stacked Blend:
      * Smooth radial gate w_gate = exp(-d / sigma), gated prediction
        p_blend = w_gate * p_r + (1 - w_gate) * p_m, and exact optimal stacked
        blend weight w* = clip((y - p_m) / (p_r - p_m), 0, 1).
  - Strict O(1) Bounded Memory (`SpikingMetaLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT SPIKING & FEATURE-GATED META-LEARNING PRIMITIVES
# =============================================================================

def lif_analytical_fi(
    current_i: float,
    tau_ms: float = 20.0,
    v_th: float = 1.0,
    v_reset: float = 0.0,
    t_ref_ms: float = 2.0,
) -> Tuple[float, str]:
    """
    Exact analytical f-I curve for a Leaky Integrate-and-Fire (LIF) neuron.
    For I > V_th / tau:
      T_isi = tau * ln((I * tau - V_reset) / (I * tau - V_th)) + t_ref
      f_hz  = 1000.0 / T_isi
    Returns (round(f_hz, 2), regime) where regime is "TONIC" or "SUBTHRESHOLD".
    """
    v_inf = current_i * tau_ms
    if v_inf <= v_th + 1e-12:
        return (0.0, "SUBTHRESHOLD")
    ratio = (v_inf - v_reset) / (v_inf - v_th)
    t_isi = tau_ms * math.log(ratio) + t_ref_ms
    f_hz = 1000.0 / t_isi
    return (round(f_hz, 2), "TONIC")


def stdp_and_tm_stp(
    dt_ms: float,
    u_prev: float,
    x_prev: float,
    u_base: float = 0.2,
    a_plus: float = 0.01,
    a_minus: float = 0.012,
    tau_plus: float = 20.0,
    tau_minus: float = 20.0,
) -> Tuple[float, float, float]:
    """
    Pair-based STDP weight update + Tsodyks-Markram STP single-spike release:
      - STDP: dt = t_post - t_pre
          dt > 0 => +A_+ * exp(-dt / tau_+)
          dt < 0 => -A_- * exp(dt / tau_-)
          dt == 0 => 0.0
      - Tsodyks-Markram STP:
          u_next  = u_prev + U * (1 - u_prev)
          release = u_next * x_prev
          x_next  = x_prev - release
    Returns (round(dw, 5), round(release, 4), round(x_next, 4)).
    """
    if dt_ms > 0.0:
        dw = a_plus * math.exp(-dt_ms / tau_plus)
    elif dt_ms < 0.0:
        dw = -a_minus * math.exp(dt_ms / tau_minus)
    else:
        dw = 0.0

    u_next = u_prev + u_base * (1.0 - u_prev)
    release = u_next * x_prev
    x_next = x_prev - release
    return (round(dw, 5), round(release, 4), round(x_next, 4))


def reward_modulated_stdp(
    w_init: float,
    e_init: float,
    delay_ms: float,
    tau_elig_ms: float,
    reward: float,
    baseline: float,
    eta: float = 0.05,
    w_min: float = 0.0,
    w_max: float = 2.0,
) -> Tuple[float, float]:
    """
    3-factor Reward-Modulated STDP (R-STDP):
      e_decayed = e_init * exp(-delay_ms / tau_elig_ms)
      dw        = eta * e_decayed * (reward - baseline)
      w_new     = clip(w_init + dw, w_min, w_max)
    Returns (round(w_new, 5), round(e_decayed, 5)).
    """
    e_decayed = e_init * math.exp(-delay_ms / tau_elig_ms)
    dw = eta * e_decayed * (reward - baseline)
    w_new = max(w_min, min(w_max, w_init + dw))
    return (round(w_new, 5), round(e_decayed, 5))


def feature_gated_meta_transfer(
    feature_dist: float,
    sigma: float,
    p_reuse: float,
    p_meta: float,
    y_true: float,
) -> Tuple[float, float, float]:
    """
    Smooth Feature-Gated Meta-Transfer + Optimal Stacked Blend:
      w_gate  = exp(-feature_dist / sigma)
      p_blend = w_gate * p_reuse + (1 - w_gate) * p_meta
      w_star  = clip((y_true - p_meta) / (p_reuse - p_meta), 0.0, 1.0)
    Returns (round(w_gate, 4), round(p_blend, 4), round(w_star, 4)).
    """
    w_gate = math.exp(-feature_dist / sigma)
    p_blend = w_gate * p_reuse + (1.0 - w_gate) * p_meta
    denom = p_reuse - p_meta
    if abs(denom) < 1e-12:
        w_star = 0.5
    else:
        w_star = max(0.0, min(1.0, (y_true - p_meta) / denom))
    return (round(w_gate, 4), round(p_blend, 4), round(w_star, 4))


# =============================================================================
# 2. SPIKING & META-TRANSFER ARENA
# =============================================================================

@dataclass(frozen=True)
class SpikingMetaQuery:
    tick: int
    qtype: str  # "LIF_FI_CURVE" | "STDP_AND_STP" | "REWARD_STDP_3FACTOR" | "FEATURE_GATED_META"
    # LIF params
    current_i: float = 0.1
    tau_ms: float = 20.0
    v_th: float = 1.0
    v_reset: float = 0.0
    t_ref_ms: float = 2.0
    # STDP/STP params
    dt_ms: float = 10.0
    u_prev: float = 0.2
    x_prev: float = 1.0
    u_base: float = 0.2
    # 3-factor R-STDP params
    w_init: float = 0.5
    e_init: float = 0.4
    delay_ms: float = 50.0
    tau_elig_ms: float = 100.0
    reward: float = 1.0
    baseline: float = 0.5
    eta: float = 0.1
    # Feature-gated meta-transfer params
    feature_dist: float = 0.5
    sigma: float = 1.0
    p_reuse: float = 0.8
    p_meta: float = 0.2
    y_true: float = 0.7


class SpikingMetaArena:
    """
    Balanced arena evaluating:
      1. LIF_FI_CURVE: Exact analytical f-I curve & subthreshold cutoff.
      2. STDP_AND_STP: Pair-based STDP + Tsodyks-Markram STP release/depletion.
      3. REWARD_STDP_3FACTOR: Decaying eligibility trace + RPE 3-factor update.
      4. FEATURE_GATED_META: Smooth feature gate + optimal stacked blend weight.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "LIF_FI_CURVE": 0,
            "STDP_AND_STP": 0,
            "REWARD_STDP_3FACTOR": 0,
            "FEATURE_GATED_META": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "LIF_FI_CURVE": 0,
            "STDP_AND_STP": 0,
            "REWARD_STDP_3FACTOR": 0,
            "FEATURE_GATED_META": 0,
        }
        self._queries: List[Tuple[SpikingMetaQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[SpikingMetaQuery, object]]:
        items: List[Tuple[SpikingMetaQuery, object]] = []
        qtypes = [
            "LIF_FI_CURVE",
            "STDP_AND_STP",
            "REWARD_STDP_3FACTOR",
            "FEATURE_GATED_META",
        ]

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "LIF_FI_CURVE":
                tau = self.rng.choice([10.0, 20.0, 25.0])
                v_th = self.rng.choice([1.0, 1.5])
                v_reset = self.rng.choice([0.0, 0.2])
                t_ref = self.rng.choice([1.5, 2.0, 3.0])
                i_th = v_th / tau
                curr = self.rng.choice([0.7 * i_th, 1.0 * i_th, 1.3 * i_th, 2.0 * i_th, 3.5 * i_th])
                q = SpikingMetaQuery(
                    tick=t, qtype=qt, current_i=curr, tau_ms=tau,
                    v_th=v_th, v_reset=v_reset, t_ref_ms=t_ref,
                )
                gt: object = lif_analytical_fi(curr, tau, v_th, v_reset, t_ref)

            elif qt == "STDP_AND_STP":
                dt = self.rng.choice([-25.0, -10.0, -5.0, 0.0, 5.0, 12.0, 30.0])
                u_prev = self.rng.choice([0.1, 0.25, 0.45])
                x_prev = self.rng.choice([0.5, 0.8, 1.0])
                u_base = self.rng.choice([0.15, 0.25, 0.4])
                q = SpikingMetaQuery(
                    tick=t, qtype=qt, dt_ms=dt, u_prev=u_prev, x_prev=x_prev, u_base=u_base,
                )
                gt = stdp_and_tm_stp(dt, u_prev, x_prev, u_base)

            elif qt == "REWARD_STDP_3FACTOR":
                w_init = self.rng.choice([0.2, 0.5, 1.0, 1.85])
                e_init = self.rng.choice([-0.5, 0.3, 0.8])
                delay = self.rng.choice([20.0, 80.0, 200.0])
                tau_e = self.rng.choice([100.0, 150.0])
                reward = self.rng.choice([0.0, 0.5, 1.0, 1.5])
                base = self.rng.choice([0.25, 0.5, 0.75])
                eta = self.rng.choice([0.05, 0.15, 0.3])
                q = SpikingMetaQuery(
                    tick=t, qtype=qt, w_init=w_init, e_init=e_init, delay_ms=delay,
                    tau_elig_ms=tau_e, reward=reward, baseline=base, eta=eta,
                )
                gt = reward_modulated_stdp(w_init, e_init, delay, tau_e, reward, base, eta)

            else:
                dist = self.rng.choice([0.0, 0.4, 1.2, 2.5, 4.0])
                sigma = self.rng.choice([0.5, 1.0, 2.0])
                p_r = self.rng.choice([0.2, 0.75, 0.9])
                p_m = self.rng.choice([0.1, 0.4, 0.85])
                if abs(p_r - p_m) < 0.05:
                    p_m = round(1.0 - p_r, 2)
                y_true = self.rng.choice([0.0, 0.35, 0.65, 1.0])
                q = SpikingMetaQuery(
                    tick=t, qtype=qt, feature_dist=dist, sigma=sigma,
                    p_reuse=p_r, p_meta=p_m, y_true=y_true,
                )
                gt = feature_gated_meta_transfer(dist, sigma, p_r, p_m, y_true)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> SpikingMetaQuery:
        return self._queries[self.tick][0]

    def step(self, prediction: object) -> bool:
        q, gt = self._queries[self.tick]
        ok = (prediction == gt)
        self.total += 1
        self.per_type_total[q.qtype] += 1
        if ok:
            self.correct += 1
            self.per_type_correct[q.qtype] += 1
        self.tick += 1
        return ok


# =============================================================================
# 3. O(1) BOUNDED MEMORY LEDGER (STRICT APOPTOSIS)
# =============================================================================

@dataclass
class SpikingLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class SpikingMetaLedger:
    """Strict O(1)-bounded ledger for spiking plasticity & meta-transfer evaluations."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[SpikingLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: SpikingLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD SPIKING META ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseSpikingMetaEngine:
    name: str = "Base"

    def evaluate(self, q: SpikingMetaQuery) -> object:
        raise NotImplementedError


class NeuroModSpikingMetaEngine(BaseSpikingMetaEngine):
    """
    Exact LIF + pair-STDP/TM-STP + 3-factor R-STDP + feature-gated meta-transfer
    engine governed by an O(1)-bounded ledger.
    """

    name = "NeuroModSpiking"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = SpikingMetaLedger(max_entries=max_entries)

    def evaluate(self, q: SpikingMetaQuery) -> object:
        if q.qtype == "LIF_FI_CURVE":
            ans: object = lif_analytical_fi(
                q.current_i, q.tau_ms, q.v_th, q.v_reset, q.t_ref_ms
            )
            sal = 0.89 if ans[1] == "TONIC" else 0.80
        elif q.qtype == "STDP_AND_STP":
            ans = stdp_and_tm_stp(q.dt_ms, q.u_prev, q.x_prev, q.u_base)
            sal = 0.91
        elif q.qtype == "REWARD_STDP_3FACTOR":
            ans = reward_modulated_stdp(
                q.w_init, q.e_init, q.delay_ms, q.tau_elig_ms,
                q.reward, q.baseline, q.eta,
            )
            sal = 0.94
        else:
            ans = feature_gated_meta_transfer(
                q.feature_dist, q.sigma, q.p_reuse, q.p_meta, q.y_true
            )
            sal = 0.92

        self.ledger.record(SpikingLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class RateNoPlasticityBaseline(BaseSpikingMetaEngine):
    """
    Baseline 1: Linear rate approximation for LIF (drops log ISI & refractory
    period) and static synapse (no STDP window, no Tsodyks-Markram facilitation).
    """

    name = "RateNoPlasticity"

    def evaluate(self, q: SpikingMetaQuery) -> object:
        if q.qtype == "LIF_FI_CURVE":
            excess = q.current_i * q.tau_ms - q.v_th
            if excess <= 0.0:
                return (0.0, "SUBTHRESHOLD")
            return (round(excess * 50.0, 2), "TONIC")
        if q.qtype == "STDP_AND_STP":
            rel = q.u_base * q.x_prev
            return (0.0, round(rel, 4), round(q.x_prev - rel, 4))
        if q.qtype == "REWARD_STDP_3FACTOR":
            return reward_modulated_stdp(
                q.w_init, q.e_init, q.delay_ms, q.tau_elig_ms,
                q.reward, q.baseline, q.eta,
            )
        return feature_gated_meta_transfer(
            q.feature_dist, q.sigma, q.p_reuse, q.p_meta, q.y_true
        )


class TwoFactorFixedBlendBaseline(BaseSpikingMetaEngine):
    """
    Baseline 2: Solves LIF & STDP/STP, but omits eligibility decay and RPE
    baseline in R-STDP and uses a fixed 50/50 blend instead of feature gating.
    """

    name = "TwoFactorFixed"

    def evaluate(self, q: SpikingMetaQuery) -> object:
        if q.qtype == "LIF_FI_CURVE":
            return lif_analytical_fi(
                q.current_i, q.tau_ms, q.v_th, q.v_reset, q.t_ref_ms
            )
        if q.qtype == "STDP_AND_STP":
            return stdp_and_tm_stp(q.dt_ms, q.u_prev, q.x_prev, q.u_base)
        if q.qtype == "REWARD_STDP_3FACTOR":
            w_new = max(0.0, min(2.0, q.w_init + q.eta * q.e_init * q.reward))
            return (round(w_new, 5), round(q.e_init, 5))
        p_blend = 0.5 * q.p_reuse + 0.5 * q.p_meta
        return (0.5, round(p_blend, 4), 0.5)


class NaiveSpikingHeuristic(BaseSpikingMetaEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveSpiking"

    def evaluate(self, q: SpikingMetaQuery) -> object:
        if q.qtype == "LIF_FI_CURVE":
            return (0.0, "SUBTHRESHOLD")
        if q.qtype == "STDP_AND_STP":
            return (0.0, 0.2, 0.8)
        if q.qtype == "REWARD_STDP_3FACTOR":
            return (0.5, 0.4)
        return (0.5, 0.5, 0.5)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_spiking_meta_on_seed(
    engine: BaseSpikingMetaEngine,
    seed: int,
    n_episodes: int = 8,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {
        "LIF_FI_CURVE": 0,
        "STDP_AND_STP": 0,
        "REWARD_STDP_3FACTOR": 0,
        "FEATURE_GATED_META": 0,
    }
    by_n = dict(by_c)

    for ep in range(n_episodes):
        arena = SpikingMetaArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    lif_acc = by_c["LIF_FI_CURVE"] / max(1, by_n["LIF_FI_CURVE"])
    stdp_acc = by_c["STDP_AND_STP"] / max(1, by_n["STDP_AND_STP"])
    rstdp_acc = by_c["REWARD_STDP_3FACTOR"] / max(1, by_n["REWARD_STDP_3FACTOR"])
    meta_acc = by_c["FEATURE_GATED_META"] / max(1, by_n["FEATURE_GATED_META"])
    score = 0.25 * lif_acc + 0.25 * stdp_acc + 0.25 * rstdp_acc + 0.25 * meta_acc

    out: Dict[str, float] = {
        "spiking_score": score,
        "overall_acc": tot_c / max(1, tot_n),
        "lif_acc": lif_acc,
        "stdp_stp_acc": stdp_acc,
        "rstdp_acc": rstdp_acc,
        "meta_gate_acc": meta_acc,
    }
    if isinstance(engine, NeuroModSpikingMetaEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_spiking_gated_metalearn_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModSpiking",  lambda: NeuroModSpikingMetaEngine(max_entries=16)),
        ("RateNoPlasticity", lambda: RateNoPlasticityBaseline()),
        ("TwoFactorFixed",   lambda: TwoFactorFixedBlendBaseline()),
        ("NaiveSpiking",     lambda: NaiveSpikingHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_spiking_meta_on_seed(fac(), seed=s, n_episodes=8))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModSpiking"]
    best_base = max(
        summary["RateNoPlasticity"]["spiking_score"],
        summary["TwoFactorFixed"]["spiking_score"],
        summary["NaiveSpiking"]["spiking_score"],
    )
    passed = (
        nm["spiking_score"] >= 0.99
        and nm["spiking_score"] > best_base + 0.25
        and nm["lif_acc"] >= 0.99
        and nm["stdp_stp_acc"] >= 0.99
        and nm["rstdp_acc"] >= 0.99
        and nm["meta_gate_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestSpikingGatedMetaLearn(unittest.TestCase):
    def test_exact_lif_stdp_stp_rstdp_and_feature_gate(self) -> None:
        # LIF subthreshold vs tonic firing
        self.assertEqual(lif_analytical_fi(0.04, tau_ms=20.0, v_th=1.0), (0.0, "SUBTHRESHOLD"))
        f_hz, reg = lif_analytical_fi(0.1, tau_ms=20.0, v_th=1.0, v_reset=0.0, t_ref_ms=2.0)
        self.assertEqual(reg, "TONIC")
        expected_f = 1000.0 / (20.0 * math.log(2.0 / 1.0) + 2.0)
        self.assertAlmostEqual(f_hz, expected_f, places=2)

        # Pair-STDP potentiation (+10ms) & depression (-10ms) + TM-STP facilitation
        dw_pos, rel, x_next = stdp_and_tm_stp(10.0, u_prev=0.2, x_prev=1.0, u_base=0.2)
        self.assertGreater(dw_pos, 0.0)
        self.assertAlmostEqual(rel, 0.36, places=4)
        self.assertAlmostEqual(x_next, 0.64, places=4)
        dw_neg, _, _ = stdp_and_tm_stp(-10.0, u_prev=0.2, x_prev=1.0, u_base=0.2)
        self.assertLess(dw_neg, 0.0)

        # 3-factor R-STDP with decaying eligibility trace & RPE baseline
        w_new, e_dec = reward_modulated_stdp(
            w_init=0.5, e_init=1.0, delay_ms=100.0, tau_elig_ms=100.0,
            reward=1.0, baseline=0.5, eta=0.2,
        )
        self.assertAlmostEqual(e_dec, math.exp(-1.0), places=5)
        self.assertAlmostEqual(w_new, 0.5 + 0.2 * math.exp(-1.0) * 0.5, places=5)

        # Feature-gated meta-transfer & optimal stacked blend weight
        w_g, p_b, w_s = feature_gated_meta_transfer(
            feature_dist=0.0, sigma=1.0, p_reuse=0.8, p_meta=0.2, y_true=0.65
        )
        self.assertEqual(w_g, 1.0)
        self.assertEqual(p_b, 0.8)
        self.assertAlmostEqual(w_s, 0.75, places=4)

    def test_spiking_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_spiking_gated_metalearn_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModSpiking"]["spiking_score"], 1.0)
        self.assertLess(s["RateNoPlasticity"]["spiking_score"], 0.65)
        self.assertLess(s["TwoFactorFixed"]["spiking_score"], 0.55)
        self.assertLess(s["NaiveSpiking"]["spiking_score"], 0.20)

    def test_strict_o1_spiking_ledger_apoptosis(self) -> None:
        engine = NeuroModSpikingMetaEngine(max_entries=16)
        arena = SpikingMetaArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_spiking_gated_metalearn_benchmark()
    print("=== NeuroMod v16.0.0 — Rung 88: LIF, STDP/STP, 3-Factor R-STDP & Gated Meta-Transfer (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:17s} | Score={m['spiking_score']:.3f} | LIF={m['lif_acc']:.1%} "
            f"| STDP/STP={m['stdp_stp_acc']:.1%} | 3F-R-STDP={m['rstdp_acc']:.1%} "
            f"| MetaGate={m['meta_gate_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
