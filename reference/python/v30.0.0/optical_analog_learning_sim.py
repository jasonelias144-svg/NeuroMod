"""
NeuroMod v15.0.0 — Rung 85: Home-Kit Electronics & Optical-Analog Learning
Ladder (Flash ADC, Window-Comparator XOR, Hamming Memory & Analog TD(0))
================================================================================

Zero-dependency Python 3 simulation and benchmark directly operationalizing
the 32-build home-kit electronics & analog-learning ladder from
`012-01-00-DPSK-Patterns_Texts_and_Inventions.txt`:

  - 3-Bit Flash ADC Thermometer-to-Binary Encoder (Builds 1–8):
      * 7 uniform resistor-ladder thresholds V_th,k = k * V_ref / 8 (k = 1..7),
        comparator bits C_k = 1[V_in >= V_th,k], and exact Boolean encoder:
          MSB = C4
          B1  = (C2 ^ C4) | C6
          LSB = (C1 ^ C2) | (C3 ^ C4) | (C5 ^ C6) | C7
  - Window Comparator Non-Linear XOR Classifier (Builds 9–16):
      * Single linear projection s = w1*x1 + w2*x2 + b gated by dual thresholds
        (L, U) with L < U: y = Theta(s - L) ^ Theta(s - U) = 1[L <= s < U],
        solving non-linearly separable XOR in one analog stage.
  - 4-Bit Hamming Nearest-Neighbor Associative Memory (Builds 17–24):
      * Exact bitwise XOR popcount d_H(x, p) = sum_i (x_i ^ p_i) retrieving the
        unique closest stored antipodal prototype (d_min = 4, 1-bit error
        correcting; returns -1 on an exact minimum-distance tie).
  - Analog TD(0) Temporal Credit Assignment (Builds 25–32):
      * Two-step chain A -> B -> reward r over E episodes with learning rate
        alpha and discount gamma:
          delta_A = 0 + gamma * V(B) - V(A);  V(A) <- V(A) + alpha * delta_A
          delta_B = r - V(B);                 V(B) <- V(B) + alpha * delta_B
        propagating delayed reward backward from B to A without backpropagation.
  - Strict O(1) Bounded Memory (`AnalogLearningLedger`, max_entries=16).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import random
import unittest
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


# =============================================================================
# 1. EXACT FLASH ADC, WINDOW XOR, HAMMING MEMORY & ANALOG TD(0) PRIMITIVES
# =============================================================================

def flash_adc_3bit(v_in: float, v_ref: float = 9.0) -> int:
    """
    Exact 3-bit Flash ADC using 7 comparators at V_th,k = k * V_ref / 8
    and thermometer-to-binary logic:
      MSB = C4
      B1  = (C2 ^ C4) | C6
      LSB = (C1 ^ C2) | (C3 ^ C4) | (C5 ^ C6) | C7
    """
    c = [1 if v_in >= (k * v_ref / 8.0) - 1e-12 else 0 for k in range(1, 8)]
    c1, c2, c3, c4, c5, c6, c7 = c
    msb = c4
    b1 = (c2 ^ c4) | c6
    lsb = (c1 ^ c2) | (c3 ^ c4) | (c5 ^ c6) | c7
    return (msb << 2) | (b1 << 1) | lsb


def window_comparator_classify(
    x1: float,
    x2: float,
    w1: float,
    w2: float,
    bias: float,
    low_th: float,
    high_th: float,
) -> int:
    """
    Non-linear window comparator:
      s = w1 * x1 + w2 * x2 + bias
      y = 1[s >= low_th] ^ 1[s >= high_th]
    """
    s = w1 * x1 + w2 * x2 + bias
    above_low = 1 if s >= low_th - 1e-12 else 0
    above_high = 1 if s >= high_th - 1e-12 else 0
    return above_low ^ above_high


def hamming_distance_4bit(a: int, b: int) -> int:
    """Exact 4-bit Hamming distance d_H(a, b) = popcount(a ^ b)."""
    diff = (a ^ b) & 0xF
    return ((diff >> 0) & 1) + ((diff >> 1) & 1) + ((diff >> 2) & 1) + ((diff >> 3) & 1)


def hamming_nearest_prototype(probe: int, prototypes: Sequence[int]) -> int:
    """
    Returns index of unique minimum Hamming-distance prototype in `prototypes`,
    or -1 if two or more prototypes tie for minimum distance.
    """
    best_dist = 99
    best_idx = -1
    tied = False
    for idx, proto in enumerate(prototypes):
        d = hamming_distance_4bit(probe, proto)
        if d < best_dist:
            best_dist = d
            best_idx = idx
            tied = False
        elif d == best_dist:
            tied = True
    return -1 if tied else best_idx


def analog_td0_chain(
    reward: float,
    alpha: float,
    gamma: float,
    episodes: int,
) -> Tuple[float, float]:
    """
    Exact TD(0) temporal credit assignment on A -> B -> terminal(reward):
      Each episode:
        V(A) <- V(A) + alpha * (gamma * V(B) - V(A))
        V(B) <- V(B) + alpha * (reward - V(B))
    Returns (round(V(A), 4), round(V(B), 4)).
    """
    v_a = 0.0
    v_b = 0.0
    for _ in range(episodes):
        delta_a = gamma * v_b - v_a
        v_a = v_a + alpha * delta_a
        delta_b = reward - v_b
        v_b = v_b + alpha * delta_b
    return (round(v_a, 4), round(v_b, 4))


# =============================================================================
# 2. OPTICAL-ANALOG LEARNING ARENA
# =============================================================================

@dataclass(frozen=True)
class AnalogQuery:
    tick: int
    qtype: str  # "FLASH_ADC" | "WINDOW_XOR" | "HAMMING_ASSOC" | "ANALOG_TD0"
    v_in: float = 0.0
    v_ref: float = 9.0
    x1: float = 0.0
    x2: float = 0.0
    w1: float = 1.0
    w2: float = 1.0
    bias: float = 0.0
    low_th: float = 0.5
    high_th: float = 1.5
    probe: int = 0
    prototypes: Tuple[int, ...] = ()
    reward: float = 1.0
    alpha: float = 0.3
    gamma: float = 0.9
    episodes: int = 5


class OpticalAnalogLearningArena:
    """
    Balanced arena testing:
      1. FLASH_ADC: 3-bit thermometer-to-binary flash quantization across 0..7.
      2. WINDOW_XOR: dual-threshold window comparator solving non-linear XOR.
      3. HAMMING_ASSOC: 4-bit Hamming nearest-neighbor recall + tie detection.
      4. ANALOG_TD0: backward temporal credit assignment A <- B <- r over episodes.
    """

    def __init__(self, seed: int = 7, n_queries: int = 64) -> None:
        self.rng = random.Random(seed)
        self.n_queries = n_queries
        self.tick = 0
        self.correct = 0
        self.total = 0
        self.per_type_correct: Dict[str, int] = {
            "FLASH_ADC": 0,
            "WINDOW_XOR": 0,
            "HAMMING_ASSOC": 0,
            "ANALOG_TD0": 0,
        }
        self.per_type_total: Dict[str, int] = {
            "FLASH_ADC": 0,
            "WINDOW_XOR": 0,
            "HAMMING_ASSOC": 0,
            "ANALOG_TD0": 0,
        }
        self._queries: List[Tuple[AnalogQuery, object]] = self._build_queries()

    def _build_queries(self) -> List[Tuple[AnalogQuery, object]]:
        items: List[Tuple[AnalogQuery, object]] = []
        qtypes = ["FLASH_ADC", "WINDOW_XOR", "HAMMING_ASSOC", "ANALOG_TD0"]
        # Antipodal 4-bit prototype pairs (d_H = 4 => unique 1-bit error correction)
        antipodal_banks = (
            (0b0000, 0b1111),
            (0b0101, 0b1010),
            (0b0011, 0b1100),
            (0b0110, 0b1001),
        )

        for t in range(self.n_queries):
            qt = qtypes[t % 4]

            if qt == "FLASH_ADC":
                v_ref = self.rng.choice([5.0, 8.0, 9.0])
                v_in = round(self.rng.uniform(0.0, v_ref), 3)
                q = AnalogQuery(tick=t, qtype=qt, v_in=v_in, v_ref=v_ref)
                gt: object = flash_adc_3bit(v_in, v_ref)

            elif qt == "WINDOW_XOR":
                x1 = float(self.rng.choice([0, 1]))
                x2 = float(self.rng.choice([0, 1]))
                scale = self.rng.choice([1.0, 2.0])
                q = AnalogQuery(
                    tick=t,
                    qtype=qt,
                    x1=x1,
                    x2=x2,
                    w1=scale,
                    w2=scale,
                    bias=0.0,
                    low_th=0.5 * scale,
                    high_th=1.5 * scale,
                )
                gt = window_comparator_classify(x1, x2, scale, scale, 0.0, 0.5 * scale, 1.5 * scale)

            elif qt == "HAMMING_ASSOC":
                bank = self.rng.choice(antipodal_banks)
                case = self.rng.choice(["EXACT", "FLIP_1", "FLIP_1_B", "TIE"])
                if case == "EXACT":
                    probe = self.rng.choice(bank)
                elif case in ("FLIP_1", "FLIP_1_B"):
                    base = self.rng.choice(bank)
                    bit = 1 << self.rng.choice([0, 1, 2, 3])
                    probe = base ^ bit
                else:
                    # Flip 2 distinct bits of bank[0] => d_H = 2 from both antipodal codewords => tie (-1)
                    b1, b2 = self.rng.sample([0, 1, 2, 3], 2)
                    probe = bank[0] ^ (1 << b1) ^ (1 << b2)
                q = AnalogQuery(tick=t, qtype=qt, probe=probe, prototypes=bank)
                gt = hamming_nearest_prototype(probe, bank)

            else:
                reward = self.rng.choice([1.0, 2.0, 5.0])
                alpha = self.rng.choice([0.2, 0.3, 0.5])
                gamma = self.rng.choice([0.8, 0.9, 0.95])
                episodes = self.rng.choice([3, 5, 8, 12])
                q = AnalogQuery(
                    tick=t,
                    qtype=qt,
                    reward=reward,
                    alpha=alpha,
                    gamma=gamma,
                    episodes=episodes,
                )
                gt = analog_td0_chain(reward, alpha, gamma, episodes)

            items.append((q, gt))
        return items

    @property
    def done(self) -> bool:
        return self.tick >= self.n_queries

    def get_query(self) -> AnalogQuery:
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
class AnalogLedgerEntry:
    tick: int
    qtype: str
    verdict: str
    salience: float


class AnalogLearningLedger:
    """Strict O(1)-bounded ledger for home-kit electronics & analog learning."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max_entries
        self.entries: List[AnalogLedgerEntry] = []
        self.pruned_count: int = 0

    def record(self, entry: AnalogLedgerEntry) -> None:
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.sort(key=lambda e: (e.salience, e.tick))
            self.entries.pop(0)
            self.pruned_count += 1


# =============================================================================
# 4. NEUROMOD ANALOG ENGINE VS. THREE COLLAPSED BASELINES
# =============================================================================

class BaseAnalogEngine:
    name: str = "Base"

    def evaluate(self, q: AnalogQuery) -> object:
        raise NotImplementedError


class NeuroModAnalogEngine(BaseAnalogEngine):
    """
    Exact home-kit electronics & analog-learning engine combining 3-bit Flash
    ADC quantization, dual-threshold window XOR classification, 4-bit Hamming
    associative recall, and TD(0) credit assignment under an O(1)-bounded ledger.
    """

    name = "NeuroModAnalog"

    def __init__(self, max_entries: int = 16) -> None:
        self.ledger = AnalogLearningLedger(max_entries=max_entries)

    def evaluate(self, q: AnalogQuery) -> object:
        if q.qtype == "FLASH_ADC":
            ans: object = flash_adc_3bit(q.v_in, q.v_ref)
            sal = 0.88 if int(ans) in (0, 7) else 0.81
        elif q.qtype == "WINDOW_XOR":
            ans = window_comparator_classify(q.x1, q.x2, q.w1, q.w2, q.bias, q.low_th, q.high_th)
            sal = 0.90 if ans == 1 else 0.82
        elif q.qtype == "HAMMING_ASSOC":
            ans = hamming_nearest_prototype(q.probe, q.prototypes)
            sal = 0.94 if ans == -1 else 0.84
        else:
            ans = analog_td0_chain(q.reward, q.alpha, q.gamma, q.episodes)
            sal = 0.92

        self.ledger.record(AnalogLedgerEntry(q.tick, q.qtype, str(ans), sal))
        return ans


class SingleThresholdLinearBaseline(BaseAnalogEngine):
    """
    Baseline 1: Uses a single 1-bit midpoint comparator for ADC (returns 0 or 4)
    and a single linear threshold s >= low_th for XOR (cannot separate (1, 1)).
    """

    name = "SingleThreshold"

    def evaluate(self, q: AnalogQuery) -> object:
        if q.qtype == "FLASH_ADC":
            return 4 if q.v_in >= 0.5 * q.v_ref else 0
        if q.qtype == "WINDOW_XOR":
            s = q.w1 * q.x1 + q.w2 * q.x2 + q.bias
            return 1 if s >= q.low_th - 1e-12 else 0
        if q.qtype == "HAMMING_ASSOC":
            return hamming_nearest_prototype(q.probe, q.prototypes)
        return analog_td0_chain(q.reward, q.alpha, q.gamma, q.episodes)


class ExactMatchNoBackupBaseline(BaseAnalogEngine):
    """
    Baseline 2: Uses exact-match lookup instead of Hamming nearest neighbor
    (fails on 1-bit corrupted probes) and gamma = 0 in TD(0) (no backward
    credit assignment from B to A).
    """

    name = "ExactNoBackup"

    def evaluate(self, q: AnalogQuery) -> object:
        if q.qtype == "FLASH_ADC":
            return flash_adc_3bit(q.v_in, q.v_ref)
        if q.qtype == "WINDOW_XOR":
            return window_comparator_classify(q.x1, q.x2, q.w1, q.w2, q.bias, q.low_th, q.high_th)
        if q.qtype == "HAMMING_ASSOC":
            for idx, proto in enumerate(q.prototypes):
                if q.probe == proto:
                    return idx
            return -1
        return analog_td0_chain(q.reward, q.alpha, 0.0, q.episodes)


class NaiveAnalogHeuristic(BaseAnalogEngine):
    """Baseline 3: Constant heuristic across all four families."""

    name = "NaiveAnalog"

    def evaluate(self, q: AnalogQuery) -> object:
        if q.qtype == "FLASH_ADC":
            return 3
        if q.qtype == "WINDOW_XOR":
            return 0
        if q.qtype == "HAMMING_ASSOC":
            return 0
        return (0.0, 1.0)


# =============================================================================
# 5. EVALUATION & 5-SEED BENCHMARK
# =============================================================================

def evaluate_analog_on_seed(
    engine: BaseAnalogEngine,
    seed: int,
    n_episodes: int = 9,
) -> Dict[str, float]:
    tot_c = 0
    tot_n = 0
    by_c = {"FLASH_ADC": 0, "WINDOW_XOR": 0, "HAMMING_ASSOC": 0, "ANALOG_TD0": 0}
    by_n = {"FLASH_ADC": 0, "WINDOW_XOR": 0, "HAMMING_ASSOC": 0, "ANALOG_TD0": 0}

    for ep in range(n_episodes):
        arena = OpticalAnalogLearningArena(seed=seed * 100 + ep, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        tot_c += arena.correct
        tot_n += arena.total
        for k in by_c:
            by_c[k] += arena.per_type_correct[k]
            by_n[k] += arena.per_type_total[k]

    ad_acc = by_c["FLASH_ADC"] / max(1, by_n["FLASH_ADC"])
    wx_acc = by_c["WINDOW_XOR"] / max(1, by_n["WINDOW_XOR"])
    hm_acc = by_c["HAMMING_ASSOC"] / max(1, by_n["HAMMING_ASSOC"])
    td_acc = by_c["ANALOG_TD0"] / max(1, by_n["ANALOG_TD0"])
    analog_score = 0.25 * ad_acc + 0.25 * wx_acc + 0.25 * hm_acc + 0.25 * td_acc

    out: Dict[str, float] = {
        "analog_score": analog_score,
        "overall_acc": tot_c / max(1, tot_n),
        "adc_acc": ad_acc,
        "xor_acc": wx_acc,
        "hamming_acc": hm_acc,
        "td0_acc": td_acc,
    }
    if isinstance(engine, NeuroModAnalogEngine):
        out["ledger_retained"] = float(len(engine.ledger.entries))
        out["ledger_pruned"] = float(engine.ledger.pruned_count)
    return out


def run_optical_analog_learning_benchmark(
    seeds: Sequence[int] = (7, 19, 36, 42, 99),
) -> Dict[str, object]:
    factories = [
        ("NeuroModAnalog",  lambda: NeuroModAnalogEngine(max_entries=16)),
        ("SingleThreshold", lambda: SingleThresholdLinearBaseline()),
        ("ExactNoBackup",   lambda: ExactMatchNoBackupBaseline()),
        ("NaiveAnalog",     lambda: NaiveAnalogHeuristic()),
    ]
    accum: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in factories}
    for s in seeds:
        for name, fac in factories:
            accum[name].append(evaluate_analog_on_seed(fac(), seed=s, n_episodes=9))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in accum.items():
        keys = rows[0].keys()
        summary[name] = {k: sum(r[k] for r in rows) / len(rows) for k in keys}

    nm = summary["NeuroModAnalog"]
    best_base = max(
        summary["SingleThreshold"]["analog_score"],
        summary["ExactNoBackup"]["analog_score"],
        summary["NaiveAnalog"]["analog_score"],
    )
    passed = (
        nm["analog_score"] >= 0.99
        and nm["analog_score"] > best_base + 0.20
        and nm["adc_acc"] >= 0.99
        and nm["xor_acc"] >= 0.99
        and nm["hamming_acc"] >= 0.99
        and nm["td0_acc"] >= 0.99
    )
    return {
        "seeds": list(seeds),
        "summary": summary,
        "passed": passed,
    }


# =============================================================================
# 6. UNIT TESTS
# =============================================================================

class TestOpticalAnalogLearning(unittest.TestCase):
    def test_exact_flash_adc_window_xor_hamming_and_td0(self) -> None:
        # 3-bit Flash ADC across all 8 levels for V_ref = 9.0 V
        for level in range(8):
            v_mid = (level + 0.5) * 9.0 / 8.0
            self.assertEqual(flash_adc_3bit(v_mid, 9.0), level)

        # Window Comparator solves all 4 XOR truth-table rows
        expected_xor = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}
        for (x1, x2), y in expected_xor.items():
            self.assertEqual(window_comparator_classify(x1, x2, 1.0, 1.0, 0.0, 0.5, 1.5), y)

        # 4-bit Hamming antipodal associative recall (d_min = 4) & tie detection
        bank = (0b0000, 0b1111)
        self.assertEqual(hamming_nearest_prototype(0b0001, bank), 0)
        self.assertEqual(hamming_nearest_prototype(0b1110, bank), 1)
        self.assertEqual(hamming_nearest_prototype(0b0101, bank), -1)

        # Analog TD(0) propagates delayed reward backward B -> A
        va1, vb1 = analog_td0_chain(reward=1.0, alpha=0.5, gamma=0.9, episodes=1)
        self.assertEqual(va1, 0.0)
        self.assertAlmostEqual(vb1, 0.5, places=4)
        va5, vb5 = analog_td0_chain(reward=1.0, alpha=0.5, gamma=0.9, episodes=5)
        self.assertGreater(va5, 0.5)
        self.assertGreater(vb5, va5)

    def test_analog_engine_beats_all_collapsed_baselines(self) -> None:
        rep = run_optical_analog_learning_benchmark(seeds=(7, 19))
        self.assertTrue(rep["passed"])
        s = rep["summary"]
        self.assertEqual(s["NeuroModAnalog"]["analog_score"], 1.0)
        self.assertLess(s["SingleThreshold"]["analog_score"], 0.78)
        self.assertLess(s["ExactNoBackup"]["analog_score"], 0.68)
        self.assertLess(s["NaiveAnalog"]["analog_score"], 0.30)

    def test_strict_o1_analog_ledger_apoptosis(self) -> None:
        engine = NeuroModAnalogEngine(max_entries=16)
        arena = OpticalAnalogLearningArena(seed=7, n_queries=64)
        while not arena.done:
            arena.step(engine.evaluate(arena.get_query()))
        self.assertLessEqual(len(engine.ledger.entries), 16)
        self.assertEqual(engine.ledger.pruned_count, 48)


if __name__ == "__main__":
    report = run_optical_analog_learning_benchmark()
    print("=== NeuroMod v15.0.0 — Rung 85: Home-Kit Electronics & Analog Learning (5-Seed) ===")
    for name, m in report["summary"].items():
        extra = ""
        if "ledger_retained" in m:
            extra = f" | Ledger={m['ledger_retained']:.1f} (pruned {m['ledger_pruned']:.1f})"
        print(
            f"{name:16s} | Score={m['analog_score']:.3f} | ADC={m['adc_acc']:.1%} "
            f"| XOR={m['xor_acc']:.1%} | Hamming={m['hamming_acc']:.1%} "
            f"| TD0={m['td0_acc']:.1%}{extra}"
        )
    print(f"Benchmark Passed: {report['passed']}")
    print("\nRunning unit tests...")
    unittest.main(verbosity=2)
