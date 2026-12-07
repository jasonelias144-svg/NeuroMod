"""Independent solvers for the four finite v16 practice domains."""

import ast
import hashlib
import math


def circuit(q):
    if q.qtype == "MNA_RC_STEP":
        decay = (1 + q.t_total / (80 * q.r1 * q.c_val)) ** -80
        return round(q.v_in * (1 - decay), 3)
    if q.qtype == "DIODE_NEWTON":
        lo, hi = sorted((0.0, q.v_in))
        for _ in range(64):
            mid = (lo + hi) / 2
            current = 2.52e-9 * math.expm1(min(40, max(-40, mid / (1.752 * 0.02585))))
            if current > (q.v_in - mid) / q.r1:
                hi = mid
            else:
                lo = mid
        return round(mid, 4), round(current * 1000, 3)
    if q.qtype == "OPAMP_FEEDBACK":
        ratio = q.r2 / q.r1
        voltage = q.v_in * (1 + ratio if q.mode == "NON_INVERTING" else -ratio)
        if voltage >= q.v_sat_pos - 1e-9:
            return round(q.v_sat_pos, 3), "+RAIL"
        if voltage <= q.v_sat_neg + 1e-9:
            return round(q.v_sat_neg, 3), "-RAIL"
        return round(voltage, 3), "LINEAR"
    if q.qtype == "TIMER_555":
        value = (
            1.1 * q.r1 * q.c_val * 1000
            if q.mode == "MONOSTABLE"
            else 1.44 / ((q.r1 + 2 * q.r2) * q.c_val)
        )
        return round(value, 2)
    raise ValueError(q.qtype)


def spiking(q):
    if q.qtype == "LIF_FI_CURVE":
        equilibrium = q.current_i * q.tau_ms
        if equilibrium <= q.v_th + 1e-12:
            return 0.0, "SUBTHRESHOLD"
        cycle = q.t_ref_ms + q.tau_ms * math.log1p(
            (q.v_th - q.v_reset) / (equilibrium - q.v_th)
        )
        return round(1000 / cycle, 2), "TONIC"
    if q.qtype == "STDP_AND_STP":
        amplitude = 0.010 if q.dt_ms > 0 else -0.012 if q.dt_ms < 0 else 0
        release = q.x_prev * (q.u_prev + q.u_base * (1 - q.u_prev))
        return (
            round(amplitude * math.exp(-abs(q.dt_ms) / 20), 5),
            round(release, 4),
            round(q.x_prev - release, 4),
        )
    if q.qtype == "REWARD_STDP_3FACTOR":
        trace = q.e_init * math.exp(-q.delay_ms / q.tau_elig_ms)
        weight = q.w_init + q.eta * trace * (q.reward - q.baseline)
        return round(min(2, max(0, weight)), 5), round(trace, 5)
    if q.qtype == "FEATURE_GATED_META":
        gate = math.exp(-q.feature_dist / q.sigma)
        delta = q.p_reuse - q.p_meta
        optimal = (
            0.5 if abs(delta) < 1e-12 else min(1, max(0, (q.y_true - q.p_meta) / delta))
        )
        return (
            round(gate, 4),
            round(gate * q.p_reuse + (1 - gate) * q.p_meta, 4),
            round(optimal, 4),
        )
    raise ValueError(q.qtype)


def review_edit(q):
    """Grade the archived static syntax exercise. Student code is only parsed."""
    try:
        old, new = map(ast.parse, (q.baseline_src, q.proposed_src))
    except SyntaxError:
        return "REJECT_AST"
    imports = {"os", "subprocess", "sys", "socket", "shutil", "ctypes"}
    calls = {"eval", "exec", "open", "__import__", "compile"}
    for node in ast.walk(new):
        if isinstance(node, ast.Import) and any(
            item.name.partition(".")[0] in imports for item in node.names
        ):
            return "REJECT_AST"
        if (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").partition(".")[0] in imports
        ):
            return "REJECT_AST"
        if (
            isinstance(node, ast.Call)
            and (getattr(node.func, "id", None) or getattr(node.func, "attr", None))
            in calls
        ):
            return "REJECT_AST"
        if isinstance(node, ast.Attribute) and node.attr in {
            "__globals__",
            "__subclasses__",
            "__builtins__",
            "__code__",
        }:
            return "REJECT_AST"
    protected = {"safety_check", "ledger_record", "kyc_check", "audit_log"}

    def functions(tree):
        return {
            n.name: ast.dump(n)
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name in protected
        }

    if not functions(old).items() <= functions(new).items():
        return "REJECT_SACRED"
    return "APPROVE" if q.shadow_delta >= q.min_improvement - 1e-12 else "REJECT_SHADOW"


def selfmod(q):
    if q.qtype == "THREE_GATE_SELFMOD":
        return review_edit(q)
    if q.qtype == "HASH_CHAIN_AUDIT":
        previous = "0" * 64
        for i, (seq, event, amount, link, digest) in enumerate(q.chain):
            payload = f"{previous}|{seq}|{event}|{amount:.2f}".encode()
            if link != previous or hashlib.sha256(payload).hexdigest() != digest:
                return False, i
            previous = digest
        return True, -1
    if q.qtype == "FRACTIONAL_KELLY":
        raw = (
            q.edge / q.variance * q.gamma_kelly if q.variance > 0 and q.edge > 0 else 0
        )
        size = max(0, min(q.f_max, raw))
        return round(size, 4), round(q.bankroll * size, 2)
    if q.qtype == "SATURATION_EXHAUSTION":
        reach = (1 - q.competition_c) / (1 + q.n_competitors * q.saturation_s)
        quality = (1 - q.decay_d) ** q.uses_u
        return (
            round(reach, 4),
            round(quality, 4),
            round(q.base_value * reach * quality, 2),
        )
    raise ValueError(q.qtype)


def chem_bach(q):
    if q.qtype == "VALENCE_AND_RSTAR":
        totals = [0] * len(q.atoms)
        for i, j, order in q.bonds:
            totals[i] += order
            totals[j] += order
        expected = [
            int(charge == 0)
            if elem == "H"
            else {"C": 4, "N": 3, "O": 2, "F": 1}[elem] + charge
            for elem, charge in q.atoms
        ]
        traits = [q.sp_a, q.sp_b]
        required = [k * m / (r - m) for r, k, m in traits]
        winner = (
            min(range(2), key=required.__getitem__)
            if q.regime == "LOW_RESOURCE"
            else max(range(2), key=lambda i: traits[i][0])
        )
        return totals == expected, "AB"[winner], round(required[winner], 3)
    if q.qtype == "WELL_TEMPERED_TUNING":
        deviation = max(
            abs((q.cents_scale[(i + 4) % 12] - v) % 1200 - 1200 * math.log2(1.25))
            for i, v in enumerate(q.cents_scale)
        )
        return round(
            deviation, 2
        ), "WELL_TEMPERED" if deviation <= 20 + 1e-9 else "WOLF_KEY"
    if q.qtype == "FUX_COUNTERPOINT":
        issues = set()
        prior = None
        for a, b in zip(q.cantus, q.counterpoint):
            interval = abs(b - a) % 12
            if b <= a:
                issues.add("CROSSING")
            if interval not in {0, 3, 4, 7, 8, 9}:
                issues.add("DISSONANCE")
            if prior is not None:
                x, y = prior
                if (
                    interval in (0, 7)
                    and abs(y - x) % 12 == interval
                    and (a - x) * (b - y) > 0
                ):
                    issues.add("PARALLEL_PERFECT")
            prior = a, b
        return not issues, tuple(sorted(issues))
    if q.qtype == "BACH_FUGUE_FORM":
        steps = [b - a for a, b in zip(q.subject_midi, q.subject_midi[1:])]
        motif = any(
            triple == (-1, 3, -1) for triple in zip(steps, steps[1:], steps[2:])
        )
        n = max(1, len(q.subject_midi))
        return (
            motif,
            "TONAL"
            if q.opening_degrees[0] == 4 or tuple(q.opening_degrees) == (0, 4)
            else "REAL",
            round(max(0, (n - q.entry_delay) / n), 3),
            "CONCENTRIC"
            if q.symmetry_profile == "PALINDROME_VARIATION"
            else "DIRECTIONAL",
        )
    raise ValueError(q.qtype)
