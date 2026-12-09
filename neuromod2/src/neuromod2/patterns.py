"""Independent solvers for the finite contracts of the v14 pattern arenas."""

from math import ceil, hypot, log, log1p, sqrt

import numpy as np


def quotient(q):
    if q.qtype == "MOORE_COUNT":
        # For a deterministic n-state machine, n successive task values
        # distinguish all pairs that any finite observation can distinguish.
        cursor = np.arange(q.n_states)
        traces = [[] for _ in cursor]
        for _ in cursor:
            for trace, state in zip(traces, cursor):
                trace.append(q.task_vals[state])
            cursor = np.asarray(q.f_next)[cursor]
        return len(set(map(tuple, traces)))
    if q.qtype == "COARSEN_DIST":
        deviations = []
        for block in q.blocks:
            values = np.asarray(q.coords)[list(block)]
            deviations.extend(abs(values - values.mean()))
        return round(float(np.mean(deviations)), 3) if deviations else 0.0
    matrix = np.asarray(q.p_mat)
    mass = np.column_stack([matrix[:, block].sum(axis=1) for block in q.blocks])
    dynamic = all(np.ptp(mass[list(block)], axis=0).max() <= 1e-9 for block in q.blocks)
    if q.qtype == "LUMPABLE_CHECK":
        return dynamic
    if q.qtype != "STOCH_TRADEOFF":
        raise ValueError(q.qtype)
    exact = all(len({q.task_vals[i] for i in b}) == 1 for b in q.blocks)
    return {
        (True, True): "EXACT_JOINT",
        (True, False): "DYN_EXACT_TASK_APPROX",
        (False, True): "TASK_EXACT_DYN_APPROX",
        (False, False): "BOTH_APPROX",
    }[dynamic, exact]


def dimension(q):
    c, r, noise, e = q.c_classes, q.radius, q.sigma, q.err
    if c <= 1 or noise == 0:
        pack = fano = 1
    else:
        margin = noise * sqrt(8 * log((c - 1) / e))
        # The reference contract excludes equality at the diameter.
        pack = (
            -1
            if margin >= 2 * r - 1e-12
            else max(1, ceil(log(c) / log1p(2 * r / margin) - 1e-12))
        )
        required = log(c) + e * log(e) + (1 - e) * log1p(-e) - e * log(c - 1)
        snr = (r / noise) ** 2
        fano = -1
        if required < snr / 2:

            def enough(d):
                return d * log1p(snr / d) / 2 >= required

            hi = 1
            while not enough(hi):
                hi *= 2
            lo = 1
            while lo < hi:
                mid = (lo + hi) // 2
                if enough(mid):
                    hi = mid
                else:
                    lo = mid + 1
            fano = lo
    if q.qtype == "REGIME_CLASS":
        if noise == 0:
            return "NOISELESS_D1"
        if fano == -1:
            return "HARD_CEILING_EXCEEDED"
        if pack == -1:
            return "PACKING_INFEASIBLE"
        if pack == fano:
            return "TIED_BOUNDS"
        return "PACKING_DOMINATED" if pack > fano else "FANO_DOMINATED"
    return {
        "FANO_BOUND": fano,
        "PACK_BOUND": pack,
        "COMBINED_DIM": -1 if -1 in (pack, fano) else max(pack, fano),
    }[q.qtype]


def sparse(q):
    if q.qtype == "SPARSE_CAP":
        f = q.coding_f
        cap = 0.138 * q.n_neurons if f >= 0.49 else 0.5 * q.n_neurons / (f * log(1 / f))
        return round(cap, 1)
    if q.qtype == "SLEEP_APL":
        f = min(0.5, q.f_base / q.apl_gain) if q.apl_gain > 1e-9 else 0.5
        if f <= q.f_max_healthy + 1e-12:
            return "SPARSE_HEALTHY"
        if f <= 2 * q.f_max_healthy + 1e-12:
            return "OVERLAP_DRIFT"
        return "SLEEP_COLLAPSE"
    if q.qtype == "MESU_STEP":
        return round(-q.eta * q.posterior_var * q.grad, 4)
    if q.qtype != "LINEAR_SVD":
        raise ValueError(q.qtype)
    matrix = np.asarray(q.t_rows).T
    coeff = np.linalg.lstsq(matrix, q.q_vec, rcond=None)[0]
    if np.linalg.norm(matrix @ coeff - q.q_vec) > 1e-9:
        return -1.0
    return round(hypot(*sorted(q.singular_vals, reverse=True)[q.rank_k :]), 4)


def switches(path, thresholds):
    """Each bistable relay starts off. A crossing sets it until the opposite crossing."""
    bits = [-1] * len(thresholds)
    for level in path:
        for i, (upper, lower) in enumerate(thresholds):
            if level >= upper - 1e-12:
                bits[i] = 1
            elif level <= lower + 1e-12:
                bits[i] = -1
    return bits


def overwritten(path):
    extremes = {1: [], -1: []}
    count = 0
    for i in range(1, len(path)):
        step = path[i] - path[i - 1]
        if step == 0:
            continue
        direction = 1 if step > 0 else -1
        if i + 1 < len(path) and (path[i + 1] - path[i]) * direction >= 0:
            continue
        stack = extremes[direction]
        value = direction * path[i]
        while stack and stack[-1] <= value + 1e-12:
            stack.pop()
            count += 1
        stack.append(value)
    return count


def hysteresis(q):
    if q.qtype == "RAFT_ESCAPE":
        if q.r0 >= q.r_esc - 1e-12:
            return "ALREADY_CLEAR"
        if q.u_max > q.lam * q.r_esc + 1e-12:
            return "CONTROLLED_ESCAPE"
        if q.u_max > q.lam * q.r0 + 1e-12:
            return "PARTIAL_ORBIT_TRAP"
        return "WHIRLPOOL_CAPTURED"
    if q.qtype == "WIPING_OUT":
        return overwritten(q.inputs_a)
    limits = [r[:2] for r in q.relays_a]
    first = switches(q.inputs_a, limits)
    if q.qtype == "PREISACH_OUT":
        return round(sum(r[2] * v for r, v in zip(q.relays_a, first)), 4)
    if q.qtype != "ID_SEPARATION":
        raise ValueError(q.qtype)
    if q.relays_a != q.relays_b:
        return "DIFF_OPERATOR"
    return (
        "SAME_OPERATOR_SAME_STATE"
        if first == switches(q.inputs_b, limits)
        else "SAME_OPERATOR_DIFF_STATE"
    )
