"""Independent tensor implementations used in the developmental reference probes."""

import math
import torch


class CascadeSynapse:
    def __init__(self, levels=4, g0=0.25):
        if levels < 1:
            raise ValueError("At least one store required")
        self.state = torch.zeros(levels, dtype=torch.float64)
        self.cap = 2.0 ** torch.arange(levels, dtype=torch.float64)
        self.conduct = g0 / self.cap[:-1]

    @property
    def weight(self):
        return float(self.state[0])

    def update(self, delta_fast, dt=0.5):
        flow = (self.state[:-1] - self.state[1:]) * self.conduct
        delta = torch.zeros_like(self.state)
        delta[0] = delta_fast
        delta[:-1] -= flow
        delta[1:] += flow
        self.state += dt * delta / self.cap
        return self.weight


def tensors(values):
    return torch.as_tensor(values, dtype=torch.float64)


def inverse(matrix):
    return torch.linalg.inv(tensors(matrix)).tolist()


def multiply(left, right):
    return (tensors(left) @ tensors(right)).tolist()


def information(counts):
    """Empirical mutual information in bits, under the observed action distribution."""
    joint = tensors(counts)
    if joint.ndim != 2 or (joint < 0).any() or joint.sum() <= 0:
        raise ValueError("Invalid count table")
    p = joint / joint.sum()
    product = p.sum(dim=0) * p.sum(dim=1, keepdim=True)
    mask = p > 0
    return float((p[mask] * torch.log2(p[mask] / product[mask])).sum())


def regulate(activations, target_rate=0.50, beta=0.15):
    values = tensors(activations)
    gain = 0.1
    for _ in range(80):
        mean = float(torch.sigmoid(gain * values).mean())
        gain += beta * (target_rate - mean)
    return gain, mean


def description_bits(residuals, num_params, sigma_floor=1e-3):
    n = len(residuals)
    if n < 2:
        return math.inf
    variance = tensors(residuals).square().mean().clamp_min(sigma_floor**2)
    likelihood = n * (torch.log(2 * math.pi * variance) + 1) / (2 * math.log(2))
    return float(likelihood) + num_params * math.log2(n) / 2


class FeatureTrunk(torch.nn.Module):
    """A reusable encoder and a linear probe with independent consolidation."""

    def __init__(self, in_dim, hidden_dim=8, out_dim=4, seed=0):
        super().__init__()
        import random

        generator = random.Random(seed)

        def weights(rows, cols):
            values = [
                [generator.uniform(-0.4, 0.4) for _ in range(cols)] for _ in range(rows)
            ]
            return torch.nn.Parameter(tensors(values))

        self.encoder = weights(hidden_dim, in_dim)
        self.decoder = weights(out_dim, hidden_dim)
        self.offset = torch.nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.zeros(out_dim, dtype=torch.float64))
        self.ema_nll = math.log(out_dim)
        self.encoder_frozen = False

    def step_train(self, x, y, lr=0.08, ema_alpha=0.15):
        h = torch.tanh(self.encoder @ tensors(x) + self.offset)
        logits = self.decoder @ h + self.bias
        loss = -logits.log_softmax(0)[y]
        update = (
            (self.decoder, self.bias)
            if self.encoder_frozen
            else tuple(self.parameters())
        )
        grads = torch.autograd.grad(loss, update)
        with torch.no_grad():
            for p, g in zip(update, grads):
                p.add_(g, alpha=-lr)
        nll = float(loss.detach())
        self.ema_nll += (nll - self.ema_nll) * ema_alpha
        return h.detach().tolist(), nll


def unit_score(raw_score):
    try:
        score = float(raw_score)
    except (ValueError, TypeError, OverflowError):
        return None
    return score if 0 <= score <= 1 else None


def diagnosis(record):
    for flag, category in (
        ("route_correct", "router_misroute"),
        ("plan_valid", "planner_invalid_dag"),
    ):
        if not record.get(flag, True):
            return category
    if record.get("runtime_error"):
        return "specialist_runtime_error"
    if record.get("residency_evictions", 0) > record.get(
        "residency_eviction_budget", 5
    ):
        return "residency_thrash"
    if record.get("confidence", 1) < 0.5:
        return "specialist_low_conf"
    draft = unit_score(record.get("answer_quality_from_drafts"))
    final = unit_score(record.get("answer_quality_from_synthesis"))
    if draft is None or final is None:
        return "judge_out_of_bounds"
    if draft < 0.65:
        return "draft_quality_fail"
    return "synthesis_degradation" if final < draft - 0.15 else "ok"
