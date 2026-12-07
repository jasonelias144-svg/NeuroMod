"""Fitted domain envelopes and calibrated binary heads, all directly serializable."""

import json
from importlib.resources import files

import torch
from torch import nn


class Triage(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.surface = state["surface"]
        for key, value in state["arrays"].items():
            self.register_buffer(key, torch.tensor(value, dtype=torch.float64))

    @classmethod
    def shipped(cls):
        raw = files("neuromod2").joinpath("triage.json").read_bytes()
        return cls(json.loads(raw)).eval()

    def snapshot(self):
        return {
            "surface": self.surface,
            "arrays": {k: v.tolist() for k, v in self.named_buffers()},
        }

    @classmethod
    def fit(cls, rows, surface):
        """Hold out every fifth item in each domain for thresholds and temperature."""
        parts = {
            k: []
            for k in (
                "center",
                "spread",
                "relation",
                "noise",
                "head",
                "limits",
                "temperature",
            )
        }
        for domain in sorted({row[0] for row in rows}):
            domain_rows = [row for row in rows if row[0] == domain]
            x = torch.tensor([r[1] for r in domain_rows], dtype=torch.float64)
            y = torch.tensor([r[2] for r in domain_rows], dtype=torch.float64)
            val = torch.arange(len(x)) % 5 == 0
            if int((~val).sum()) <= x.shape[1] or int(val.sum()) < 2:
                raise ValueError("too few training and calibration observations")
            center = x[~val].mean(0)
            spread = x[~val].std(0).clamp_min(1e-5)
            z = (x - center) / spread
            design = torch.cat((z, torch.ones_like(z[:, :1])), dim=1)
            s = torch.cat((z[:, :surface], torch.ones_like(z[:, :1])), dim=1)
            eye = torch.eye(s.shape[1], dtype=x.dtype)
            relation = torch.linalg.solve(
                s[~val].T @ s[~val] + 0.01 * eye, s[~val].T @ x[~val, surface:]
            )
            residual = x[:, surface:] - s @ relation
            noise = residual[~val].square().mean(0).sqrt().clamp_min(1e-5)
            distances = torch.stack(
                (z[:, :surface].square().mean(1), (residual / noise).square().mean(1)),
                dim=1,
            )
            limits = (torch.quantile(distances[val], 0.98, dim=0) * 1.8).clamp_min(4.0)
            a, b = design[~val], y[~val]
            ridge = torch.eye(a.shape[1], dtype=x.dtype) * 0.30
            w = torch.zeros(a.shape[1], dtype=x.dtype)
            for _ in range(12):
                p = (a @ w).sigmoid()
                h = a.T @ ((p * (1 - p))[:, None] * a) + ridge
                w -= torch.linalg.solve(h, a.T @ (p - b) + ridge @ w)
            logits = design[val] @ w
            scales = (0.45, 0.7, 1.0, 1.5, 2.0)

            def loss(t):
                l = logits / t
                return float((torch.nn.functional.softplus(l) - y[val] * l).mean())

            t = min(scales, key=loss)
            for key, value in zip(
                parts, (center, spread, relation, noise, w, limits, t), strict=True
            ):
                parts[key].append(value.tolist() if torch.is_tensor(value) else value)
        return cls({"surface": surface, "arrays": parts}).eval()

    @torch.inference_mode()
    def decide(self, observation, *, check_structure=True):
        if len(observation) != self.center.shape[1]:
            raise ValueError("unexpected observation width")
        if any(value is None for value in observation):
            return {"action": "zoom"}
        x = torch.tensor(observation, dtype=self.center.dtype)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite observation")
        z = (x - self.center) / self.spread
        distances = z[:, : self.surface].square().mean(1)
        idx = int(distances.argmin())
        features = torch.cat((z[idx], z.new_ones(1)))
        s = torch.cat((z[idx, : self.surface], z.new_ones(1)))
        deviation = (
            ((x[self.surface :] - s @ self.relation[idx]) / self.noise[idx])
            .square()
            .mean()
        )
        if distances[idx] > self.limits[idx, 0]:
            return {"action": "flag", "reason": "surface"}
        if check_structure and deviation > self.limits[idx, 1]:
            return {"action": "flag", "reason": "relation"}
        logit = float(features @ self.head[idx] / self.temperature[idx])
        return {
            "action": "answer",
            "label": int(logit >= 0),
            "confidence": float(torch.sigmoid(torch.tensor(abs(logit), dtype=x.dtype))),
        }
