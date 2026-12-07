"""Periodic synth patches and a two-probe reader trained on their measured sidebands."""

import io
import wave

import numpy as np
import torch


SAMPLE_RATE = 8192
SAMPLES = 2048
T = np.arange(SAMPLES) / SAMPLE_RATE
FREQUENCIES = np.fft.rfftfreq(SAMPLES, 1 / SAMPLE_RATE)


def render(carrier, modulation, cutoff, after):
    """Return one quarter-second of level-matched audio, in periodic steady state."""
    if not (0 < modulation < carrier and carrier + modulation < SAMPLE_RATE / 2):
        raise ValueError("sidebands must be distinct and below Nyquist")
    if cutoff is not None and cutoff <= 0:
        raise ValueError("cutoff must be positive")
    tone = np.cos(2 * np.pi * carrier * T)
    mod = np.cos(2 * np.pi * modulation * T)
    if cutoff is None:
        signal = tone * mod
    else:
        response = 1 / (1 + 1j * FREQUENCIES / cutoff)

        def filtered(x):
            return np.fft.irfft(np.fft.rfft(x) * response, n=SAMPLES)

        signal = filtered(tone * mod) if after else filtered(tone) * mod
    return signal / np.sqrt(np.mean(signal**2))


def measure(samples, carrier, modulation):
    spectrum = np.abs(np.fft.rfft(samples)) * (2 / len(samples))
    bins = [
        (carrier - modulation) * len(samples) / SAMPLE_RATE,
        (carrier + modulation) * len(samples) / SAMPLE_RATE,
    ]
    if any(i != int(i) for i in bins):
        raise ValueError("test tones must fall on FFT bins")
    return [float(spectrum[int(i)]) for i in bins]


def contrast(bands):
    lo, hi = bands
    if min(lo, hi) < 0 or lo + hi <= 0:
        raise ValueError(
            "expected two nonnegative measured sidebands with positive sum"
        )
    return (lo - hi) / (lo + hi)


class PatchReader(torch.nn.Module):
    """Two logistic fits. Ask for a wider frequency separation in ambiguous cases."""

    def __init__(self, state):
        super().__init__()
        weights = torch.tensor(state["weights"], dtype=torch.float64)
        margin = float(state["margin"])
        if (
            weights.shape != (2, 2)
            or not torch.isfinite(weights).all()
            or not 0 <= margin <= 0.5
        ):
            raise ValueError("invalid two-probe checkpoint")
        self.register_buffer("weights", weights)
        self.margin = margin

    @classmethod
    def fit(cls, training, validation):
        weights = []
        for probe in ("narrow", "wide"):
            x = torch.tensor(
                [[1.0, contrast(row[probe])] for row in training], dtype=torch.float64
            )
            y = torch.tensor(
                [float(row["after"]) for row in training], dtype=torch.float64
            )
            w = torch.zeros(2, dtype=torch.float64)
            ridge = torch.diag(torch.tensor([1e-6, 0.025], dtype=torch.float64))
            for _ in range(30):
                p = (x @ w).sigmoid()
                curv = (x.T * (p * (1 - p))) @ x + ridge
                step = torch.linalg.solve(curv, x.T @ (p - y) + ridge @ w)
                w -= step
                if step.abs().max().item() < 1e-10:
                    break
            weights.append(w.tolist())
        model = cls({"weights": weights, "margin": 0.0})
        scores = [
            (model.score(r["narrow"], 0), model.score(r["wide"], 1), r["after"])
            for r in validation
        ]

        def utility(margin):
            utility = 0.0
            for first, second, label in scores:
                ask = abs(first - 0.5) <= margin
                decision = (second if ask else first) >= 0.5
                utility += float(decision == label) - 0.05 * ask
            return utility

        model.margin = max([i / 100 for i in range(51)], key=utility)
        return model

    def score(self, bands, probe):
        bias, slope = self.weights[probe]
        return (bias + slope * contrast(bands)).sigmoid().item()

    def listen(self, first, second_probe):
        p = self.score(first, 0)
        ask = abs(p - 0.5) <= self.margin
        final = self.score(second_probe(), 1) if ask else p
        return {
            "asked": ask,
            "first_score": p,
            "final_score": final,
            "after": final >= 0.5,
        }

    def snapshot(self):
        return {"weights": self.weights.tolist(), "margin": self.margin}


def audio_example():
    """First filter then multiply; after a pause, multiply then filter. Equal note RMS."""
    phrases = []
    for after in (False, True):
        notes = []
        for carrier in (296, 440, 352, 296):
            sound = np.tile(render(carrier, 176, 190, after), 2) * 0.30
            ramp = np.linspace(0, 1, 96)
            sound[:96] *= ramp
            sound[-96:] *= ramp[::-1]
            notes.append(sound)
        phrases.append(np.concatenate(notes))
    audio = np.concatenate([phrases[0], np.zeros(SAMPLE_RATE // 2), phrases[1]])
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        writer.writeframes(
            np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        )
    return stream.getvalue()
