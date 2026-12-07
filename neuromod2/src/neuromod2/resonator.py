"""Synthetic standing-wave measurements and a PyTorch reader fitted to their spectra."""

import io
import wave

import numpy as np
import torch


RATE = 8192
SAMPLES = 2048


def waveform(setting, half_wave, position, even_drive=True, samples=SAMPLES):
    """Position is a fraction of the long resonator length, measured from its fixed end."""
    if not 0 <= position <= 0.5:
        raise ValueError("Use a position shared by both resonators")
    fundamental = setting["frequency"]
    t = np.arange(samples) / RATE
    signal = np.zeros(samples)
    for m, (amplitude, phase) in enumerate(
        zip(setting["drive"], setting["phase"]), start=1
    ):
        if m == 2 and not (half_wave and even_drive):
            continue
        shape = float(np.sin(np.pi * m * position))
        if abs(shape) < 1e-12:
            continue  # Exact node.
        signal += amplitude * shape * np.sin(2 * np.pi * m * fundamental * t + phase)
    return signal


def measure(signal, frequency):
    """Amplitude at the second harmonic in a coherent quarter-second recording."""
    index = 2 * frequency * len(signal) / RATE
    if not index.is_integer():
        raise ValueError("Frequency must align with a Fourier bin")
    spectrum = np.fft.rfft(signal)
    return round(float(2 * abs(spectrum[int(index)]) / len(signal)), 8)


class ResonatorReader(torch.nn.Module):
    """Learn a one-dimensional decision threshold from balanced labeled recordings."""

    def __init__(self, state):
        super().__init__()
        self.register_buffer(
            "threshold", torch.tensor(state["threshold"], dtype=torch.float64)
        )

    @classmethod
    def fit(cls, readings):
        band = torch.tensor([r["amplitude"] for r in readings], dtype=torch.float64)
        label = torch.tensor([r["half_wave"] for r in readings], dtype=torch.bool)
        if len(band) < 2 or label.all() or not label.any():
            raise ValueError("Calibration needs both boundaries")
        values = torch.unique(band, sorted=True)
        cuts = torch.cat(
            (values[:1] - 1e-8, (values[1:] + values[:-1]) / 2, values[-1:] + 1e-8)
        )
        errors = ((band[:, None] > cuts[None, :]) != label[:, None]).sum(dim=0)
        # Among tied empirical optima take the middle candidate in sorted order.
        winners = cuts[errors == errors.min()]
        return cls({"threshold": round(float(winners[(len(winners) - 1) // 2]), 10)})

    def snapshot(self):
        return {"threshold": self.threshold.item()}

    def predict(self, amplitude):
        return bool(amplitude > self.threshold.item())


def audio_example():
    """Four clean phrases: both boundaries at the node, then both away from it."""
    setting = {"frequency": 220, "drive": [0.65, 0.42, 0.19], "phase": [0.0, 0.0, 0.0]}
    gap = np.zeros(RATE // 8)
    phrases = []
    for position, half in ((0.5, False), (0.5, True), (0.25, False), (0.25, True)):
        tone = waveform(setting, half, position, samples=RATE)
        ramp = np.linspace(0, 1, 128)
        tone[:128] *= ramp
        tone[-128:] *= ramp[::-1]
        phrases.extend((tone, gap))
    samples = np.round(np.concatenate(phrases[:-1]) * 23000).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return out.getvalue()
