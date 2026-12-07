"""Play an instrument through the shipped sensor bank; optionally render the tone."""

import wave
from pathlib import Path

import numpy as np

from .senses import SensorBank
from .storage import Memory
from .studio import Studio, tone


def commands(sub):
    play = sub.add_parser("instrument", help="listen to a small detunable synthesizer")
    play.add_argument("database")
    play.add_argument(
        "intent",
        choices=["ALARM_HAZARD", "HARMONIC_SAFE", "RESOURCE_SIGNAL", "UNKNOWN_ANOMALY"],
    )
    play.add_argument("--shift", type=float, default=0)
    play.add_argument("--wav", type=Path)


def play(args):
    bank = SensorBank.packaged()

    def listen(raw):
        reading = bank.read(raw)
        return reading.label if reading.confidence > 0.20 else None

    with Memory(args.database) as mem:
        studio = Studio(mem)
        old = studio.setting("tone", args.intent)
        observed_before = listen(tone(old, args.shift)) if old is not None else None
        # Try concert bins nearest their centers before allowing intermediate settings.
        settings = range(1, 16)
        attempt = studio.perform(
            "tone",
            args.intent,
            settings,
            lambda command: tone(command, args.shift),
            listen,
            budget=16,
        )
    if args.wav and attempt.accepted:
        data = np.tile(np.asarray(attempt.observed), 60)
        pcm = (np.repeat(data, 8) * 16000).astype("<i2")
        with wave.open(str(args.wav), "wb") as out:
            out.setparams((1, 2, 15360, 0, "NONE", "not compressed"))
            out.writeframes(pcm.tobytes())
    return {
        "target": args.intent,
        "previous_command": old,
        "heard_before": observed_before,
        "last_command": attempt.command,
        "heard_after": listen(attempt.observed)
        if attempt.observed is not None
        else None,
        "attempts": attempt.attempts,
        "verified": attempt.accepted,
    }
