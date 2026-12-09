"""Restore any resident checkpoint with its installed NeuroMod2/PyTorch runtime."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from neuromod2.control import Motor, MotorBank
from neuromod2.sequence import AdaptiveTable, CueAttention

from neuromod2 import BinaryNeuron


def load(role, seed=7, database=None):
    path = Path(database) if database else Path(__file__).with_name("model.sqlite")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        row = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
        ).fetchone()
    if row is None:
        raise KeyError((seed, role))
    raw, checksum = row
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("checkpoint is corrupt")
    data = json.loads(raw)
    if role in ("coder.entry", "bench.grown"):
        from neuromod2.command import CommandPolicy

        return CommandPolicy(**data).eval()
    if role in ("director.entry", "exchange.grown"):
        from neuromod2.director import Director

        return Director(**data).eval()
    if role in ("canary.entry", "yard.grown"):
        from neuromod2.promotion import PromotionGate

        return PromotionGate(data).eval()
    if role in ("ear.entry", "counterpoint.grown"):
        from neuromod2.counterpoint import MotifEar

        return MotifEar(data).eval()
    if role in ("buffer.entry", "window.adapted"):
        from neuromod2.listening_window import ListeningWindow

        return ListeningWindow(data).eval()
    if role in ("metric.entry", "survey.paced", "survey.mapped"):
        from neuromod2.surveyor import Surveyor

        return Surveyor(data).eval()
    if role in ("timing.entry", "rendezvous.warm", "rendezvous.consolidated"):
        from neuromod2.rendezvous import Rendezvous

        return Rendezvous(data).eval()
    if role in ("presence.entry", "greeting.coarse", "greeting.return"):
        from neuromod2.greeting import Greeting

        return Greeting(data).eval()
    if role in ("plaza.entry", "errand.return"):
        from neuromod2.errands import RouteCost

        return RouteCost(data).eval()
    if role in ("poetics.foundation", "commons.reader"):
        from neuromod2.duet import DuetReader

        return DuetReader(data).eval()
    if role == "systems.amplifier":
        from neuromod2.amplifier import Amplifier

        return Amplifier(data).eval()
    if role == "resonance.reader":
        from neuromod2.resonator import ResonatorReader

        return ResonatorReader(data).eval()
    if role == "patterns.lantern":
        from neuromod2.lantern import LanternReader

        return LanternReader(data).eval()
    if role == "synthesis.patch":
        from neuromod2.patch import PatchReader

        return PatchReader(data).eval()
    if role == "dynamics.feedback":
        from neuromod2.dynamics import FeedbackHead

        return FeedbackHead(data).eval()
    if role == "opposites.bridge":
        from neuromod2.opposites import BridgeHead

        return BridgeHead(data).eval()
    if role == "mind.alert":
        from neuromod2.sovereignty import AlertReader

        return AlertReader(data).eval()
    if role == "mind.frames":
        from neuromod2.sovereignty import FrameReader

        return FrameReader(data)
    if role == "mind.shield":
        from neuromod2.sovereignty import ScaleKeeper

        return ScaleKeeper(data["alarm_weight"])
    if role == "way.evidence":
        from neuromod2.formless import CameraModel

        return CameraModel(data).eval()
    if role == "way.geometry":
        from neuromod2.formless import Geometry

        return Geometry(data)
    if role == "release":
        from neuromod2.stewardship import ReleaseHead

        return ReleaseHead(data).eval()
    if role == "peace.table":
        from neuromod2.stewardship import PeacePolicy

        return PeacePolicy(data)
    if role == "council":
        from neuromod2.governance import Council

        return Council(data).eval()
    if role == "constellation":
        from neuromod2.governance import Constellation

        return Constellation(data)
    if role in ("triage", "field"):
        from neuromod2.triage import Triage

        return Triage(data).eval()
    if role == "perspective":
        from neuromod2.inquiry import Perspective

        return Perspective.restore(data)
    if role == "embodiment":
        from neuromod2.embodiment import BodyPolicy

        return BodyPolicy.restore(data)
    if role == "sign":
        module = BinaryNeuron(len(data["weights"]))
    elif role in ("cue", "decoy"):
        module = CueAttention(len(data["logits"]))
    elif role.startswith("executive.") or role == "flat_control":
        return AdaptiveTable.restore(data).eval()
    elif role in ("radio.before", "radio.after"):
        from neuromod2.radio import RadioPair

        return RadioPair.restore(data)
    elif role == "balance":
        bank = MotorBank()
        bank.motors = [Motor(w).eval() for w in data["motors"]]
        bank.active = data["active"]
        return bank, Motor(data["stateless"]).eval()
    elif role in ("senses", "practice.senses"):
        from neuromod2.senses import SensorBank

        module = SensorBank(data["labels"])
        data = data["centroids"]
    else:
        return data
    state = module.state_dict()
    module.load_state_dict(
        {k: torch.tensor(v, dtype=state[k].dtype) for k, v in data.items()}
    )
    return module.eval()
