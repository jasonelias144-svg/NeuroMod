import io
from types import SimpleNamespace as NS
import wave

import numpy as np
import pytest

from neuromod2.resonance import analog, calculus, resonance, topology
from neuromod2.resonator import audio_example, measure, ResonatorReader, waveform


def test_same_fundamental_different_second_mode():
    q = NS(
        qtype="STANDING_FREQ",
        wave_speed=320.0,
        length=1.0,
        mode_n=1,
        boundary="HALF_WAVE",
    )
    assert resonance(q) == 160.0
    q.length = 0.5
    q.boundary = "QUARTER_WAVE"
    assert resonance(q) == 160.0
    q.mode_n = 2
    assert resonance(q) == 480.0


def test_pattern_distribution_and_type_error():
    a = NS(op="ATOM", name="a", sort="G")
    b = NS(op="ATOM", name="b", sort="G")
    c = NS(op="ATOM", name="c", sort="S")
    expr = NS(op="TENSOR", left=c, right=NS(op="SUM", left=b, right=a))
    assert calculus(NS(qtype="NORMAL_FORM", expr=expr)) == "(a:G * c:S) + (b:G * c:S)"
    assert calculus(NS(qtype="TYPE_CHECK", expr=expr)) == "G*S"
    expr.right.left = c
    assert calculus(NS(qtype="TYPE_CHECK", expr=expr)) == "TYPE_ERROR"


def test_topology_conventions_and_unstable_boundary():
    assert (
        topology(NS(qtype="HYBRID_SOUND", c_s=1.0, c_phi=2.0, g=2.0)) == "INSTABILITY"
    )
    assert topology(NS(qtype="SSH_TOPOLOGY", t1=1.0, t2=1.0)) == (
        "CRITICAL_GAP_CLOSING",
        -1.0,
    )
    assert (
        topology(
            NS(qtype="FIBER_BUNDLE", projection_pairs=[(0, 0), (0, 1)], loop_phases=())
        )
        == "DISJOINTNESS_VIOLATION"
    )


def test_converter_edges_and_delayed_credit():
    for value in range(9):
        assert analog(NS(qtype="FLASH_ADC", v_ref=8.0, v_in=value)) == min(7, value)
    assert analog(NS(qtype="HAMMING_ASSOC", probe=3, prototypes=(0, 15))) == -1
    q = NS(qtype="ANALOG_TD0", reward=1.0, alpha=0.5, gamma=1.0, episodes=1)
    assert analog(q) == (0.0, 0.5)
    q.episodes = 2
    assert analog(q) == (0.25, 0.75)


def test_node_and_excitation_controls():
    case = {"frequency": 220, "drive": [0.5, 0.25, 0.1], "phase": [0.1, 0.2, 0.3]}

    def tones(x, even):
        return [waveform(case, half, x, even) for half in (False, True)]

    for x, even in ((0.5, True), (0.25, False)):
        a, b = tones(x, even)
        assert np.array_equal(a, b)
    short, long = tones(0.25, True)
    assert measure(short, 220) == 0
    assert measure(long, 220) == pytest.approx(0.25)


def test_threshold_replays_unseen_measurement_and_rejects_empty_class():
    rows = [{"amplitude": x, "half_wave": x > 0.5} for x in (0, 0.2, 0.8, 1)]
    reader = ResonatorReader.fit(rows)
    restored = ResonatorReader(reader.snapshot())
    assert not restored.predict(0.4) and restored.predict(0.6)
    with pytest.raises(ValueError):
        ResonatorReader.fit(rows[:2])


def test_clean_listening_sample_matches_the_four_phrases():
    with wave.open(io.BytesIO(audio_example())) as w:
        assert w.getframerate() == 8192
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    blocks = [data[i * 9216 : i * 9216 + 8192] for i in range(4)]
    assert np.array_equal(blocks[0], blocks[1])
    assert not np.array_equal(blocks[2], blocks[3])
