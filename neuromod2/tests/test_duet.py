from neuromod2.duet import DuetReader


def test_feedback_preserves_the_unsigned_reader_and_disambiguates_the_two_rules():
    base = DuetReader({"weights": [2.0]})
    trained = base.expand()
    call = [60, 64, 62, 63]
    echo = [64, 68, 66, 67]
    mirror = [64, 60, 62, 61]
    for instrument, options in (("flute", [mirror, echo]), ("pluck", [echo, mirror])):
        pick = trained.choice(call, options, instrument)
        trained.learn_response(call, options, instrument, pick, pick == 1)
    restored = DuetReader(trained.snapshot())
    assert restored.choice(call, [echo, mirror], "flute") == 0
    assert restored.choice(call, [echo, mirror], "pluck") == 1
    assert restored.choice(call, [mirror, echo], "flute") == 1
    assert base.snapshot() == {"weights": [2.0]}
    assert trained.snapshot()["weights"][0] == 2.0
