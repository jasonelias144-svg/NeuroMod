"""Verify two-voice scores and three decisions per held-out scene using only standard Python."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
SEEDS = (7, 19, 36, 42, 99)
PIN = "b52df02f87ffb42d9ca84b15e22090d98b1ad819"


def recognize(frames, weights, pooled):
    histories = defaultdict(list)
    for voice, pitch in frames:
        key = "mixed" if pooled else voice
        line = histories[key]
        line.append(pitch)
        if len(line) < 4:
            continue
        phrase = line[-4:]
        intervals = [b - a for a, b in zip(phrase, phrase[1:])]
        for name, prototype in weights.items():
            if sum((a - b) ** 2 for a, b in zip(intervals, prototype)) < 0.25:
                yield name, key, phrase


def verify(folder):
    def load(seed, role):
        payload, checksum = db.execute(
            "SELECT data,sha256 FROM states WHERE seed=? AND role=?", (seed, role)
        ).fetchone()
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError((seed, role))
        return json.loads(payload)

    with (
        closing(
            sqlite3.connect(
                (folder / "model.sqlite").resolve().as_uri() + "?immutable=1&mode=ro",
                uri=True,
            )
        ) as db,
        (folder / "ensemble-receipts.jsonl").open() as ledger,
    ):
        assert json.loads(next(ledger)) == {"pin": PIN}
        observed = defaultdict(int)
        examples = 0
        for seed in SEEDS:
            entry = load(seed, "ear.entry")["subjects"]
            grown = load(seed, "counterpoint.grown")["subjects"]
            holdout = load(seed, "ear.holdout")
            scores = load(seed, "counterpoint.scores")
            assert grown["subject"] == entry["subject"]
            checks = defaultdict(lambda: defaultdict(lambda: [0, 0]))
            same_scene = {}
            practice = []
            for trial in load(seed, "counterpoint.trials"):
                q, heard = json.loads(next(ledger))
                answer, reply = json.loads(next(ledger))
                assert q["key"] == answer["key"] == trial["key"]
                assert (
                    q["op"] == "listen"
                    and answer["op"] == "answer"
                    and reply["readback"] == 200
                )
                voices = ("flute", "piano")
                expected_frames = [
                    [v, n] for pair in zip(*q["lanes"]) for v, n in zip(voices, pair)
                ]
                assert heard["frames"] == expected_frames
                assert heard["onsets"] == [i * 30 / heard["bpm"] for i in range(8)]
                assert heard["downbeat"] >= q["now"]
                if "lesson" in trial:
                    line = q["lanes"][voices.index(trial["voice"])]
                    assert (
                        trial["score"] == line
                        and trial["receipt"] == reply
                        and reply["pitches"] == answer["pitches"] == []
                    )
                    practice.append([b - a for a, b in zip(line, line[1:])])
                    examples += 1
                    continue
                assert len(practice) == 3 and all(
                    row == grown["inversion"] for row in practice
                )
                stage, kind = trial["stage"], trial["kind"]
                k = q["key"].rsplit("/", 1)[0]
                assert (q["lanes"], q["now"], q["room"]) == same_scene.setdefault(
                    k, (q["lanes"], q["now"], q["room"])
                )
                assert trial["frames"] == heard["frames"] and trial["room"] == q["room"]
                name, voice, phrase = next(
                    recognize(
                        heard["frames"],
                        entry if stage == "entry" else grown,
                        stage == "mixed",
                    ),
                    (None, None, []),
                )
                played = [n + 5 for n in phrase]
                assert (name, voice) == (trial["heard"], trial["heard_voice"])
                assert trial["reply"] == answer["pitches"] == reply["pitches"] == played
                assert reply["voices"] == trial["voices"] == 2 + bool(played)
                desired = []
                if kind in ("subject", "inversion"):
                    lane = q["lanes"][voices.index(trial["target"])]
                    assert [b - a for a, b in zip(lane, lane[1:])] == grown[kind]
                    desired = [n + 5 for n in lane]
                assert trial["expected"] == desired
                successful = played == desired and (not desired or kind == name)
                checks[stage][kind][0] += int(successful)
                checks[stage][kind][1] += 1
                observed[stage] += int(successful)
            assert len(same_scene) == 48 and checks == scores["by_condition"]
            for label, weights in (("entry", entry), ("grown", grown)):
                successes = sum(
                    [v for _, v, _ in recognize(row["frames"], weights, False)]
                    == row["voices"]
                    for row in holdout
                )
                assert scores["retention"][label] == [successes, len(holdout)]
        assert not ledger.readline()
    return {"practice": examples, "correct_per_240": dict(observed)}


if __name__ == "__main__":
    print(json.dumps(verify(HERE), sort_keys=True))
