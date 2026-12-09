"""Validate direct downloads, all roles and all five seeds in each offline edition."""

import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

from neuromod2 import Memory

ROOT = Path(__file__).resolve().parents[2]
# The isolated interpreter has stdlib only. Audit any accidental network use.
OFFLINE = """import runpy,sys
def offline(event,args):
    if event.startswith('socket.'):
        raise AssertionError('unexpected network use: '+event)
sys.addaudithook(offline)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""


def digest(b):
    return hashlib.sha256(b).hexdigest()


def check(level, root):
    name = f"NeuroMod2-v{level}.0.0-full"
    archives = ROOT / "packages"
    with zipfile.ZipFile(archives / (name + ".zip")) as z:
        z.extractall(root)
    d = root / name
    manifest = json.loads((d / "manifest.json").read_bytes())
    for filename, receipt in manifest["files"].items():
        raw = (d / filename).read_bytes()
        assert digest(raw) == receipt["sha256"] and len(raw) == receipt["bytes"]
    sql = d / "model.sqlite"
    before = digest(sql.read_bytes())

    def play(*params):
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    OFFLINE,
                    str(d / "play.py"),
                    *params,
                ],
                cwd=root,
            )
        )

    orig = f"NeuroMod-v{level}.0.0.zip"
    source = f"NeuroMod2-v{level}.0.0.zip"
    assert (d / orig).read_bytes() == (archives / orig).read_bytes() and (
        d / source
    ).read_bytes() == (archives / source).read_bytes()
    spec = importlib.util.spec_from_file_location(
        "offline_loaders", d / "load_models.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    with closing(
        sqlite3.connect(sql.as_uri() + "?immutable=1&mode=ro", uri=True)
    ) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        roles = manifest["roles_per_seed"]
        assert conn.execute("SELECT count(*) FROM states").fetchone() == (
            len(roles) * 5,
        )
        for table in ("states", "documents"):
            for blob, sha in conn.execute(f"SELECT data,sha256 FROM {table}"):
                assert digest(blob) == sha
        for seed in manifest["study_seeds"]:
            models = {k: loader.load(k, seed, sql) for k in roles}
            results = play("--seed", str(seed))
            assert (
                results["sign_on_positive_x"] == models["sign"].predict([1, 0, 0]) == 1
            )
            for c in results["reversed_rule_targets"]:
                assert models["executive.after"].predict(tuple(c)) == 1
            if level >= 2:
                pair = models["radio.before"]
                assert (
                    results["decoded"] == list(pair.hear(pair.send((2, 1)))) == [2, 1]
                )
            if level >= 3:
                from neuromod2.studio import tone

                assert (
                    results["six_cycle_tone"]
                    == models["senses"].read(tone(6)).label
                    == "RESOURCE_SIGNAL"
                )
            if level >= 4:
                import math

                joints = models["embodiment"].joints(0.125, 0, 0, 0, 0)
                assert len(joints) == 8 and all(
                    math.isclose(a, b, abs_tol=1e-12)
                    for a, b in zip(
                        joints,
                        results["joint_targets_at_one_eighth_second"],
                        strict=True,
                    )
                )
            if level >= 5:
                from neuromod2.inquiry import Perspective

                archive = models["perspective.archive"]
                records = archive["raw_and_interpretations"]
                lenses = [Perspective.restore(s) for s in models["perspective.stages"]]
                study = next(
                    r["result"]
                    for r in map(
                        json.loads,
                        (d / "evidence/v5-results.jsonl").read_text().splitlines(),
                    )
                    if r["seed"] == seed and r["rung"] == "spiral"
                )
                assert (
                    sum(
                        lenses[-1].predict(r["x"], r["context"]) == r["target"]
                        for r in archive["forward_evaluation"]
                    )
                    == study["forward"]
                )
                for stage, field in ((0, "first"), (-1, "revisited")):
                    assert (
                        sum(
                            r["predictions"][stage]
                            == archive["past_answer_key"][r["id"]]
                            for r in records
                        )
                        == study[field]
                    )
                for r in records:
                    assert [m.predict(r["x"], r["context"]) for m in lenses] == r[
                        "predictions"
                    ]
                assert (
                    play("--seed", str(seed), "--record", "47")[
                        "successive_interpretations"
                    ]
                    == records[-1]["predictions"]
                )
            if level >= 6:
                import math
                from play import triage_decision

                trained = models["triage"]
                samples = models["triage.cases"]["cases"]
                assert len(samples) == 120
                for sample in samples:
                    for visible in (sample["visible"], sample["full"]):
                        a = trained.decide(visible)
                        b = triage_decision(trained.snapshot(), visible)
                        assert a.keys() == b.keys()
                        assert all(
                            math.isclose(a[k], b[k], abs_tol=1e-12)
                            if k == "confidence"
                            else a[k] == b[k]
                            for k in a
                        )
                    assert trained.decide(sample["full"]) == sample["decision"]
                last = play("--seed", str(seed), "--case", "119")["triage_case"]
                assert (
                    last["id"] == samples[-1]["id"]
                    and last["decision"]["action"] == samples[-1]["decision"]["action"]
                )
            if level >= 7:
                from neuromod2.governance import Council
                from play import council_choice

                model = models["council"].snapshot()
                for key in ("five", "six", "six_no_floor"):
                    audited = key != "five"
                    guarded = key != "six_no_floor"
                    native = Council(model, audited, enforce_floors=guarded)
                    for item in models["council.decisions"]:
                        assert (
                            council_choice(model, item["features"], audited, guarded)
                            == native.decide(item["features"])
                            == item[key]
                        )
                assert (
                    play("--seed", str(seed), "--council-turn", "179")["council"][
                        "turn"
                    ]
                    == 179
                )
            if level >= 8:
                import math
                from play import release_readout

                head = models["release"]
                for probe in models["release.probes"]:
                    answer = release_readout(head.snapshot(), probe["values"])
                    assert math.isclose(
                        answer["estimated_probability"],
                        probe["probability"],
                        abs_tol=1e-12,
                    )
                    assert (
                        answer["ready"] == head.ready(probe["values"]) == probe["ready"]
                    )
                paired = play("--seed", str(seed), "--handoff", "11")["handoff"]
                assert (
                    paired["equipped"]["completed"]
                    and not paired["withdraw_means"]["completed"]
                )
                assert all(
                    len(ledger) == 16 for ledger in models["strategy.memory"].values()
                )
            if level >= 9:
                from play import camera_readout

                head = models["way.evidence"]
                cases = models["way.cases"]
                assert len(cases) == 144
                for item in cases:
                    evidence = item["readings"][: item["reads"]]
                    native = head.posterior(item["story"], evidence, item["prior"])
                    portable = camera_readout(
                        head.snapshot(), item["story"], evidence, item["prior"]
                    )
                    assert all(
                        math.isclose(p, n, abs_tol=1e-12)
                        and math.isclose(n, r, abs_tol=1e-12)
                        for p, n, r in zip(
                            portable, native, item["posterior"], strict=True
                        )
                    )
                    assert max(range(4), key=portable.__getitem__) == item["choice"]
                assert (
                    play("--seed", str(seed), "--camera-case", "143")["camera_case"][
                        "choice"
                    ]
                    == cases[-1]["choice"]
                )
            if level >= 10:
                from play import alert_probability

                model = models["mind.alert"]
                cases = models["mind.alert_cases"]
                assert len(cases) == 400
                for item in cases:
                    for field, ref in (("noisy", "p_first"), ("clear", "p_clear")):
                        a = model.probability(item[field])
                        b = alert_probability(model.snapshot(), item[field])
                        assert math.isclose(a, b, abs_tol=1e-12) and math.isclose(
                            a, item[ref], abs_tol=1e-12
                        )
                final = play("--seed", str(seed), "--alert-case", "399")["alert_case"]
                assert (final["decision"] == "QUARANTINE") == cases[-1]["decision"]
                assert all(len(v) <= 16 for v in models["mind.ledgers"].values())
            if level >= 11:
                from play import bridge_probability

                head = models["opposites.bridge"]
                cases = models["opposites.routes"]
                assert len(cases) == 256
                assert all(len(v) <= 16 for v in models["opposites.ledgers"].values())
                for item in cases:
                    native = head(item["ports"]).item()
                    portable = bridge_probability(head.snapshot(), item["ports"])
                    assert math.isclose(native, portable, abs_tol=1e-12)
                    assert math.isclose(native, item["probability"], abs_tol=1e-12)
                    assert (portable >= 0.5) == item["predicted"] == item["witness"]
                assert (
                    play("--seed", str(seed), "--bridge-case", "255")["route"][
                        "predicted"
                    ]
                    == cases[-1]["witness"]
                )
            if level >= 12:
                from play import feedback_choice

                head = models["dynamics.feedback"]
                rooms = models["dynamics.rehearsals"]
                assert len(rooms) == 128
                for room in rooms:
                    for observed in room["decisions"].values():
                        history = observed["history"]
                        for method in ("adjacent", "phrase"):
                            params = (history, room["probe_gain"], method == "phrase")
                            native = head.choose(*params)
                            portable = feedback_choice(head.snapshot(), *params)
                            assert (
                                native["gain"]
                                == portable["gain"]
                                == observed[method]["gain"]
                            )
                            for vals in zip(
                                native["errors"],
                                portable["errors"],
                                observed[method]["errors"],
                            ):
                                assert all(
                                    math.isclose(vals[0], v, abs_tol=1e-12)
                                    for v in vals
                                )
                last = play(
                    "--seed", str(seed), "--rehearsal", "127", "--noise", "noisy"
                )["rehearsal"]
                assert (
                    last["choices"]["phrase"]["gain"]
                    == rooms[-1]["decisions"]["noisy"]["phrase"]["gain"]
                )
                assert all(len(v) <= 16 for v in models["dynamics.ledgers"].values())
            if level >= 13:
                from play import patch_decision
                from neuromod2.patch import audio_example

                head = models["synthesis.patch"]
                assert (d / "synth-demo.wav").read_bytes() == audio_example()
                for name, rows in models["synthesis.patches"].items():
                    assert len(rows) == (32 if name == "bypass" else 256)
                    for row in rows:
                        native = head.listen(row["narrow"], lambda: row["wide"])
                        portable = patch_decision(
                            head.snapshot(), row["narrow"], row["wide"]
                        )
                        assert native == row["decision"]
                        for field in ("after", "asked"):
                            assert native[field] == portable[field]
                        for field in ("first_score", "final_score"):
                            assert math.isclose(
                                native[field], portable[field], abs_tol=1e-12
                            )
                assert (
                    play("--seed", str(seed), "--patch-case", "1", "--bypass")["patch"][
                        "condition"
                    ]
                    == "bypass"
                )
                assert all(len(v) <= 16 for v in models["synthesis.ledgers"].values())
            if level >= 14:
                head = models["patterns.lantern"]
                assert len(models["patterns.calibration"]["readings"]) == 512
                assert len(models["patterns.trials"]) == 128
                for pair in models["patterns.trials"]:
                    for parts in pair.values():
                        for row in parts.values():
                            for name in ("history", "dial"):
                                assert (
                                    head.predict(row["path"], name == "history")
                                    == row[name]
                                )
                assert all(len(v) <= 16 for v in models["patterns.ledgers"].values())
                subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        str(d / "lantern_replay.py"),
                        "--seed",
                        str(seed),
                        "--pair",
                        "127",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            if level >= 15:
                from neuromod2.resonator import audio_example as resonator_example

                assert (d / "resonators-demo.wav").read_bytes() == resonator_example()
                assert len(models["resonance.calibration"]) == 160
                assert len(models["resonance.trials"]) == 128
                head = models["resonance.reader"]
                for row in models["resonance.trials"]:
                    for name, band in row["bands"].items():
                        assert [head.predict(value) for value in band] == row[
                            "decisions"
                        ][name]
                    for name in ("center", "repeat_center", "odd_only_moved"):
                        assert row["bands"][name][0] == row["bands"][name][1]
                subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        str(d / "resonator_replay.py"),
                        "--seed",
                        str(seed),
                        "--pair",
                        "127",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
            if level >= 16:
                head = models["systems.amplifier"]
                assert len(models["systems.trials"]) == 128
                for trial in models["systems.trials"]:
                    assert (
                        round(head(trial["x"]).item(), 10)
                        == trial["clipped"]["prediction"]
                    )
                portable = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "-I",
                            "-S",
                            str(d / "amplifier_replay.py"),
                            "--seed",
                            str(seed),
                            "--x",
                            "0.37",
                        ]
                    )
                )
                assert abs(portable["output"] - head(0.37).item()) < 1e-12
            if level >= 17:
                model = models["commons.reader"]
                for trial in models["commons.trials"]:
                    if trial["phase"] == "return":
                        assert (
                            model.choice(
                                trial["call"]["notes"],
                                trial["candidates"],
                                trial["call"]["instrument"],
                            )
                            == trial["choice"]
                        )
                assert models["commons.results"]["return"]["answered"] == 64
            if level >= 18:
                for trial in models["errand.walks"]:
                    if trial["phase"] == "return":
                        for role, field in (
                            ("errand.return", "choice"),
                            ("plaza.entry", "entry"),
                        ):
                            assert (
                                models[role].choose(trial["options"], trial["stop"])
                                == trial[field]
                            )
            if level >= 19:
                for trial in models["greeting.trials"]:
                    if trial["phase"] == "return":
                        for role, field in (
                            ("presence.entry", "entry"),
                            ("greeting.coarse", "coarse"),
                            ("greeting.return", "adapted"),
                        ):
                            assert (
                                models[role].choose(trial["slack"], trial["distance"])
                                == trial[field]
                            )
            if level >= 20:
                from neuromod2.rendezvous import Rendezvous

                checkpoints = {
                    key: models[role]
                    for key, role in (
                        ("entry", "timing.entry"),
                        ("warm", "rendezvous.warm"),
                        ("consolidated", "rendezvous.consolidated"),
                    )
                }
                state = checkpoints["warm"].snapshot()
                state["fast"] = [0] * len(state["fast"])
                checkpoints["reset"] = Rendezvous(state)
                for trial in models["rendezvous.trials"]:
                    if trial["phase"] == "return":
                        q = trial["request"]
                        assert (
                            checkpoints[trial["stage"]].wait(
                                q["now"], q["beat"], q["form"]
                            )
                            == q["wait"]
                        )
            if level >= 21:
                for trial in models["survey.trials"]:
                    if trial["phase"] == "return":
                        role = {
                            "entry": "metric.entry",
                            "paced": "survey.paced",
                            "mapped": "survey.mapped",
                        }[trial["stage"]]
                        q = trial["request"]
                        travel = models[role].duration(trial["segments"], q["form"])
                        assert max(0, q["beat"] - q["now"] - travel) == q["wait"]
        if level >= 22:
            subprocess.run(
                [sys.executable, "-I", "-S", str(d / "window_replay.py")], check=True
            )
        if level >= 23:
            subprocess.run(
                [sys.executable, "-I", "-S", str(d / "ensemble_replay.py")], check=True
            )
        if level >= 24:
            subprocess.run(
                [sys.executable, "-I", "-S", str(d / "yard_replay.py")], check=True
            )
        if level >= 25:
            subprocess.run(
                [sys.executable, "-I", "-S", str(d / "exchange_replay.py")], check=True
            )
        if level >= 26:
            subprocess.run(
                [sys.executable, "-I", "-S", str(d / "workbench_replay.py")], check=True
            )
        if level >= 16:
            from architecture import compare

            assert compare(
                archives / f"NeuroMod2-v{level - 1}.0.0-full.zip", sql
            ) == json.loads((d / "architecture-comparison.json").read_bytes())
        if level >= 14:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(d / "sqlite_audit.py"),
                    "--previous",
                    str(archives / f"NeuroMod2-v{level - 1}.0.0-full.zip"),
                ],
                check=True,
            )
        for name, expected in manifest["documents"].items():
            assert (
                digest(
                    conn.execute(
                        "SELECT data FROM documents WHERE name=?", (name,)
                    ).fetchone()[0]
                )
                == expected
            )
    with zipfile.ZipFile(d / orig) as upstream:
        original_weights = upstream.read(
            next(
                k for k in upstream.namelist() if k.endswith("/executive_weights.json")
            )
        )
        assert play("--original") == json.loads(original_weights)
    assert digest(sql.read_bytes()) == before
    # Native v1..v3 resident APIs share the same physical database on a writable copy.
    copy = root / f"scratch-{level}.sqlite"
    copy.write_bytes(sql.read_bytes())
    with Memory(copy) as mem:
        assert mem.load("sign").predict([-1, 0, 0]) == 0
        if level >= 2:
            from neuromod2.radio import RadioPair

            pair = RadioPair.restore(mem.get("radio", "pair"))
            assert pair.hear(pair.send((3, 0))) == (3, 0)
    print(
        f"v{level} full: {5 * len(roles)} role/data records loaded, all stored hashes and original weights checked; stdlib offline inference passed."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for edition in range(1, 27):
            check(edition, Path(tmp))
