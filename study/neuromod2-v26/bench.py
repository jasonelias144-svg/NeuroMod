"""Rebuild the rung-145 command cycle against the actual historical coding workload."""

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from neuromod2.circuit_coder import quantum_evidence
from neuromod2.command import CommandPolicy, Evidence
from neuromod2.storage import Memory

HERE = Path(__file__).resolve().parent
PACKAGES = HERE.parents[1] / "packages"
SOURCE = "NeuroMod-v26.0.0.zip"
ZIP = HERE / SOURCE if (HERE / SOURCE).is_file() else PACKAGES / SOURCE
sys.path.insert(0, str(ZIP / ZIP.stem))
import qwen25_coder_command_module as teacher

SEEDS = (7, 19, 36, 42, 99)
CASES = ((3, 1, 2), (), (5, -1, 5, 0, 2))
PARENT = "a96f5c6748ba36a88621d04ca3af7fb1936eb691bcadc7acb77373b6ff4214a6"


def inherited(folder):
    sql = HERE / "model.sqlite"
    if not sql.exists():
        prior = PACKAGES / "NeuroMod2-v25.0.0-full.zip"
        if hashlib.sha256(prior.read_bytes()).hexdigest() != PARENT:
            raise ValueError("Unexpected parent")
        with ZipFile(prior) as z:
            sql = Path(z.extract(prior.stem + "/model.sqlite", folder))
    with closing(
        sqlite3.connect(sql.as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for seed, blob, digest in db.execute(
            "SELECT seed,data,sha256 FROM states WHERE role='exchange.grown' ORDER BY seed"
        ):
            assert hashlib.sha256(blob).hexdigest() == digest
            yield seed, json.loads(blob)


def fixture(backend, task, retry, cases=CASES):
    # This path evaluates only fixed programs supplied by Gemini's deterministic fixture.
    # Live model output takes the separate JSON circuit path.
    if backend.live_loaded or type(backend) is not teacher.Qwen25Coder05BCommandBackend:
        raise ValueError("Only the archived dry-run generator is supported here")
    code = backend.generate_code(task.prompt, task_hint=task, retry_stdlib_only=retry)
    audited = teacher.r136.audit_python_ast_zero_deps(code)[0]
    expected = tuple(tuple(sorted(c)) for c in cases)
    if audited:
        scope = {"__builtins__": {"len": len, "list": list}}
        exec(compile(code, "<original fixed sorting fixture>", "exec"), scope)
        outputs = tuple(tuple(scope[task.expected_fn_name](list(c))) for c in cases)
    else:
        outputs = (None,) * len(cases)
    return Evidence(audited, outputs, expected), hashlib.sha256(
        code.encode()
    ).hexdigest()


def evaluate(model, seed, archive, live, memory, train):
    office = model.director.executive(memory)
    original = teacher.SelfCodingPrimeDirectorV26(archive)
    tasks = teacher.build_coding_workload(seed)
    examples = []
    if train:
        for task in tasks:
            # A one-case canary tests what a single mismatch means. Full holdouts use three.
            e, _ = fixture(original.coder, task, False, ((2, 1),))
            if e.well_formed:
                examples.append([e.readings()["agreement"], e.outputs == e.targets])
        model.learn_agreement(examples)
    rows = []
    for task in tasks:
        oracle = original.execute_self_coding_cycle(task)
        attempts = []
        for retry in (False, True):
            e, digest = fixture(original.coder, task, retry)
            ok, path = model.dispatch(e, office)
            attempts.append(
                {
                    "digest": digest,
                    "misses": -e.readings()["agreement"],
                    "formed": e.well_formed,
                    "accepted": ok,
                    "route": path,
                }
            )
            if ok:
                break
        assert ok == oracle["committed"] and ok == oracle["o3_dispatched"]
        rows.append([task.task_id, attempts])
    quantum = []
    for t in live["tasks"]:
        decisions = []
        for a in t["attempts"]:
            e = quantum_evidence(t["name"], a["response"])
            ok, path = model.dispatch(e, office, context="reversible")
            assert ok == a["passed"] and e.well_formed == a["formed"]
            decisions.append([ok, path])
            if ok:
                break
        quantum.append([t["name"], decisions])
    ranked = []
    for row in json.loads((HERE / "qwen-ranked.json").read_bytes()):
        choice = row["choice"]
        assert choice == max(range(3), key=row["logits"].__getitem__)
        e = quantum_evidence(row["task"], json.dumps(row["options"][choice]))
        ok, path = model.dispatch(e, office, context="reversible")
        assert ok == row["passed"]
        ranked.append([row["task"], row["rotation"], ok, path])
    return examples, rows, quantum, ranked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", type=Path, required=True)
    args = p.parse_args()
    live = json.loads((HERE / "qwen-live.json").read_bytes())
    with (
        TemporaryDirectory() as tmp,
        ZipFile(ZIP) as z,
        args.states.open("w") as output,
    ):
        path = z.extract(ZIP.stem + "/" + teacher.r134.DEFAULT_RECORD_PATH, tmp)
        archive = teacher.r134.ingest_creation_record(path)
        for seed, prior in inherited(tmp):
            model = CommandPolicy(prior)
            with Memory(":memory:") as mem:
                examples, rows, quantum, ranked = evaluate(
                    model, seed, archive, live, mem, True
                )
            stats = {
                "seed": seed,
                "sort_committed": sum(a[-1]["accepted"] for _, a in rows),
                "sort_retries": sum(len(a) > 1 for _, a in rows),
                "live_verified": sum(a[-1][0] for _, a in quantum),
                "live_tasks": len(quantum),
                "ranked_dispatches": ranked,
                "quantum_dispatches": quantum,
            }
            for role, data in (
                ("coder.entry", model.snapshot()),
                ("coder.lessons", examples),
                ("coder.attempts", rows),
                ("coder.scores", stats),
            ):
                print(json.dumps([26, seed, role, data], sort_keys=True), file=output)
            print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
