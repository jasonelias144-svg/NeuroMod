"""Run the native course, replay the Commons receipts and rebuild or verify the full edition."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED7 = ROOT / "neuromod2/src/neuromod2/rendezvous.json"


def step(name, *args, output=None):
    return subprocess.run(
        [sys.executable, str(HERE / name), *map(str, args)], stdout=output, check=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Verify the existing full edition"
    )
    args = p.parse_args()
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        first, second, states = (
            tmp / n for n in ("first.jsonl", "second.jsonl", "states.jsonl")
        )
        for script, options, reference in (
            ("bench.py", ["--states", first], "results.jsonl"),
            (
                "rendezvous_study.py",
                ["--first", first, "--states", second],
                "rendezvous-results.jsonl",
            ),
        ):
            measured = tmp / reference
            with measured.open("wb") as stream:
                step(script, *options, output=stream)
            if measured.read_bytes() != (HERE / reference).read_bytes():
                raise ValueError(reference + " mismatch")
        states.write_bytes(first.read_bytes() + second.read_bytes())
        trained = next(
            data
            for _, seed, role, data in map(json.loads, second.read_text().splitlines())
            if seed == 7 and role == "rendezvous.consolidated"
        )
        if json.loads(SEED7.read_bytes()) != trained:
            raise ValueError("Default weights differ")
        if not args.check:
            step("freeze.py", states)
        step("verify_states.py", states)
        print(
            "Replayed both rounds. Full ZIP SHA-256",
            hashlib.sha256(
                (ROOT / "packages/NeuroMod2-v20.0.0-full.zip").read_bytes()
            ).hexdigest(),
        )


if __name__ == "__main__":
    main()
