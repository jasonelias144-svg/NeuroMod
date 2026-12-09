"""Rebuild the shipped executive from binary reward and test its exported state."""

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

from bench import AdaptiveTable, ContextMemory, ax_run


def export(path):
    model = AdaptiveTable()
    ax_run(model, 7, False, 80, training=True)
    ax_run(model, 107, True, 100, training=True)
    encoded = json.dumps(model.export(), sort_keys=True, indent=2) + "\n"
    path.write_text(encoded, encoding="utf-8")
    print(hashlib.sha256(encoded.encode()).hexdigest(), flush=True)


def verify(path):
    model = AdaptiveTable.restore(json.loads(path.read_bytes()))
    outputs = []
    symbols = []
    for outer, inner, probe in itertools.product("12", "ABC", "XYZ"):
        memory = ContextMemory(("12", "ABC"))
        for symbol in (outer, inner, probe):
            output = model.predict(memory.observe(symbol))
            outputs.append(output)
            symbols.append(symbol)
        assert output == int(
            (outer, inner, probe) in [("1", "B", "Y"), ("2", "A", "X")]
        )
    actual = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "neuromod2.cli",
            "sequence",
            "--checkpoint",
            str(path),
            *symbols,
        ]
    )
    assert json.loads(actual) == outputs
    print(
        "18/18 reversed-rule probe combinations, fresh-process decisions matched",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if not args.verify_only:
        export(args.path)
    verify(args.path)
