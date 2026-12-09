"""Exercise an actual Node-to-Python-to-SQLite transfer and a trusted change to its validator."""

import argparse
import ast
import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path

from neuromod2.package_study import revise

from neuromod2 import telemetry_bridge as bridge


def run():
    real = Path(bridge.__file__)
    module = real.read_text()
    structure = ast.parse(module)
    signatures = sorted(
        n.name for n in structure.body if isinstance(n, ast.FunctionDef)
    )
    assert signatures == ["ingest", "valid_event"]
    samples = [
        {"event_key": f"lamp-{i:02}", "language": "js", "salience": (i // 2) / 12}
        for i in range(24)
    ]
    invalid = [
        {**samples[0], "salience": "0.5"},
        {**samples[1], "salience": True},
        {**samples[2], "language": ""},
    ]

    def valid_rows(check):
        return [r for r in samples + invalid if check(r)]

    sender = real.with_name("desk_contract.cjs")
    wire = subprocess.run(
        ["node", str(sender)],
        input=json.dumps(samples + invalid),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    arrived = json.loads(wire.stdout)
    assert arrived == valid_rows(bridge.valid_event) == samples
    # Improve a private copy of the actual validator with a batch-count helper.
    # Run the supplied consumer on trusted changes; compare prior bytes on rejection.
    candidate = (
        module
        + "\n\ndef count_valid(rows):\n    return sum(valid_event(r) for r in rows)\n"
    )

    def consumer(files):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "desk_candidate.py"
            source.write_text(files["telemetry_bridge"])
            spec = importlib.util.spec_from_file_location("desk_candidate", source)
            candidate = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(candidate)
            return (
                candidate.count_valid(samples + invalid) == 24
                and valid_rows(candidate.valid_event) == arrived
            )

    renamed = revise(
        {"telemetry_bridge": module}, {"telemetry_bridge": candidate}, "desk", consumer
    )
    broken = revise(
        renamed.files,
        {
            "telemetry_bridge": candidate.replace(
                "return sum(valid_event(r) for r in rows)", "return len(rows)"
            )
        },
        "desk",
        consumer,
    )
    assert renamed.accepted and not broken.accepted and broken.files == renamed.files
    assert real.read_text() == module
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "room.sqlite"
        with closing(sqlite3.connect(path)) as db:
            inventory = bridge.ingest(db, arrived)
            assert len(inventory) == 16 and {r[0] for r in inventory} == {
                r["event_key"] for r in samples[8:]
            }
            try:
                bridge.ingest(db, [{**samples[-1], "salience": 0}, invalid[0]])
            except ValueError:
                pass
            else:
                raise AssertionError("Expected rejected batch")
        with closing(sqlite3.connect(path)) as db:
            assert inventory == bridge.ingest(db, [])
    return {
        "sent": len(samples + invalid),
        "forwarded_by_node": len(arrived),
        "persisted_after_reopen": inventory,
        "bad_batch_preserved_previous_rows": True,
        "native_functions_audited": signatures,
        "change_accepted": renamed.accepted,
        "regression_rejected": not broken.accepted,
        "unchanged_source_sha256": hashlib.sha256(module.encode()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.parse_args().report.write_text(json.dumps(run(), indent=2, sort_keys=True) + "\n")
