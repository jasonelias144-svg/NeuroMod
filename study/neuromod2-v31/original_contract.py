"""Send the same benign JSON events through the original JavaScript and Python contracts."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(root):
    sys.path.insert(0, str(root / "polyglot_bridge"))
    from bridge import PolyglotBridgeStore

    files = root / "polyglot_bridge"
    samples = [
        {"event_key": "v31-lamp", "language": "js", "salience": 0.75},
        {"event_key": "v31-radio", "language": "js", "salience": "0.5"},
        {"event_key": "v31-rest", "language": "", "salience": 0.25},
    ]
    source = (
        (files / "contract.js").read_text()
        + '\nconst fs = require("node:fs"); console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,"utf8")).map(validateEvent)));'
    )
    decisions = json.loads(
        subprocess.run(
            ["node", "-e", source],
            input=json.dumps(samples),
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        ).stdout
    )
    store = PolyglotBridgeStore((files / "schema.sql").read_text())
    try:
        for r in samples:
            store.put_bounded(r["event_key"], r["language"], r["salience"])
        stored = list(
            store.conn.execute(
                "SELECT event_key,language,salience FROM bridge_events ORDER BY event_key"
            )
        )
    finally:
        store.close()
    assert decisions == [True, False, False] and len(stored) == 3
    return {
        "offered": samples,
        "javascript_validator": decisions,
        "python_sqlite_rows": stored,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    a.report.write_text(json.dumps(run(a.original), sort_keys=True, indent=2) + "\n")
