"""Check the requested Python operation and inject a dated contraction into a disposable lineage."""

import argparse
import importlib.util
import itertools
import json
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path


def probe(original):
    sys.path.insert(0, str(original.resolve()))
    from neuromod_coder_cli import cmd_ask
    from studio_telemetry_dashboard_sim import StudioTelemetryReporter

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        shutil.copytree(original / "db_network", root / "db_network")
        r = cmd_ask(
            "Write a Python function that returns the maximum of a list", str(root)
        )
        # Independently exercise only the known built-in average returned for this prompt.
        from live_session_orchestrator_sim import PYTHON_SYNTHESIS_RECIPES

        assert r["code"] == PYTHON_SYNTHESIS_RECIPES["default"][0]
        sample = root / "original_average.py"
        sample.write_text(r["code"])
        spec = importlib.util.spec_from_file_location("original_average", sample)
        recipe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(recipe)
        actual = recipe.safe_average([2, 4, 6])
        path = root / "db_network/apex_command.db"
        with closing(sqlite3.connect(path)) as db, db:
            key = db.execute(
                "SELECT checkpoint_id FROM training_lineage ORDER BY recorded_ts,checkpoint_id LIMIT 1"
            ).fetchone()[0]
            high = db.execute(
                "SELECT max(hidden_neurons)+64 FROM training_lineage"
            ).fetchone()[0]
            db.execute(
                "UPDATE training_lineage SET recorded_ts=0,hidden_neurons=? WHERE checkpoint_id=?",
                (high, key),
            )
            widths = [
                r[0]
                for r in db.execute(
                    "SELECT hidden_neurons FROM training_lineage ORDER BY recorded_ts,checkpoint_id"
                )
            ]
        reported = StudioTelemetryReporter(str(root)).build_report()[
            "monotonic_growth_verified"
        ]
        return {
            "request": "maximum([2,4,6])",
            "expected": 6,
            "returned_value": actual,
            "recipe": r["recipe"],
            "original_passed": r["passed"],
            "independent_passed": actual == 6,
            "synthetic_contraction": {
                "dated_widths": widths,
                "original_report_monotonic": reported,
                "chronological_monotonic": all(
                    a <= b for a, b in itertools.pairwise(widths)
                ),
            },
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    a.report.write_text(json.dumps(probe(a.original), indent=2, sort_keys=True) + "\n")
