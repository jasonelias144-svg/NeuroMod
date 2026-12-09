"""Withhold only the diagnostic label; compare the five authored fixes actually executed."""

import argparse
import hashlib
import json
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch


def compare():
    from live_execution_sandbox import LiveExecutionSandbox
    from runtime_error_self_repair_sim import RuntimeSelfRepairEngine
    from sqlite_memory_network import SQLiteMemoryNetwork

    class Recorder(LiveExecutionSandbox):
        def __init__(self):
            super().__init__()
            self.candidates = []

        def execute_python(self, source_code, test_harness="", **kwargs):
            self.candidates.append(
                (kwargs["run_id"], hashlib.sha256(source_code.encode()).hexdigest())
            )
            return super().execute_python(source_code, test_harness, **kwargs)

    results = {}
    for condition in ("visible", "withheld"):
        with tempfile.TemporaryDirectory() as tmp:
            bench = Recorder()
            scope = (
                patch(
                    "runtime_error_self_repair_sim.parse_exception_type",
                    return_value="WithheldDiagnostic",
                )
                if condition == "withheld"
                else nullcontext()
            )
            with scope:
                rep = RuntimeSelfRepairEngine(
                    SQLiteMemoryNetwork(tmp), bench
                ).run_repair_session()
            results[condition] = {
                "drafts_and_retries": bench.candidates,
                "diagnosed": rep["runtime_errors_diagnosed"],
                "passing_repairs": rep["live_repaired_passed"],
                "static_passed_drafts": rep["static_passed_buggy_drafts"],
            }
    assert (
        results["visible"]["drafts_and_retries"]
        == results["withheld"]["drafts_and_retries"]
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("report", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.original.resolve()))
    a.report.write_text(json.dumps(compare(), indent=2, sort_keys=True) + "\n")
