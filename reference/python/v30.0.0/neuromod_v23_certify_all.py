#!/usr/bin/env python3
"""
NeuroMod v23.0.0 — Master End-to-End Release Certifier (Rungs 112–133)
Executes all 5 zero-dependency Rung verification suites, audits 100% coverage of
Rungs 112–133 (22 Rungs total), hashes every suite source + verified JSON output,
and emits a deterministic SHA-256 release certification manifest.

Standard library only. Place in the same directory as the 5 Rung suite scripts and run.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple


SUITES: List[Tuple[str, Tuple[int, ...]]] = [
    ("neuromod_v23_rungs_112_115.py", (112, 113, 114, 115)),
    ("neuromod_v23_rungs_116_118.py", (116, 117, 118)),
    ("neuromod_v23_rungs_119_120_125_131_132.py", (119, 120, 125, 131, 132)),
    ("neuromod_v23_rungs_121_124.py", (121, 122, 123, 124)),
    ("neuromod_v23_rungs_126_133.py", (126, 127, 128, 129, 130, 133)),
]

EXPECTED_RUNGS = tuple(range(112, 134))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    covered_rungs: List[int] = []
    suite_reports: Dict[str, Any] = {}
    all_ok = True

    t0 = time.perf_counter()
    for filename, rungs in SUITES:
        fpath = os.path.join(base_dir, filename)
        if not os.path.exists(fpath):
            all_ok = False
            suite_reports[filename] = {
                "passed": False,
                "error": "missing_script",
                "rungs": list(rungs),
            }
            continue

        file_hash = sha256_file(fpath)
        proc = subprocess.run(
            [sys.executable, fpath],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            parsed = json.loads(proc.stdout)
        except Exception as exc:
            parsed = {"parse_error": str(exc), "stderr": proc.stderr.strip()}

        passed = (proc.returncode == 0) and bool(parsed.get("all_passed", False))
        if not passed:
            all_ok = False
        else:
            covered_rungs.extend(rungs)

        suite_reports[filename] = {
            "passed": passed,
            "rungs": list(rungs),
            "source_sha256": file_hash,
            "gate_count": len(parsed.get("gates", {})) if isinstance(parsed, dict) else 0,
            "result": parsed,
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    sorted_covered = tuple(sorted(set(covered_rungs)))
    missing_rungs = [r for r in EXPECTED_RUNGS if r not in sorted_covered]
    coverage_complete = (sorted_covered == EXPECTED_RUNGS)
    certified = all_ok and coverage_complete

    # Deterministic manifest hash (excludes wall-clock elapsed_ms)
    canonical = json.dumps(
        {
            "version": "NeuroMod v23.0.0",
            "certified": certified,
            "covered_rungs": list(sorted_covered),
            "suites": {
                k: {
                    "passed": v["passed"],
                    "rungs": v["rungs"],
                    "source_sha256": v.get("source_sha256"),
                    "result": v.get("result"),
                }
                for k, v in suite_reports.items()
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    master_manifest_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    summary = {
        "version": "NeuroMod v23.0.0",
        "certified": certified,
        "rungs_covered": len(sorted_covered),
        "rungs_expected": len(EXPECTED_RUNGS),
        "missing_rungs": missing_rungs,
        "elapsed_ms": elapsed_ms,
        "master_manifest_sha256": master_manifest_sha256,
        "suites": {
            k: {
                "passed": v["passed"],
                "rungs": v["rungs"],
                "gate_count": v.get("gate_count", 0),
                "source_sha256": v.get("source_sha256"),
            }
            for k, v in suite_reports.items()
        },
    }
    print(json.dumps(summary, indent=2))
    if not certified:
        raise SystemExit(1)




import unittest


class TestNeuroModV23Certification(unittest.TestCase):
    def test_all_v23_suites_certified(self) -> None:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["certified"])
        self.assertEqual(data["rungs_covered"], 22)

if __name__ == "__main__":
    main()
