from __future__ import annotations

import argparse
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from typing import List, Optional

from fractal_benchmark_suite import (
    export_neuromod_release,
    format_markdown_scorecard,
    run_full_benchmark_ladder,
    verify_neuromod_release,
)
from neuromod_version import (
    BENCHMARK_SUITE_VERSION,
    LICENSE_SPDX,
    PROTOCOL_VERSION,
    RELEASE_NAME,
    RELEASE_TAG,
    __version__,
)


def cmd_version() -> int:
    payload = {
        "name": RELEASE_NAME,
        "version": __version__,
        "release_tag": RELEASE_TAG,
        "protocol": PROTOCOL_VERSION,
        "benchmark_suite": BENCHMARK_SUITE_VERSION,
        "license": LICENSE_SPDX,
        "external_dependencies": 0,
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_benchmark(model_id: str, rungs: int, export_dir: str) -> int:
    ladder, exec_o3, policy, rev_rep = run_full_benchmark_ladder(
        model_id=model_id,
        seed=7,
        include_extended=(rungs >= 10),
        include_v2=(rungs >= 17),
        include_v3=(rungs >= 23),
        include_v4=(rungs >= 28),
        include_v5=(rungs >= 35),
        include_v6=(rungs >= 41),
        include_v7=(rungs >= 46),
        include_v8=(rungs >= 51),
        include_v9=(rungs >= 56),
        include_v10=(rungs >= 61),
        include_v11=(rungs >= 66),
        include_v12=(rungs >= 71),
        include_v13=(rungs >= 76),
        include_v14=(rungs >= 81),
        include_v15=(rungs >= 86),
        include_v16=(rungs >= 91),
        include_v17=(rungs >= 96),
        include_v18=(rungs >= 101),
        include_v19=(rungs >= 106),
        include_v20=(rungs >= 111),
        include_v21=(rungs >= 116),
        include_v22=(rungs >= 121),
    )
    print(f"=== {ladder.model_id} ({RELEASE_TAG}) — {len(ladder.rungs)}-Rung Benchmark Ladder ({ladder.elapsed_sec:.2f}s) ===")
    print(format_markdown_scorecard(ladder))
    if export_dir:
        out = export_neuromod_release(export_dir, ladder, exec_o3, policy, rev_rep)
        summary = verify_neuromod_release(out)
        print(f"\nExported & verified HF release at: {out}")
        print(json.dumps(summary, indent=2))
    return 0 if ladder.all_passed else 1


def cmd_verify(release_dir: str) -> int:
    summary = verify_neuromod_release(release_dir)
    print(json.dumps(summary, indent=2))
    return 0 if summary["zero_shot_verified"] else 1


def cmd_test() -> int:
    import run_all_tests
    return run_all_tests.main()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neuromod",
        description=f"{RELEASE_NAME} {RELEASE_TAG} — Zero-Dependency Fractal AI CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", help="Print NeuroMod version and release metadata")

    p_bench = sub.add_parser("benchmark", help="Run the 121-rung (or 96 / 91 / 86 / 81 / 76 / 71 / 66 / 61 / 56 / 51 / 46 / 41 / 35 / 28 / 23 / 17 / 10 / 5-rung) NeuroMod benchmark ladder")
    p_bench.add_argument("--model-id", default="NeuroMod-O3", help="Model ID for release metadata")
    p_bench.add_argument("--rungs", type=int, choices=(5, 10, 17, 23, 28, 35, 41, 46, 51, 56, 61, 66, 71, 76, 81, 86, 91, 96, 101, 106, 111, 116, 121), default=121, help="Number of rungs to run (5, 10, 17, 23, 28, 35, 41, 46, 51, 56, 61, 66, 71, 76, 81, 86, 91, 96, 101, 106, 111, or 116)")
    p_bench.add_argument("--export-dir", default="", help="Optional output directory for HF release export")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums and zero-shot reload of an exported release")
    p_ver.add_argument("release_dir", help="Path to exported NeuroMod release directory")

    sub.add_parser("test", help="Run the complete NeuroMod unittest suite")

    args = parser.parse_args(argv)
    if args.command == "version":
        return cmd_version()
    if args.command == "benchmark":
        return cmd_benchmark(args.model_id, args.rungs, args.export_dir)
    if args.command == "verify":
        return cmd_verify(args.release_dir)
    if args.command == "test":
        return cmd_test()
    return 1


class TestNeuroModCLI(unittest.TestCase):
    def test_cli_version_outputs_valid_v1_metadata(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["version"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["name"], "NeuroMod")
        self.assertEqual(data["version"], __version__)
        self.assertEqual(data["external_dependencies"], 0)


if __name__ == "__main__":
    sys.exit(main())
