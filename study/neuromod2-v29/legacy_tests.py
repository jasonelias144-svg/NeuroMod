"""Verify the original full test runner with v26's missing metadata names supplied in memory."""

import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import neuromod_version as v

v.RELEASE_NAME = "NeuroMod"
v.RELEASE_TAG = "v" + v.__version__
v.BENCHMARK_SUITE_VERSION = "NeuroModLadder-" + v.RELEASE_TAG
v.PROTOCOL_VERSION = "UMMI-v2"
v.LICENSE_SPDX = "Apache-2.0"
import os

os.chdir(root)
runpy.run_path(str(root / "run_all_tests.py"), run_name="__main__")
