"""Inspect the supplied three private packages without extracting private history into the report."""

import argparse
import hashlib
import io
import json
import lzma
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def sha(b):
    return hashlib.sha256(b).hexdigest()


def inspect(files, replay):
    original, misc, judan = files
    with ZipFile(original) as z:
        cap = json.loads(
            z.read("sandbox_env/v144_full_spiral_origin_capstone_report.json")
        )
        checker = json.loads(z.read("sandbox_env/v144_certification_report.json"))
        missing = [
            p
            for p in (
                "golden_408m_v143_weights.npz",
                "golden_414m_v144_weights.npz",
                "weights_judan_10dan.npz",
            )
            if not any(n.endswith("/" + p) for n in z.namelist())
        ]
        tail = "models/neuromod-coder-neurogenic/inside_full_spiral_origin_ummi_tuner_v144.npz"
        with (
            np.load(io.BytesIO(z.read(tail)), allow_pickle=False) as a,
            np.load(replay / tail, allow_pickle=False) as b,
        ):
            exact = all(np.array_equal(a[k], b[k]) for k in a.files)
            adapter_size = sum(a[k].size for k in a.files)
    with (
        ZipFile(misc) as m,
        ZipFile(judan) as j,
        closing(sqlite3.connect(":memory:")) as db,
        closing(sqlite3.connect(":memory:")) as kernel,
    ):
        db.deserialize(m.read("Misc/neuromod_v144_full_milestone.db"))
        kernel.deserialize(j.read("judan_v144_origin.judan"))
        for c in (db, kernel):
            assert c.execute("pragma integrity_check").fetchone() == ("ok",)
        for raw, h in db.execute(
            "select payload_lzma,sha256 from neural_adapter_weights"
        ):
            assert sha(lzma.decompress(raw)) == h
        for raw, h in kernel.execute("select payload_blob,sha256 from neural_adapters"):
            assert sha(lzma.decompress(raw)) == h
        manifest = json.loads(
            j.read("hf_release_judan_414720579/judan_414720579_manifest.json")
        )
        patch = j.read("models/judan_developmental/stage_01_judan_sparse_patch.npz")
        assert manifest["checkpoints"]["stage_1_sparse_patch_sha256"] == sha(patch)
        db_counts = {
            name: db.execute(f"select count(*) from {name}").fetchone()[0]
            for name in (
                "source_files",
                "neural_adapter_weights",
                "order1_knowledge_nodes",
                "order2_knowledge_nodes",
                "order3_knowledge_nodes",
                "apex_knowledge_nodes",
            )
        }
        kernel_counts = {
            name: kernel.execute(f"select count(*) from {name}").fetchone()[0]
            for name in (
                "knowledge_nodes",
                "knowledge_edges",
                "neural_adapters",
                "lineage_log",
            )
        }
    return {
        "certificate_archived_passes": sum(r["passed"] for r in checker["suites"]),
        "capstone_reported_params": cap["combined_trained_neural_params"],
        "original_missing_checkpoints": missing,
        "milestone_db_rows": db_counts,
        "judan_kernel_rows": kernel_counts,
        "stage1_patch_sha256": sha(patch),
        "stage1_requires_base_sha256": manifest["checkpoints"][
            "stage_0_baseline_sha256"
        ],
        "v144_adapter_params": adapter_size,
        "v144_adapter_replay_exact": exact,
        "observed_experts_with_nonzero_usage_in_archived_sample": sum(
            x > 0 for x in cap["transformer"]["routing"]["routed_expert_usage"]
        ),
        "archived_mlp_fp32_passed": cap["mlp"]["precision_telemetry"]["fp32"]["passed"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packages", type=Path, nargs=3)
    p.add_argument("replay", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(
        json.dumps(inspect(a.packages, a.replay), indent=2, sort_keys=True) + "\n"
    )
