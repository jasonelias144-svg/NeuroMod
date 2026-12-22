#!/usr/bin/env python3
"""Extend growth.py from v33 to v43, using the public editions of Gemini's packages.

Usage (from the repository root):
    python3 -I -B study/v144-parameter-count/growth_editions.py OUT.json --editions DIR [--v144]

DIR holds the ten public editions, NeuroMod-v34.0.0-public.zip to
NeuroMod-v43.0.0-public.zip (fetch_editions.py downloads them). Each is checked
against its SHA-256 first. Nothing in them is run: the weights are read with
NumPy, pickle disabled, and the ZIPs only as archives.

Measured, for v34 to v43:
- each coder's (NeurogenicCoderNet's) size and hidden width, its SHA-256
  against its model_config.json, and its count against the config and the shape
  formula;
- whether each version was grown from the one before, compared the way
  growth.py compares v27 to v33 (lineage()), and which earlier version each one
  matches best, from v27 on;
- every other network in each package (the transformers, from v38), counted
  from its arrays, and whether a network carried into a later package is
  byte-identical there.

Reported, from growth_reported.tsv (Gemini's figures in the 014-01 record),
checked against the measured figures:
- each version's coder figure and the width it implies;
- each version's combined total: it equals the coder plus the version's newest
  network, the one first included in that package.

With --v144 it reads v144's coder from the release, as growth.py does, and
compares it with every version from v27 to v43: grown from v43 means v43
matches best on both measures, and what v43 learned after v33 is still there.

It exits nonzero if a check fails.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-22. Codex (AI) first
measured the coders' growth from v33 to v43 (codex-0013); this script reproduces
it with growth.py's own comparison and adds the checks.
"""
import csv
import hashlib
import importlib.util
import io
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSIONS = range(34, 44)
CODER = "models/neuromod-coder-neurogenic/weights_judan_10dan.npz"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


growth = load("growth")
EDITIONS = load("fetch_editions").EDITIONS


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def npz_arrays(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def edition(v, directory):
    """One edition: its SHA-256, its coder's arrays and config, and its other networks."""
    name, _ = EDITIONS[v]
    path = Path(directory) / name
    z = zipfile.ZipFile(path)
    [coder] = [n for n in z.namelist() if n.endswith(CODER)]
    base = coder.rsplit("/", 1)[0]
    raw = z.read(coder)
    networks = {}
    for n in z.namelist():
        if n.startswith(base + "/") and n.endswith("_weights.npz"):
            b = z.read(n)
            a = npz_arrays(b)
            networks[n.rsplit("/", 1)[1]] = {"parameters": int(sum(x.size for x in a.values() if x.dtype.kind == "f")),
                                            "sha256": hashlib.sha256(b).hexdigest()}
    return {"sha256": sha256_file(path), "coder_sha256": hashlib.sha256(raw).hexdigest(),
            "config": json.loads(z.read(base + "/model_config.json")), "arrays": npz_arrays(raw), "networks": networks}


def reported():
    with open(HERE / "growth_reported.tsv", encoding="utf-8") as f:
        rows = csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t")
        return {int(r["version"]): {k: (int(x) if x.isdigit() else x) for k, x in r.items()} for r in rows}


def main(argv):
    if len(argv) < 4 or argv[2] != "--editions":
        print("usage: python3 -I -B growth_editions.py OUT.json --editions DIR [--v144]", file=sys.stderr)
        return 2
    out_path, directory, do_v144 = Path(argv[1]), argv[3], "--v144" in argv[4:]
    rep = reported()
    held = {v: growth.held(v) for v in growth.HELD}
    arrays = {v: held[v]["arrays"] for v in held}
    rows, checks, seen = [], {}, {}
    ed = {v: edition(v, directory) for v in VERSIONS}
    for v in VERSIONS:
        e = ed[v]
        a, cfg = e["arrays"], e["config"]
        h = a["W1"].shape[1]
        n = sum(int(x.size) for x in a.values())
        prev = v - 1
        newest = sorted(k for k in e["networks"] if k not in (ed[prev]["networks"] if prev in ed else {}))
        row = {"version": v, "edition": EDITIONS[v][0], "edition_sha256_matches_release": e["sha256"] == EDITIONS[v][1],
               "coder": {"width": h, "parameters": n, "sha256_matches_config": e["coder_sha256"] == cfg["weights_sha256"],
                         "count_matches_config": n == cfg["param_count"], "count_matches_formula": n == growth.coder_params(h),
                         "float32_finite": all(x.dtype == np.dtype("<f4") and bool(np.isfinite(x).all()) for x in a.values()),
                         "recorded_growth_events": len(cfg.get("growth_events", []))},
               "networks": e["networks"], "newest_networks": newest,
               "grown_from_previous": growth.lineage(a, arrays[prev]),
               "old_columns_corr_by_earlier_version": {
                   str(u): growth.corr(a["W1"][:, :arrays[u]["W1"].shape[1]], arrays[u]["W1"]) for u in sorted(arrays)}}
        r = rep[v]
        newest_count = sum(e["networks"][k]["parameters"] for k in newest)
        row["reported"] = {"coder": r["coder"], "coder_width_implied": r["coder_width_implied"], "combined": r["combined"],
                           "combined_equals_coder_plus_newest_network": r["combined"] == n + newest_count}
        for k, x in e["networks"].items():
            seen.setdefault(k, (v, x["sha256"]))
        row["networks_carried_unchanged"] = all(x["sha256"] == seen[k][1] for k, x in e["networks"].items())
        rows.append(row)
        arrays[v] = a
    links = [r["grown_from_previous"] for r in rows]
    checks["editions_match_release"] = all(r["edition_sha256_matches_release"] for r in rows)
    checks["coder_hashes_match_config"] = all(r["coder"]["sha256_matches_config"] for r in rows)
    checks["coder_counts_match_config_and_formula"] = all(r["coder"]["count_matches_config"] and r["coder"]["count_matches_formula"]
                                                          for r in rows)
    checks["coder_float32_finite"] = all(r["coder"]["float32_finite"] for r in rows)
    widths = [held[33]["arrays"]["W1"].shape[1]] + [r["coder"]["width"] for r in rows]
    checks["coder_widths_grow_by_64"] = all(b - a == 64 for a, b in zip(widths, widths[1:]))
    # The same thresholds as growth.py's held_versions_grown_from_previous.
    checks["each_grown_from_previous"] = all(
        l["W1_old_columns_corr"] > 0.5 and abs(l["W1_new_columns_corr_control"]) < 0.05 and abs(l["W1_old_columns_null"]) < 0.05
        and l["W1_grown_columns_corr"] > 0.5 and abs(l["W1_grown_columns_null"]) < 0.05
        and l["E_change_since_start_corr"] > 0.5 and abs(l["E_change_since_start_null"]) < 0.05
        and l["W1_old_columns_relative_change"] > 0.05
        for l in links)
    checks["each_best_match_is_previous_version"] = all(
        max(r["old_columns_corr_by_earlier_version"], key=r["old_columns_corr_by_earlier_version"].get) == str(r["version"] - 1)
        for r in rows)
    checks["reported_coder_figures_match"] = all(
        r["reported"]["coder"] == r["coder"]["parameters"] and r["reported"]["coder_width_implied"] == r["coder"]["width"] for r in rows)
    checks["reported_totals_are_coder_plus_newest_network"] = all(r["reported"]["combined_equals_coder_plus_newest_network"] for r in rows)
    checks["networks_carried_unchanged"] = all(r["networks_carried_unchanged"] for r in rows)

    def git_head():
        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    result = {"run": {"commit": git_head(), "python": platform.python_version(), "numpy": np.__version__},
              "measured_v34_to_v43": rows, "checks": checks}
    if do_v144:
        a144, pieces_ok = growth.v144_arrays()
        s, E0 = growth.START_WIDTH, growth.E0
        by_u = {}
        for u in sorted(arrays):
            x = {"W1_grown_columns_corr": growth.corr(a144["W1"][:, s:arrays[u]["W1"].shape[1]], arrays[u]["W1"][:, s:]),
                 "E_change_since_start_corr": growth.corr0(a144["E"] - E0, arrays[u]["E"] - E0)}
            if arrays[u]["W1"].shape[1] >= 1152:
                # The same columns for every version from v33 (192 to 1,151), so that the figures compare like
                # with like. This comparison was chosen after looking at the others.
                x["W1_columns_192_to_1151_corr"] = growth.corr(a144["W1"][:, s:1152], arrays[u]["W1"][:, s:1152])
            by_u[u] = x
        v43, v33 = arrays[43], arrays[33]
        h33 = v33["W1"].shape[1]
        dE, dE43 = a144["E"] - v33["E"], v43["E"] - v33["E"]
        dW, dW43 = a144["W1"][:, :h33] - v33["W1"], v43["W1"][:, :h33] - v33["W1"]
        since = {"E_corr": growth.corr0(dE, dE43), "E_null": growth.shuffled_null(dE, dE43),
                 "W1_v33_columns_corr": growth.corr0(dW, dW43), "W1_v33_columns_null": growth.shuffled_null(dW, dW43)}
        g = growth.lineage(a144, v43)
        result["v144"] = {"pieces_match_parts_manifest": pieces_ok, "grown_from_v43": g,
                          "by_version": {str(u): x for u, x in by_u.items()},
                          "change_since_v33_vs_v43_change_since_v33": since}
        later = [u for u in by_u if u >= 33]  # the versions with columns 192 to 1,151
        checks["v144_pieces_match_parts_manifest"] = pieces_ok
        checks["v144_best_match_is_v43"] = all(max(by_u, key=lambda u: by_u[u][k]) == 43
                                               for k in ("W1_grown_columns_corr", "E_change_since_start_corr"))
        checks["v144_carries_what_v43_learned_after_v33"] = (
            since["E_corr"] > 0.1 and abs(since["E_null"]) < 0.05
            and since["W1_v33_columns_corr"] > 0.1 and abs(since["W1_v33_columns_null"]) < 0.05)
        checks["v144_carries_v43_weights"] = (g["W1_grown_columns_corr"] > 0.1 and abs(g["W1_grown_columns_null"]) < 0.05
                                              and abs(g["W1_new_columns_corr_control"]) < 0.05
                                              and g["E_change_since_start_corr"] > 0.3 and abs(g["E_change_since_start_null"]) < 0.05)
        result["v144"]["same_columns_rise_from_v33_to_v43"] = all(
            by_u[b]["W1_columns_192_to_1151_corr"] > by_u[a]["W1_columns_192_to_1151_corr"] for a, b in zip(later, later[1:]))
    out_path.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"checks": checks}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
