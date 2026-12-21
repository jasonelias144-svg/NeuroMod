#!/usr/bin/env python3
"""Check how NeuroMod's coder grew, from the weights this repository holds and Gemini's reported sizes.

Usage (from the repository root):
    python3 study/v144-parameter-count/growth.py OUT.json [--v144]

Measured, from the weights in reference/python/v27.0.0 to v33.0.0:
- each version's coder (NeurogenicCoderNet) size and hidden width, and its
  SHA-256 against the one its model_config.json records;
- whether each version was grown from the one before: the part of its first
  weight matrix (W1) that has the old width, and its embeddings (E), are
  compared with the previous version's. A fresh start would correlate near
  zero; the new columns are compared too, as a control.
With --v144 it reads v144's coder E, W1 and b_out from the release (about 35 MB,
by range requests) and compares them with v27 and v33 the same way.

Reported, from growth_reported.tsv (Gemini's figures for v32 to v144):
- the hidden width each coder figure implies never shrinks, and nor do the
  combined totals;
- the reported figures equal the measured ones where both exist (v32 and v33
  here; v144 from results.json, which count_v144_parameters.py measured).

Each correlation comes with a null: the same correlation with the older
matrix's columns shuffled, which is what no shared weights look like. Every
coder that starts from the default seed (42) shares its starting E and the
first 192 columns of W1, so those are compared as changes since that start,
and the rest of W1 as the columns grown after it. The output biases agree
between any two trained coders, because they follow token frequency, so they
are recorded but not used as evidence.

v144 is also compared with each held version in turn: it must match v33, the
latest, best of all, and what changed between v27 and v33 must still be there.
A coder that carried only an earlier version's weights would match that
version best.

The coder has a 1,024-token vocabulary, 96-wide embeddings over a 6-token
window (576 inputs), two hidden layers of width H and 1,024 outputs, so it has
H*H + 1602*H + 99328 parameters. It exits nonzero if a check fails.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import csv
import hashlib
import importlib.util
import json
import math
import sys
import zipfile
from pathlib import Path

import platform
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELD = range(27, 34)


def coder_params(h):
    return h * h + 1602 * h + 99328


def corr(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.corrcoef(np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel())[0, 1])


def held(v):
    d = ROOT / f"reference/python/v{v}.0.0/models/neuromod-coder-neurogenic"
    p = d / "weights_judan_10dan.npz"
    cfg = json.loads((d / "model_config.json").read_text(encoding="utf-8"))
    z = np.load(p, allow_pickle=False)
    arrays = {k: z[k] for k in z.files}
    return {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "recorded_sha256": cfg["weights_sha256"], "recorded_param_count": cfg["param_count"],
            "recorded_growth_events": len(cfg.get("growth_events", [])), "arrays": arrays}


def seed42_start():
    """The coder's starting E and W1, as NeurogenicCoderNet draws them with its default seed, 42.

    Gemini's code (reference/python/v27.0.0/neurogenic_coder_weights.py, lines 132 to 152) draws
    E (1024 x 96, scale 0.08) and then W1 (576 x 192, Glorot scale) first from
    numpy.random.default_rng(42). Every coder that starts from that seed shares them, so
    correlations of raw E or of W1's first 192 columns partly measure the shared seed, not
    descent. The checks below use what changed after the start instead.
    """
    rng = np.random.default_rng(42)
    E0 = (rng.standard_normal((1024, 96)) * 0.08).astype(np.float32)
    W1_0 = (rng.standard_normal((576, 192)) * math.sqrt(2.0 / (576 + 192))).astype(np.float32)
    return E0, W1_0


E0, W1_0 = seed42_start()
START_WIDTH = W1_0.shape[1]


def shuffled_null(new_block, old, seed=144):
    """The same correlation with the old matrix's columns shuffled: what no shared weights look like."""
    rng = np.random.default_rng(seed)
    axis = 1 if old.ndim == 2 and old.shape[1] > 1 else 0
    perm = rng.permutation(old.shape[axis])
    return corr0(new_block, np.take(old, perm, axis=axis))


def corr0(a, b):
    """corr, with 0 where it is undefined (a matrix that didn't change at all)."""
    c = corr(a, b)
    return 0.0 if c != c else c


def lineage(new, old):
    h = old["W1"].shape[1]
    k = min(h, new["W1"].shape[1] - h)  # how many new columns there are to compare
    block = new["W1"][:, :h]
    s = START_WIDTH
    E_new, E_old = new["E"] - E0, old["E"] - E0
    return {"old_width": h, "new_width": new["W1"].shape[1],
            "W1_old_columns_corr": corr(block, old["W1"]),
            "W1_old_columns_null": shuffled_null(block, old["W1"]),
            # The columns grown after the start (192 onwards). Each growth step draws its new columns from a
            # generator restarted at seed 42, so their starting values depend only on the width; trained
            # versions keep little of that draw (v144 about 0.01 to 0.03), so it is not taken out here.
            "W1_grown_columns_corr": corr(block[:, s:], old["W1"][:, s:]),
            "W1_grown_columns_null": shuffled_null(block[:, s:], old["W1"][:, s:]),
            # The first 192 columns, as changes since the seed-42 start.
            "W1_start_columns_change_corr": corr0(block[:, :s] - W1_0, old["W1"][:, :s] - W1_0),
            "W1_new_columns_corr_control": corr(new["W1"][:, h:h + k], old["W1"][:, :k]),
            "W1_old_columns_relative_change": float(np.linalg.norm(block - old["W1"]) / np.linalg.norm(old["W1"])),
            "E_corr_raw_includes_shared_seed": corr(new["E"], old["E"]),
            "E_change_since_start_corr": corr0(E_new, E_old), "E_change_since_start_null": shuffled_null(E_new, E_old),
            # Any trained coder's output biases follow token frequency, so b_out agrees between unrelated
            # coders too: recorded, but not used as evidence of descent.
            "b_out_corr_not_evidence": corr(new["b_out"], old["b_out"])}


def v144_arrays():
    spec = importlib.util.spec_from_file_location("count", HERE / "count_v144_parameters.py")
    count = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(count)
    sizes = {a["name"]: a["bytes"] for a in json.loads(count.ARTIFACTS.read_text(encoding="utf-8"))}
    w, pieces_ok = count.weight_file("weights_judan_10dan.npz", sizes, json.loads(count.PARTS_MANIFEST.read_text(encoding="utf-8")))
    nz = zipfile.ZipFile(w)
    out = {}
    for a in nz.infolist():
        if a.filename not in ("E.npy", "W1.npy", "b_out.npy"):
            continue
        start = count.data_start(nz, a)
        w.seek(start)
        h = count.npy_header(w.read(4096))
        out[a.filename[:-4]] = count.read_array(w, {"name": a.filename, "shape": list(h["shape"]), "dtype": h["descr"],
                                                   "elements": math.prod(h["shape"]), "_data": start + h["_data_offset"]})
    return out, pieces_ok


def main(argv):
    if len(argv) < 2 or argv[1].startswith("--"):
        print("\n".join(__doc__.strip().splitlines()[2:4]), file=sys.stderr)
        return 2
    out_path, do_v144 = Path(argv[1]), "--v144" in argv[2:]
    checks, measured, prev, all_held = {}, [], None, {}
    for v in HELD:
        x = held(v)
        a = x["arrays"]
        params = sum(int(arr.size) for arr in a.values())
        width = a["W1"].shape[1]
        row = {"version": v, "file": x["path"], "parameters": params, "width": width,
               "sha256_matches_record": x["sha256"] == x["recorded_sha256"],
               "count_matches_record": params == x["recorded_param_count"],
               "count_matches_shape_formula": params == coder_params(width),
               "recorded_growth_events": x["recorded_growth_events"]}
        if prev:
            row["grown_from_previous"] = lineage(a, prev)
            # Which earlier version does it match best? Grown from the one before means that one.
            row["old_columns_corr_by_earlier_version"] = {
                str(u): corr(a["W1"][:, :all_held[u]["W1"].shape[1]], all_held[u]["W1"]) for u in sorted(all_held)}
        measured.append(row)
        prev = a
        all_held[v] = a
    checks["held_hashes_match_record"] = all(r["sha256_matches_record"] for r in measured)
    checks["held_counts_match_record"] = all(r["count_matches_record"] and r["count_matches_shape_formula"] for r in measured)
    checks["held_widths_grow"] = all(b["width"] > a["width"] for a, b in zip(measured, measured[1:]))
    links = [r["grown_from_previous"] for r in measured if "grown_from_previous" in r]
    # The control compares the new columns with the old W1 where there are enough new columns (64 per version here,
    # so it uses the first 64 old columns); a fresh start would look like the control.
    checks["held_versions_grown_from_previous"] = all(
        l["W1_old_columns_corr"] > 0.5 and abs(l["W1_new_columns_corr_control"]) < 0.05 and abs(l["W1_old_columns_null"]) < 0.05
        and l["W1_grown_columns_corr"] > 0.5 and abs(l["W1_grown_columns_null"]) < 0.05
        and l["E_change_since_start_corr"] > 0.5 and abs(l["E_change_since_start_null"]) < 0.05
        and l["W1_old_columns_relative_change"] > 0.05  # changed since the previous version, not an untouched copy
        for l in links)
    # v27, the earliest held version, began from the seed-42 start: its first 192 columns still match it.
    start_match = corr(all_held[27]["W1"][:, :START_WIDTH], W1_0)
    start_null = shuffled_null(all_held[27]["W1"][:, :START_WIDTH], W1_0)
    checks["v27_began_from_seed42_start"] = start_match > 0.3 and abs(start_null) < 0.05
    result_start = {"v27_first_192_columns_corr_with_seed42_start": start_match, "null": start_null,
                    # How much raw E agreement the shared start alone gives: an untrained seed-42 E against v33's.
                    "E_raw_corr_untrained_seed42_with_v33": corr(E0, all_held[33]["E"])}
    checks["held_best_match_is_previous_version"] = all(
        max(r["old_columns_corr_by_earlier_version"], key=r["old_columns_corr_by_earlier_version"].get) == str(r["version"] - 1)
        for r in measured if "old_columns_corr_by_earlier_version" in r)

    reported = []
    with open(HERE / "growth_reported.tsv", encoding="utf-8") as f:
        for r in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"):
            reported.append({k: (int(v) if v.isdigit() else v) for k, v in r.items()})
    widths = [(r["version"], r["coder_width_implied"]) for r in reported if r["coder_width_implied"] != ""]
    totals = [(r["version"], r["combined"]) for r in reported if r["combined"] != ""]
    shrinks = [(a[0], b[0]) for a, b in zip(totals, totals[1:]) if b[1] < a[1]]
    steps = {}
    for (va, ha), (vb, hb) in zip(widths, widths[1:]):
        step = (hb - ha) / (vb - va)
        steps[str(step)] = steps.get(str(step), 0) + 1
    checks["reported_widths_never_shrink"] = all(b[1] >= a[1] for a, b in zip(widths, widths[1:]))
    checks["reported_totals_never_shrink"] = not shrinks
    rep = {r["version"]: r for r in reported}
    held_by_version = {r["version"]: r for r in measured}
    # Where both exist, the reported figures equal the measured ones: v32 and v33 here, and v144 from
    # results.json, which count_v144_parameters.py measured from the release.
    checks["reported_v32_v33_match_measured"] = all(
        rep[v]["coder"] == held_by_version[v]["parameters"] and rep[v]["coder_width_implied"] == held_by_version[v]["width"]
        for v in (32, 33))
    counted = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    checks["reported_v144_matches_measured"] = (rep[144]["coder"] == counted["coder"]["parameters"]
                                                and rep[144]["combined"] == counted["counted_total_86_adapters"])
    checks["reported_v34_continues_held_steps"] = rep[34]["coder_width_implied"] == held_by_version[33]["width"] + 64

    def git_head():
        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    result = {"run": {"commit": git_head(), "python": platform.python_version(), "numpy": np.__version__},
              "seed42_start": result_start,
              "measured_v27_to_v33": measured, "reported": {"versions": len(reported), "with_coder_figure": len(widths),
              "with_total": len(totals), "width_steps_per_version": steps, "totals_that_shrink": shrinks,
              "first": reported[0], "last": reported[-1]}, "checks": checks}
    if do_v144:
        a144, pieces_ok = v144_arrays()
        result["v144"] = {"width": a144["W1"].shape[1], "pieces_match_parts_manifest": pieces_ok,
                          "first_192_columns_corr_with_seed42_start": corr(a144["W1"][:, :START_WIDTH], W1_0),
                          "grown_from_v33": lineage(a144, held(33)["arrays"]),
                          "grown_from_v27": lineage(a144, held(27)["arrays"])}
        # v144 against every held version: grown from v33 means v33 matches best on both measures.
        by_u = {u: (corr(a144["W1"][:, START_WIDTH:all_held[u]["W1"].shape[1]], all_held[u]["W1"][:, START_WIDTH:]),
                    corr0(a144["E"] - E0, all_held[u]["E"] - E0)) for u in sorted(all_held)}
        result["v144"]["by_held_version"] = {str(u): {"W1_grown_columns_corr": w, "E_change_since_start_corr": e}
                                             for u, (w, e) in by_u.items()}
        # What v33 learned after v27: v144's change since v27 against v33's change since v27.
        v27, v33 = all_held[27], all_held[33]
        h27 = v27["W1"].shape[1]
        dE, dE33 = a144["E"] - v27["E"], v33["E"] - v27["E"]
        dW, dW33 = a144["W1"][:, :h27] - v27["W1"], v33["W1"][:, :h27] - v27["W1"]
        since = {"E_corr": corr0(dE, dE33), "E_null": shuffled_null(dE, dE33),
                 "W1_v27_columns_corr": corr0(dW, dW33), "W1_v27_columns_null": shuffled_null(dW, dW33)}
        result["v144"]["change_since_v27_vs_v33_change_since_v27"] = since
        checks["v144_best_match_is_v33"] = all(max(by_u, key=lambda u: by_u[u][i]) == 33 for i in (0, 1))
        checks["v144_carries_what_v33_learned_after_v27"] = (
            since["E_corr"] > 0.1 and abs(since["E_null"]) < 0.05
            and since["W1_v27_columns_corr"] > 0.1 and abs(since["W1_v27_columns_null"]) < 0.05)
        g = result["v144"]["grown_from_v33"]
        checks["v144_pieces_match_parts_manifest"] = pieces_ok
        checks["v144_width_matches_reported"] = result["v144"]["width"] == rep[144]["coder_width_implied"]
        checks["v144_carries_v33_weights"] = (g["W1_grown_columns_corr"] > 0.1 and abs(g["W1_grown_columns_null"]) < 0.05
                                              and abs(g["W1_new_columns_corr_control"]) < 0.05
                                              and g["E_change_since_start_corr"] > 0.3 and abs(g["E_change_since_start_null"]) < 0.05)
    out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"checks": checks, "width_steps_per_version": steps, "totals_that_shrink": shrinks}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
