#!/usr/bin/env python3
"""Break each check in growth.py on purpose and record which checks fail.

Usage (from anywhere): python3 -I growth_breaks.py WORKDIR

Each break edits a copy: of growth_reported.tsv in a copied tree, of a held
version's records or arrays, or of v144's arrays (read once from the release,
about 35 MB). Every run but the first should exit nonzero. The last break
edits a copy of the parts manifest and reads v144's coder again.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import contextlib, csv, importlib.util, io, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

REPO, WORK = Path(__file__).resolve().parents[3], Path(sys.argv[1])
WORK.mkdir(parents=True, exist_ok=True)
STUDY = "study/v144-parameter-count"

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

real = load(REPO / STUDY / "growth.py", "growth_real")
HELD = {v: real.held(v) for v in range(27, 34)}
A144, pieces_ok = real.v144_arrays()
assert pieces_ok
E0 = real.E0
rng = np.random.default_rng(2027)

def fresh_like(x):  # fresh random weights with each column's own scale
    return (rng.standard_normal(x.shape) * x.std(axis=0, keepdims=True)).astype(np.float32)

def tsv_edit(path, version, column, fn):
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    head = [l for l in lines if l.startswith("#")]
    rows = list(csv.DictReader((l for l in lines if not l.startswith("#")), delimiter="\t"))
    for r in rows:
        if int(r["version"]) == version:
            r[column] = str(fn(int(r[column])))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    path.write_text("".join(head) + out.getvalue(), encoding="utf-8")

results = []
def run(name, tsv=None, held_mod=None, a144_mod=None):
    t = WORK / "tree"; shutil.rmtree(t, ignore_errors=True); (t / STUDY).mkdir(parents=True)
    for f in ("growth.py", "growth_reported.tsv", "results.json"):
        shutil.copy(REPO / STUDY / f, t / STUDY / f)
    if tsv:
        tsv(t / STUDY / "growth_reported.tsv")
    g = load(t / STUDY / "growth.py", "growth_break")
    def held(v):
        x = dict(HELD[v]); x["arrays"] = {k: a.copy() for k, a in HELD[v]["arrays"].items()}
        if held_mod: held_mod(v, x)
        return x
    def v144():
        a = {k: x.copy() for k, x in A144.items()}
        if a144_mod: a144_mod(a)
        return a, True
    g.held, g.v144_arrays = held, v144
    with contextlib.redirect_stdout(io.StringIO()):
        rc = g.main(["growth.py", str(WORK / "out.json"), "--v144"])
    failed = [k for k, v in json.load(open(WORK / "out.json"))["checks"].items() if not v]
    results.append({"break": name, "exit": rc, "failed": failed})
    print(f"{name} | exit={rc} | failed: {failed}", flush=True)

run("unchanged")
# The reported table
run("v100's reported width set below v99's", tsv=lambda p: tsv_edit(p, 100, "coder_width_implied", lambda x: x - 256))
run("v100's reported total set below v99's", tsv=lambda p: tsv_edit(p, 100, "combined", lambda x: x - 10_000_000))
run("v144's reported total +1", tsv=lambda p: tsv_edit(p, 144, "combined", lambda x: x + 1))
run("v33's reported width +64", tsv=lambda p: tsv_edit(p, 33, "coder_width_implied", lambda x: x + 64))
run("v34's reported width +64", tsv=lambda p: tsv_edit(p, 34, "coder_width_implied", lambda x: x + 64))
run("v144's reported width +128", tsv=lambda p: tsv_edit(p, 144, "coder_width_implied", lambda x: x + 128))
# The held records
def rec_hash(v, x):
    if v == 30: x["recorded_sha256"] = "0" * 64
run("v30's recorded SHA-256 zeroed", held_mod=rec_hash)
def rec_count(v, x):
    if v == 31: x["recorded_param_count"] += 1
run("v31's recorded count +1", held_mod=rec_count)
def no_growth(v, x):  # v30 the same width as v29: v29's arrays, with v29's records
    if v == 30:
        for k in ("arrays", "sha256", "recorded_sha256", "recorded_param_count"):
            x[k] = HELD[29][k] if k != "arrays" else {kk: a.copy() for kk, a in HELD[29]["arrays"].items()}
run("v30 the same as v29 (no growth)", held_mod=no_growth)
# The held arrays
def w29_random(v, x):
    if v == 29: x["arrays"]["W1"] = fresh_like(x["arrays"]["W1"])
run("v29's W1 replaced by random weights", held_mod=w29_random)
def w29_copy(v, x):
    if v == 29:
        h = HELD[28]["arrays"]["W1"].shape[1]; x["arrays"]["W1"][:, :h] = HELD[28]["arrays"]["W1"]
run("v29's W1 old columns an untouched copy of v28's", held_mod=w29_copy)
def v31_from_v29(v, x):
    if v == 31:
        h = HELD[29]["arrays"]["W1"].shape[1]
        x["arrays"]["W1"][:, :h] = HELD[29]["arrays"]["W1"] + 0.01 * fresh_like(HELD[29]["arrays"]["W1"])
        x["arrays"]["E"] = HELD[29]["arrays"]["E"] + 0.01 * fresh_like(HELD[29]["arrays"]["E"])
run("v31 grown from v29, skipping v30", held_mod=v31_from_v29)
def v27_start_random(v, x):
    if v == 27: x["arrays"]["W1"][:, :192] = fresh_like(x["arrays"]["W1"][:, :192])
run("v27's first 192 columns replaced by random weights", held_mod=v27_start_random)
# v144's arrays
def e_untrained(a): a["E"] = E0.copy()
run("v144's E an untrained seed-42 E", a144_mod=e_untrained)
def e_noise(a): a["E"] = (E0 + 0.001 * rng.standard_normal(E0.shape)).astype(np.float32)
run("v144's E the seed-42 start plus a little noise", a144_mod=e_noise)
def grown_random(a): a["W1"][:, 192:] = fresh_like(a["W1"][:, 192:])
run("v144's grown columns replaced by random weights", a144_mod=grown_random)
def e_v27(a): a["E"] = HELD[27]["arrays"]["E"].copy()
run("v144 with v27's E", a144_mod=e_v27)
def e_v30(a): a["E"] = HELD[30]["arrays"]["E"].copy()
run("v144 with v30's E", a144_mod=e_v30)
def only_v27(a):
    a["E"] = HELD[27]["arrays"]["E"].copy(); a["W1"][:, :768] = HELD[27]["arrays"]["W1"]
    a["W1"][:, 768:1152] = fresh_like(a["W1"][:, 768:1152])
run("v144 carrying only v27 (v27's E and W1, random columns 768 to 1,151)", a144_mod=only_v27)
# One piece of v144's coder file: its recorded size +1, in a copied tree that reads the release again.
t = WORK / "tree"; shutil.rmtree(t, ignore_errors=True)
for f in ("growth.py", "count_v144_parameters.py", "growth_reported.tsv", "results.json"):
    (t / STUDY).mkdir(parents=True, exist_ok=True); shutil.copy(REPO / STUDY / f, t / STUDY / f)
(t / "study/v144-original").mkdir(parents=True)
for f in ("artifacts.json", "v144_parts_manifest.json"):
    shutil.copy(REPO / "study/v144-original" / f, t / "study/v144-original" / f)
(t / "reference/python").mkdir(parents=True)
for v in range(27, 34):
    os.symlink(REPO / f"reference/python/v{v}.0.0", t / f"reference/python/v{v}.0.0")
pm = t / "study/v144-original/v144_parts_manifest.json"
d = json.loads(pm.read_text(encoding="utf-8")); d["binaries"][1]["chunks"][2]["size"] += 1; pm.write_text(json.dumps(d), encoding="utf-8")
rc = subprocess.run([sys.executable, "-I", str(t / STUDY / "growth.py"), str(WORK / "out.json"), "--v144"],
                    capture_output=True, text=True).returncode
failed = [k for k, v in json.load(open(WORK / "out.json"))["checks"].items() if not v]
results.append({"break": "one piece of v144's coder: recorded size +1", "exit": rc, "failed": failed})
print(f"one piece of v144's coder: recorded size +1 | exit={rc} | failed: {failed}", flush=True)
json.dump(results, open(WORK / "growth_breaks.json", "w"), indent=1)
shutil.rmtree(WORK / "tree", ignore_errors=True)
