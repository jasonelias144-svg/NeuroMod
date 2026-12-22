#!/usr/bin/env python3
"""Break the checks in growth_editions.py on purpose and record which checks fail.

Usage (from anywhere): python3 -I -B editions_breaks.py EDITIONS_DIR

Each break changes, in memory, what growth_editions.py reads: an edition's
recorded SHA-256, a coder's arrays or config, a network's hash or size, the
networks in a package, a reported figure, or v144's coder (read once from the
release, about 35 MB). Every run but the first should exit nonzero. A last
check gives edition() a wrong recorded SHA-256 and expects it to refuse the
file before opening it.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-22.
"""
import contextlib, copy, importlib.util, io, json, sys, tempfile
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
DIR = sys.argv[1]
SCRIPT = REPO / "study/v144-parameter-count/growth_editions.py"


def load():
    spec = importlib.util.spec_from_file_location("growth_editions", SCRIPT)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


base = load()
ED = {v: base.edition(v, DIR) for v in base.VERSIONS}
A144, PIECES_OK = base.growth.v144_arrays()
rng = np.random.default_rng(2028)
results = []


def run(name, edition_mod=None, reported_mod=None, v144_mod=None, editions_mod=None, v33_mod=None):
    g = load()
    if v33_mod:
        real_v33 = g.v33_package_networks
        def v33_package_networks():
            n = real_v33(); v33_mod(n); return n
        g.v33_package_networks = v33_package_networks
    def edition(v, directory):
        e = copy.deepcopy(ED[v])
        if edition_mod:
            edition_mod(v, e)
        return e
    g.edition = edition
    if reported_mod:
        real = g.reported
        def reported():
            r = real(); reported_mod(r); return r
        g.reported = reported
    if editions_mod:
        g.EDITIONS = copy.deepcopy(g.EDITIONS); editions_mod(g.EDITIONS)
    def v144_arrays():
        a = {k: x.copy() for k, x in A144.items()}
        if v144_mod:
            v144_mod(a)
        return a, PIECES_OK
    g.growth.v144_arrays = v144_arrays
    with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
        out = Path(t) / "out.json"
        rc = g.main(["growth_editions.py", str(out), "--editions", DIR, "--v144"])
        failed = [k for k, v in json.loads(out.read_text())["checks"].items() if not v]
    results.append({"break": name, "exit": rc, "failed": failed})
    print(f"{name} | exit={rc} | failed: {failed}", flush=True)


def only(version, fn):
    return lambda v, e: fn(e) if v == version else None


def fresh_like(x):
    return (rng.standard_normal(x.shape) * x.std(axis=0, keepdims=True)).astype(np.float32)


run("unchanged")
run("v36's recorded edition SHA-256 zeroed", editions_mod=lambda E: E.update({36: (E[36][0], "0" * 64)}))
run("v35's coder SHA-256 in its config zeroed", only(35, lambda e: e["config"].update(weights_sha256="0" * 64)))
run("v38's coder count in its config +1", only(38, lambda e: e["config"].update(param_count=e["config"]["param_count"] + 1)))
run("v36's W1 with one NaN", only(36, lambda e: e["arrays"]["W1"].__setitem__((0, 0), np.nan)))
run("v37 the same as v36 (no growth)", lambda v, e: e.update(arrays=copy.deepcopy(ED[36]["arrays"])) if v == 37 else None)
run("v39's W1 replaced by random weights, as if started again",
    only(39, lambda e: e["arrays"].update(W1=fresh_like(e["arrays"]["W1"]))))
run("v41's old columns an untouched copy of v40's",
    only(41, lambda e: e["arrays"]["W1"].__setitem__((slice(None), slice(0, 1600)), ED[40]["arrays"]["W1"])))
run("v40's reported coder figure +1", reported_mod=lambda r: r[40].update(coder=r[40]["coder"] + 1))
run("v42's reported total +1", reported_mod=lambda r: r[42].update(combined=r[42]["combined"] + 1))
run("v39's total counted with v38's transformer too",
    reported_mod=lambda r: r[39].update(combined=r[39]["combined"] + ED[38]["networks"]["transformer_v38_weights.npz"]["parameters"]))
run("v41's copy of the v38 transformer changed",
    only(41, lambda e: e["networks"]["transformer_v38_weights.npz"].update(sha256="0" * 64)))
run("v42 without the v39 transformer", only(42, lambda e: e["networks"].pop("deep_transformer_v39_weights.npz")))
run("v33's package with a network v34 doesn't have",
    v33_mod=lambda n: n.update({"extra_weights.npz": {"parameters": 1, "sha256": "0" * 64}}))
run("two sets of v40's networks add up to its total (v39's transformer sized as v40's)",
    only(40, lambda e: e["networks"]["deep_transformer_v39_weights.npz"].update(
        parameters=e["networks"]["deep_transformer_v40_weights.npz"]["parameters"])))
run("v144's E replaced by v40's E", v144_mod=lambda a: a.update(E=ED[40]["arrays"]["E"].copy()))
run("v144's E an exact copy of v43's E", v144_mod=lambda a: a.update(E=ED[43]["arrays"]["E"].copy()))
run("v144's E 1.5 times v43's E", v144_mod=lambda a: a.update(E=ED[43]["arrays"]["E"] * np.float32(1.5)))
run("v144's E an untrained seed-42 E", v144_mod=lambda a: a.update(E=base.growth.E0.copy()))
run("v144's grown columns replaced by random weights",
    v144_mod=lambda a: a["W1"].__setitem__((slice(None), slice(192, None)), fresh_like(a["W1"][:, 192:])))


def refused():
    g = load()
    g.EDITIONS = copy.deepcopy(g.EDITIONS)
    g.EDITIONS[36] = (g.EDITIONS[36][0], "0" * 64)
    try:
        g.edition(36, DIR)
    except ValueError as e:
        return "not opened" in str(e)
    return False


ok = refused()
results.append({"break": "edition() given a wrong recorded SHA-256 for v36", "refused": ok})
print(f"edition() given a wrong recorded SHA-256 for v36 | refused: {ok}", flush=True)
