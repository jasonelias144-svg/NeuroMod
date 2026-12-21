#!/usr/bin/env python3
"""Break each check in judan_growth.py on purpose and record which checks fail.

Usage (from anywhere): python3 -I judan_breaks.py WORKDIR --parent PATH

Each break changes one recorded figure (a round's manifest, a reconstruction
seed, the parent's recorded hash or the v144 count), or changes what the study
sees in memory (one in-use expert hidden, one slot counted twice, one patch
given an extra expert), then runs judan_growth.py. Every run but the first
should exit nonzero.

The last break changes one replaced expert's values in memory by 0.1%. No count
can see that, so judan_growth.py passes; gemini_crosscheck.py is then run
against its output and should exit nonzero.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import contextlib, copy, importlib.util, io, json, subprocess, sys
from pathlib import Path

sys.dont_write_bytecode = True  # leave no caches beside the study's or Gemini's code

REPO = Path(__file__).resolve().parents[3]
WORK, PARENT = Path(sys.argv[1]), sys.argv[3]
WORK.mkdir(parents=True, exist_ok=True)


def load():
    spec = importlib.util.spec_from_file_location("judan_growth", REPO / "study/judan-growth/judan_growth.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


results = []
def run(name, change=None):
    g = load()
    if change:
        change(g)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = g.main(["judan_growth.py", str(WORK / "out.json"), "--parent", PARENT])
    failed = [k for k, v in json.loads((WORK / "out.json").read_text())["checks"].items() if not v]
    results.append({"break": name, "exit": rc, "failed": failed})
    print(f"{name} | exit={rc} | failed: {failed}", flush=True)


def manifest_change(r, fn):
    def change(g):
        real = g.manifest
        def manifest(rr):
            m = copy.deepcopy(real(rr))
            if rr == r:
                fn(m)
            return m
        g.manifest = manifest
    return change


def fb(m):
    return m["fleet_breakdown"]


def key(m, suffix):
    (k,) = [k for k in fb(m) if k.endswith(suffix) and k.startswith("sparse_moe_12L_")]
    return k


def bump(m, k, d=1):
    fb(m)[k] += d


run("unchanged")
run("round 3's reported transformer +1", manifest_change(3, lambda m: bump(m, key(m, "E_total"))))
run("round 4's reported active per token +1", manifest_change(4, lambda m: bump(m, key(m, "E_active"))))
run("round 5's reported slots in use 160/1200", manifest_change(5, lambda m: fb(m).update(active_expert_slots="160/1200")))
run("round 2's reported total +1", manifest_change(2, lambda m: m.update(combined_trained_parameters=m["combined_trained_parameters"] + 1)))
run("round 6's reported adapter total +1", manifest_change(6, lambda m: bump(m, "adapters_total_params")))
run("round 1's adapter hash zeroed", manifest_change(1, lambda m: fb(m)["adapter_87"].update(sha256="0" * 64)))
run("round 6's reported coder growth +1", manifest_change(6, lambda m: fb(m)["neurogenic_coder_v2"].update(
    total_param_delta=fb(m)["neurogenic_coder_v2"]["total_param_delta"] + 1)))
run("round 6's reported coder size +1", manifest_change(6, lambda m: fb(m)["neurogenic_coder_v2"].update(
    new_params=fb(m)["neurogenic_coder_v2"]["new_params"] + 1)))
run("round 2's patch hash zeroed", manifest_change(2, lambda m: m["verification"].update(sparse_patch_sha256="0" * 64)))
run("round 4's experts per layer read as 100", manifest_change(4, lambda m: fb(m).update(
    {key(m, "E_total").replace("99E", "100E"): fb(m).pop(key(m, "E_total"))})))


def wrong_seed(g):
    real = g.reconstruction_step
    def step(r):
        s = dict(real(r))
        if r == 3:
            s["seed"] += 1
        return s
    g.reconstruction_step = step
run("round 3's seed 148 instead of 147", wrong_seed)


def parent_hash(g):
    g.PARENT_SHA256 = "0" * 64
run("the parent's recorded hash zeroed", parent_hash)


def v144_count(g):
    g.V144["transformer"]["parameters"] += 1
run("v144's counted transformer +1", v144_count)


def hide_expert(g):
    real = g.in_use
    def in_use(w):
        sets = real(w)
        if int(w["meta"][6]) == 97 and sets[0]:  # round 2, after the patch
            sets[0] = set(sorted(sets[0])[:-1])
        return sets
    g.in_use = in_use
run("one in-use expert of round 2 hidden from the comparison", hide_expert)
run("round 2's reported new-expert L2 mean +0.00001", manifest_change(2, lambda m: fb(m).update(
    new_expert_97_w_down_l2_mean=round(fb(m)["new_expert_97_w_down_l2_mean"] + 0.00001, 5))))


def count_one_more(g):
    real = g.slots_in_use
    def slots_in_use(w):
        used, by_layer = real(w)
        return (used + 1, by_layer) if int(w["meta"][6]) == 99 else (used, by_layer)
    g.slots_in_use = slots_in_use
run("one more slot counted in use in round 4", count_one_more)


def patch_change(E, fn):
    """Change the round's patch, as parsed, for the round whose patch has E experts per layer."""
    def change(g):
        real = g.npz
        def npz(raw):
            d = real(raw)
            if "b0_W_gate__idx" in d and int(d["meta"][6]) == E:
                fn(d)
            return d
        g.npz = npz
    return change


def never_opened_expert(d):
    import numpy as np
    d["b0_W_down__idx"] = np.append(d["b0_W_down__idx"], np.int32(94))
    d["b0_W_down__val"] = np.concatenate([d["b0_W_down__val"], d["b0_W_down__val"][:1]], axis=0)
run("a never-opened slot (layer 0, slot 94) given a down-projection in round 3", patch_change(98, never_opened_expert))


def extra_opened(d):
    d["b0_b_router"][94] = 0.0
run("an extra slot opened in round 4 (layer 0, slot 94, bias set to 0)", patch_change(99, extra_opened))


def dormant_bias(d):
    d["b0_b_router"][94] = -20.0
run("a dormant slot's bias changed in round 4 (layer 0, slot 94, to -20)", patch_change(99, dormant_bias))


def dormant_column(d):
    d["b0_W_router"][0, 94] = 0.1
run("a dormant slot's router column given a value of 0.1 in round 4 (layer 0, slot 94)", patch_change(99, dormant_column))


def wrong_slot_opened(d):
    d["b1_b_router"][8], d["b1_b_router"][7] = d["b1_b_router"][7], -40.0
run("layer 1 opening slot 8 instead of slot 7 in round 4", patch_change(99, wrong_slot_opened))


def closed_slot(d):
    d["b0_b_router"][0] = -12.0
run("an open slot closed again in round 6 (layer 0, slot 0, bias -12)", patch_change(101, closed_slot))


def opened_far_from_zero(d):
    d["b0_b_router"][-1] = 0.5
run("round 2's new expert ending with bias 0.5 (layer 0)", patch_change(97, opened_far_from_zero))


def unchanged_expert(g):
    """Round 2 stores one in-use expert of layer 0 exactly as round 1 left it."""
    real, kept = g.npz, {}
    def npz(raw):
        d = real(raw)
        if "b0_W_gate__idx" in d:
            E = int(d["meta"][6])
            if E == 96:
                kept.update({n: (d[f"b0_{n}__idx"].tolist(), d[f"b0_{n}__val"]) for n in ("W_gate", "W_up", "W_down")})
            elif E == 97:
                e = next(x for x in d["b0_W_gate__idx"].tolist() if all(x in kept[n][0] for n in kept))
                for n, (idx1, val1) in kept.items():
                    k2 = d[f"b0_{n}__idx"].tolist().index(e)
                    d[f"b0_{n}__val"][k2] = val1[idx1.index(e)]
        return d
    g.npz = npz
run("one expert stored unchanged in round 2 (layer 0)", unchanged_expert)


def unread_block(g):
    real = g.npz
    def npz(raw):
        d = real(raw)
        if "W2_bottom" in d:
            d["W2_bottom"][0, 0] = 1.0
        return d
    g.npz = npz
run("a nonzero value in round 6's unread coder block", unread_block)


def nudge_expert(d):
    d["b0_W_gate__val"][1] = d["b0_W_gate__val"][1] * 1.001
nudged = WORK / "nudged.json"
g = load(); patch_change(98, nudge_expert)(g)
with contextlib.redirect_stdout(io.StringIO()):
    rc = g.main(["judan_growth.py", str(nudged), "--parent", PARENT])
failed = [k for k, v in json.loads(nudged.read_text())["checks"].items() if not v]
cross = subprocess.run([sys.executable, "-I", "-B", str(REPO / "study/judan-growth/gemini_crosscheck.py"), str(WORK / "cross.json"),
                        "--parent", PARENT, "--work", str(WORK / "cross-work"), "--against", str(nudged)],
                       capture_output=True, text=True)
mismatched = [x["round"] for x in json.loads((WORK / "cross.json").read_text())["rounds"] if not x["matches_judan_growth"]]
results.append({"break": "one replaced expert of round 3 changed by 0.1%", "exit": rc, "failed": failed,
                "crosscheck_exit": cross.returncode, "crosscheck_rounds_mismatched": mismatched})
print(f"one replaced expert of round 3 changed by 0.1% | judan_growth exit={rc} failed: {failed} | "
      f"gemini_crosscheck exit={cross.returncode}, rounds mismatched: {mismatched}", flush=True)
(WORK / "judan_breaks.json").write_text(json.dumps(results, indent=1) + "\n")
