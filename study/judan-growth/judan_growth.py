#!/usr/bin/env python3
"""Rebuild Judan's six rounds after v144 and measure how it grew.

Usage (from the repository root):
    python3 study/judan-growth/judan_growth.py OUT.json --parent PATH

PATH is a local copy of v144's stage-0 transformer weights,
golden_414m_v144_weights.npz (687 MB), whose SHA-256 is checked against the one
the parameter count recorded. `fetch_parent.py` streams it from the release.

After v144, the founder and Gemini froze the network's design and let it grow
by learning: each of Gemini's round scripts adds one routed expert to each of
the twelve layers, opens slots, and trains on one record of the project's
history. Each round is stored as a sparse patch
(reference/python/judan/r01 to r06): the dense arrays in full, and only the
routed experts that training changed. Gemini's reconstruction scripts rebuild a
round from the one before: add a zero routed expert (seeded), then overlay the
patch. This script does the same, round by round, and for each round:

Measured, from the weights:
- the patch's bytes and SHA-256, against the round's manifest;
- the transformer's parameters, counted from the rebuilt arrays, and the
  parameters active per token (Gemini's formula), against the manifest;
- the expert slots in use (a routed expert whose down-projection is not all
  zero), against the manifest;
- what the round's training changed: which experts the patch replaced and how
  many of them differ from before, how much the dense arrays moved, and whether
  the new expert left its zero start;
- the round's new adapter, counted under the rule used for v144's adapters,
  with its SHA-256 against the manifest;
- in round 6, the coder's growth, counted from its delta file.

The coder's 242,349,952 parameters and the 86 adapters' 567,503 come from the
v144 count (study/v144-parameter-count/results.json).

It exits nonzero if a check fails.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import glob
import hashlib
import io
import json
import math
import platform
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
JUDAN = ROOT / "reference/python/judan"
PARENT_SHA256 = "85a5f517051b284e444d72785d6fbaa4f0037a50a2c4db4b5355e764cd280db9"
V144 = json.loads((ROOT / "study/v144-parameter-count/results.json").read_text(encoding="utf-8"))
ADAPTER_SETTINGS = ("alpha.npy", "meta.npy")
EXPERT_ARRAYS = ("W_gate", "W_up", "W_down")
DENSE_GROUPS = {
    "attention": ("rms1_g", "W_q", "W_dkv", "rms_kv_g", "W_uk", "W_uv", "W_o"),
    "shared_expert": ("rms2_g", "W_s_gate", "W_s_up", "W_s_down"),
    "router": ("W_router", "b_router"),
}


def sha256(path_or_bytes):
    h = hashlib.sha256()
    if isinstance(path_or_bytes, (bytes, bytearray)):
        h.update(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def joined(paths):
    return b"".join(Path(p).read_bytes() for p in sorted(paths))


def npz(raw):
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    return {k: z[k] for k in z.files}


def manifest(r):
    (p,) = glob.glob(str(JUDAN / f"r0{r}/hf_release_judan_*/judan_*_manifest.json"))
    return json.loads(Path(p).read_text(encoding="utf-8"))


def reconstruction_step(r):
    """The seed, starting bias and base that the round's own reconstruction script uses."""
    (p,) = [q for q in glob.glob(str(JUDAN / f"r0{r}/experiments/judan_developmental/reconstruct_judan_*.py"))
            if "coder" not in q]
    text = Path(p).read_text(encoding="utf-8")
    (seed, bias), = re.findall(r"add_zero_routed_expert\(seed=(\d+), init_bias=(-?[\d.]+)\)", text)
    base = "previous round" if "def reconstruct(prev_path" in text else "v144 stage 0"
    return {"script": str(Path(p).relative_to(ROOT)), "seed": int(seed), "init_bias": float(bias), "base": base}


def add_zero_routed_expert(w, seed, init_bias):
    """Gemini's GoldenJubileeUnifiedTransformer.add_zero_routed_expert, on the arrays."""
    rng = np.random.default_rng(seed)
    D, Fr = int(w["meta"][1]), int(w["meta"][5])
    s_d = 1.0 / math.sqrt(D)
    for i in range(int(w["meta"][8])):
        w[f"b{i}_W_router"] = np.concatenate([w[f"b{i}_W_router"], np.zeros((D, 1), dtype=np.float32)], axis=1)
        w[f"b{i}_b_router"] = np.concatenate([w[f"b{i}_b_router"], np.array([init_bias], dtype=np.float32)], axis=0)
        w[f"b{i}_W_gate"] = np.concatenate([w[f"b{i}_W_gate"], (rng.standard_normal((1, D, Fr)) * s_d).astype(np.float32)], axis=0)
        w[f"b{i}_W_up"] = np.concatenate([w[f"b{i}_W_up"], (rng.standard_normal((1, D, Fr)) * s_d).astype(np.float32)], axis=0)
        w[f"b{i}_W_down"] = np.concatenate([w[f"b{i}_W_down"], np.zeros((1, Fr, D), dtype=np.float32)], axis=0)


def transformer_parameters(w):
    """Gemini's param_count: every array but the settings (meta and coefs)."""
    return sum(int(a.size) for k, a in w.items() if k not in ("meta", "coefs"))


def active_parameters(w):
    """Gemini's active_param_count: all but the routed experts, plus top_k of them per layer."""
    E, top_k, L = int(w["meta"][6]), int(w["meta"][7]), int(w["meta"][8])
    total = transformer_parameters(w)
    for i in range(L):
        routed = sum(int(w[f"b{i}_{n}"].size) for n in EXPERT_ARRAYS)
        total += routed // E * top_k - routed
    return total


def slots_in_use(w):
    L = int(w["meta"][8])
    used = [int(np.count_nonzero(np.any(w[f"b{i}_W_down"] != 0, axis=(1, 2)))) for i in range(L)]
    return sum(used), used


def in_use(w):
    """The in-use routed experts of each layer: those whose down-projection is not all zero."""
    return [set(np.flatnonzero(np.any(w[f"b{i}_W_down"] != 0, axis=(1, 2))).tolist()) for i in range(int(w["meta"][8]))]


def arrays_digest(w):
    """A SHA-256 over every array's name, dtype, shape and bytes, in name order."""
    h = hashlib.sha256()
    for k in sorted(w):
        a = np.ascontiguousarray(w[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}|".encode()); h.update(a.tobytes())
    return h.hexdigest()


def rel_change(new, old):
    return float(np.linalg.norm(new.astype(np.float64) - old) / max(np.linalg.norm(old.astype(np.float64)), 1e-30))


def corr(a, b):
    a = np.asarray(a, dtype=np.float64).ravel(); b = np.asarray(b, dtype=np.float64).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def count_adapter(raw):
    z = zipfile.ZipFile(io.BytesIO(raw))
    counted = 0
    for a in z.infolist():
        arr = np.load(io.BytesIO(z.read(a)), allow_pickle=False)
        if arr.dtype.kind == "f" and a.filename not in ADAPTER_SETTINGS:
            counted += int(arr.size)
    return counted


def round_figures(r, m):
    fb = m["fleet_breakdown"]
    (total_key,) = [k for k in fb if re.fullmatch(r"sparse_moe_12L_\d+E_total", k)]
    (active_key,) = [k for k in fb if re.fullmatch(r"sparse_moe_12L_\d+E_active", k)]
    (share_key,) = [k for k in fb if k.endswith("_routing_share_pct")]
    (l2_key,) = [k for k in fb if k.endswith("_w_down_l2_mean")]
    (adapter_key,) = [k for k in fb if re.fullmatch(r"adapter_\d+", k)]
    used, slots = fb["active_expert_slots"].split("/")
    return {"experts_per_layer": int(total_key.split("_")[3][:-1]), "transformer": fb[total_key],
            "active_per_token": fb[active_key], "slots_in_use": int(used), "expert_slots": int(slots),
            "new_expert_routing_share_pct": fb[share_key], "new_expert_w_down_l2_mean": fb[l2_key],
            "adapters_count": fb["adapters_count"], "adapters_total": fb["adapters_total_params"],
            "adapter": fb[adapter_key], "coder": fb.get("coder_mlp_H14784"),
            "coder_v2": fb.get("neurogenic_coder_v2"), "combined": m["combined_trained_parameters"],
            "growth_delta": m["parameter_growth_delta"], "record": m["record_ingested"]}


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv):
    if len(argv) != 4 or argv[2] != "--parent":
        print("usage: python3 study/judan-growth/judan_growth.py OUT.json --parent PATH", file=sys.stderr)
        return 2
    out_path, parent = Path(argv[1]), Path(argv[3])
    checks, rounds = {}, []
    checks["parent_sha256_matches_record"] = sha256(parent) == PARENT_SHA256
    w = npz(parent.read_bytes())
    stage0 = {"transformer": transformer_parameters(w), "active_per_token": active_parameters(w),
              "slots_in_use": slots_in_use(w)[0], "expert_slots": int(w["meta"][6]) * int(w["meta"][8])}
    checks["parent_counts_match_v144_count"] = (
        stage0["transformer"] == V144["transformer"]["parameters"]
        and stage0["active_per_token"] == V144["expert_anatomy"]["active_per_token_computed"]
        and stage0["slots_in_use"] == V144["expert_anatomy"]["slots_with_nonzero_down_projection"])
    coder = V144["coder"]["parameters"]
    adapters_total, adapters_count = V144["adapters"]["counted_parameters_in_manifest_figure"], V144["adapters"]["adapters_in_manifest_figure"]
    prev_combined = V144["counted_total_86_adapters"]
    stage_used = stage0["slots_in_use"]
    for r in range(1, 7):
        m = manifest(r)
        rep = round_figures(r, m)
        step = reconstruction_step(r)
        v = m["verification"]
        want_bytes = v.get("sparse_patch_bytes", v.get("moe_sparse_patch_bytes"))
        want_sha = v.get("sparse_patch_sha256", v.get("moe_sparse_patch_sha256"))
        raw = joined(glob.glob(str(JUDAN / f"r0{r}/weights/judan_*_r0{r}_sparse_patch.npz.part*")))
        patch = npz(raw)
        row = {"round": r, "record": rep["record"]["filename"], "reconstruction": step,
               "patch": {"bytes": len(raw), "sha256": sha256(raw), "bytes_match_manifest": len(raw) == want_bytes,
                         "sha256_matches_manifest": sha256(raw) == want_sha}}
        # The round as Gemini's script rebuilds it.
        before = {k: a.copy() for k, a in w.items() if not re.fullmatch(r"b\d+_W_(gate|up|down)", k)}
        used_before = in_use(w)
        born = {}  # expert index -> the round that added it
        for rr in rounds:
            born[rr["counted"]["experts_per_layer"] - 1] = rr["round"]
        bias_before = [w[f"b{i}_b_router"].copy() for i in range(int(w["meta"][8]))]
        add_zero_routed_expert(w, step["seed"], step["init_bias"])
        L, E = int(w["meta"][8]), int(w["meta"][6]) + 1
        new_e = E - 1
        seeded_new = {f"b{i}_{n}": w[f"b{i}_{n}"][new_e].copy() for i in range(L) for n in ("W_gate", "W_up")}
        # Each of the three expert arrays names its own replaced experts.
        replaced, differ, by_array = [], 0, {n: 0 for n in EXPERT_ARRAYS}
        array_rel = {n: [] for n in EXPERT_ARRAYS}  # per array, over the experts already in use before the round
        for i in range(L):
            layer = set()
            for n in EXPERT_ARRAYS:
                idx, val = patch[f"b{i}_{n}__idx"], patch[f"b{i}_{n}__val"]
                by_array[n] += len(idx)
                for k, e in enumerate(idx):
                    e = int(e)
                    if not np.array_equal(w[f"b{i}_{n}"][e], val[k]):
                        layer.add(e)
                    if e != new_e and e in used_before[i]:
                        array_rel[n].append(rel_change(val[k], w[f"b{i}_{n}"][e]))
                w[f"b{i}_{n}"][idx] = val
            replaced.append(sorted({int(e) for n in EXPERT_ARRAYS for e in patch[f"b{i}_{n}__idx"]}))
            differ += len(layer)
        dense_keys = [k for k in patch if not (k.endswith("__idx") or k.endswith("__val"))]
        for k in dense_keys:
            w[k] = patch[k]
        # What the round changed. Before training, each round's script opens the new expert and the first
        # dormant slot of each layer (router bias below -1): it sets their bias to 0 and draws a small router
        # column. Opened here means a slot whose bias was below -1 before the round and isn't after it.
        opened = [{int(e) for e in range(new_e + 1)
                   if (bias_before[i][e] < -1.0 if e < new_e else True) and w[f"b{i}_b_router"][e] >= -1.0}
                  for i in range(L)]
        groups = {}
        for g, names in DENSE_GROUPS.items():
            keys = [f"b{i}_{n}" for i in range(L) for n in names]
            if g == "router":
                new = np.concatenate([w[k][..., :new_e].ravel() for k in keys]); old = np.concatenate([before[k].ravel() for k in keys])
            else:
                new = np.concatenate([w[k].ravel() for k in keys]); old = np.concatenate([before[k].ravel() for k in keys])
            groups[g] = {"relative_change": rel_change(new, old), "corr_with_previous": corr(new, old)}
        # The router of the slots already open before the round (bias at least -1, the round scripts' own mask),
        # leaving out the slots opened this round and the dormant ones, whose entries never change.
        open_before = [[e for e in range(new_e) if bias_before[i][e] >= -1.0 and e not in opened[i]] for i in range(L)]
        new = np.concatenate([w[f"b{i}_W_router"][:, open_before[i]].ravel() for i in range(L)])
        old = np.concatenate([before[f"b{i}_W_router"][:, open_before[i]].ravel() for i in range(L)])
        groups["router_columns_of_open_slots"] = {"relative_change": rel_change(new, old), "corr_with_previous": corr(new, old)}
        # Their biases sit near 0, so the change is given in absolute terms. Besides training, every round script
        # adds a hand-written step to these biases after each epoch (apply_triadic_guard_step in round 1).
        db = np.concatenate([w[f"b{i}_b_router"][open_before[i]] - bias_before[i][open_before[i]] for i in range(L)])
        groups["router_biases_of_open_slots"] = {"slots": int(db.size), "rms_change": float(np.sqrt(np.mean(db.astype(np.float64) ** 2))),
                                                 "max_abs_change": float(np.abs(db).max())}
        # The dormant slots: their biases (-12 or -40) never change; their router columns stay near zero.
        dormant = [[e for e in range(new_e) if bias_before[i][e] < -1.0 and e not in opened[i]] for i in range(L)]
        dormant_unchanged = all(np.array_equal(w[f"b{i}_b_router"][dormant[i]], bias_before[i][dormant[i]]) for i in range(L))
        groups["router_columns_of_dormant_slots"] = {
            "slots": sum(len(d) for d in dormant),
            "norm_before": float(np.linalg.norm(np.concatenate([before[f"b{i}_W_router"][:, dormant[i]].ravel() for i in range(L)]))),
            "norm_after": float(np.linalg.norm(np.concatenate([w[f"b{i}_W_router"][:, dormant[i]].ravel() for i in range(L)])))}
        opened_bias_before = sorted({float(bias_before[i][e]) for i in range(L) for e in opened[i] if e < new_e})
        opened_bias_counts = {str(b): sum(1 for i in range(L) for e in opened[i] if e < new_e and float(bias_before[i][e]) == b)
                              for b in opened_bias_before}
        # The scripts open the first dormant slot of each layer; open slots stay open; opened biases end near 0.
        first_dormant_opened = all(sorted(o - {new_e}) == [min(e for e in range(new_e) if bias_before[i][e] < -1.0)]
                                   for i, o in enumerate(opened))
        open_stay_open = all(w[f"b{i}_b_router"][e] >= -1.0 for i in range(L) for e in open_before[i])
        opened_bias_after_max_abs = float(max(abs(float(w[f"b{i}_b_router"][e])) for i in range(L) for e in opened[i]))
        for g, keys in (("embeddings_and_output", ("W_tok", "W_lm", "rms_final_g")),
                        ("prediction_heads", [k for k in w if re.match(r"m\d+_", k)])):
            new = np.concatenate([w[k].ravel() for k in keys]); old = np.concatenate([before[k].ravel() for k in keys])
            groups[g] = {"relative_change": rel_change(new, old), "corr_with_previous": corr(new, old)}
        new_down = np.stack([w[f"b{i}_W_down"][new_e] for i in range(L)])
        new_l2 = [float(np.linalg.norm(w[f"b{i}_W_down"][new_e])) for i in range(L)]
        new_gate_up_rel = float(np.mean([rel_change(w[k][new_e], seeded_new[k]) for k in seeded_new]))
        used, used_by_layer = slots_in_use(w)
        used_after = in_use(w)
        newly_in_use = {"new_expert_opened_this_round": 0, "v144_slot_opened_this_round": 0,
                        "earlier_new_expert_opened_earlier": 0, "v144_slot_opened_earlier": 0, "never_opened": 0}
        for i in range(L):
            for e in used_after[i] - used_before[i]:
                if e in opened[i]:
                    newly_in_use["new_expert_opened_this_round" if e == new_e else "v144_slot_opened_this_round"] += 1
                elif bias_before[i][e] >= -1.0 if e < new_e else False:
                    newly_in_use["earlier_new_expert_opened_earlier" if e in born else "v144_slot_opened_earlier"] += 1
                else:
                    newly_in_use["never_opened"] += 1
        stopped = sum(len(used_before[i] - used_after[i]) for i in range(L))
        opened_count = {"new_experts": sum(new_e in o for o in opened), "older_slots": sum(len(o - {new_e}) for o in opened),
                        "older_slots_from_v144": sum(1 for o in opened for e in o - {new_e} if e not in born)}
        # Gemini's own rule for a slot in use: the down-projection's L2 norm above 1e-6.
        norms = [np.linalg.norm(w[f"b{i}_W_down"].reshape(E, -1), axis=1) for i in range(L)]
        used_gemini = sum(int((n > 1e-6).sum()) for n in norms)
        smallest_in_use = float(min(n[n > 0].min() for n in norms))
        included = [(i, n) for i in range(L) for n in ("W_gate", "W_up") if new_e in patch[f"b{i}_{n}__idx"].tolist()]
        seeded_equal = all(np.array_equal(w[f"b{i}_{n}"][new_e], seeded_new[f"b{i}_{n}"]) for i, n in included)
        # Where training updated the new expert's gate and up projections, how far they moved from the seeded draw:
        # a seed other than Gemini's would leave them about 1.4 apart.
        seeded_rel = max((rel_change(w[f"b{i}_{n}"][new_e], seeded_new[f"b{i}_{n}"]) for i, n in included), default=0.0)
        counted = {"experts_per_layer": E, "transformer": transformer_parameters(w), "active_per_token": active_parameters(w),
                   "slots_in_use": used, "slots_in_use_by_layer": used_by_layer, "expert_slots": E * L}
        counted["arrays_sha256"] = arrays_digest(w)
        row["counted"] = counted
        row["what_training_changed"] = {
            "experts_replaced_by_layer": replaced, "experts_replaced": sum(len(x) for x in replaced),
            "expert_arrays_replaced": by_array, "experts_replaced_that_differ": differ,
            "slots_opened": opened_count, "opened_older_slots_bias_before": opened_bias_counts,
            "opened_slots_bias_after_max_abs": opened_bias_after_max_abs,
            "dormant_router_biases_unchanged": dormant_unchanged,
            "newly_in_use": newly_in_use, "stopped_being_in_use": stopped,
            "slots_in_use_gemini_rule": used_gemini, "smallest_in_use_w_down_l2": smallest_in_use,
            "replaced_equals_in_use": all(set(replaced[i]) == used_after[i] for i in range(L)),
            "replaced_experts_relative_change_median": {n: (float(np.median(v)) if v else None) for n, v in array_rel.items()},
            "replaced_experts_above_1e-5": {n: int(sum(x > 1e-5 for x in v)) for n, v in array_rel.items()},
            "replaced_experts_measured": {n: len(v) for n, v in array_rel.items()},
            "dense": groups,
            "new_expert": {"w_down_nonzero_layers": int(np.count_nonzero(np.any(new_down != 0, axis=(1, 2)))),
                           "w_down_l2_by_layer": new_l2, "w_down_l2_mean": float(np.mean(new_l2)),
                           "w_down_mean_abs": float(np.mean(np.abs(new_down))),
                           "w_gate_up_relative_change_from_seeded_start": new_gate_up_rel,
                           "patch_gate_up_entries_for_new_expert": len(included),
                           "patch_gate_up_equal_to_seeded_start": seeded_equal,
                           "patch_gate_up_max_relative_change_from_seeded_start": seeded_rel,
                           "router_bias_mean": float(np.mean([w[f"b{i}_b_router"][new_e] for i in range(L)]))}}
        # The round's new adapter.
        ad = rep["adapter"]
        (ap,) = glob.glob(str(JUDAN / f"r0{r}/models/neuromod-coder-neurogenic/*.npz"))
        araw = Path(ap).read_bytes()
        a_counted = count_adapter(araw)
        adapters_total += a_counted; adapters_count += 1
        row["adapter"] = {"file": Path(ap).name, "counted_parameters": a_counted, "reported": ad["param_count"],
                          "sha256_matches_manifest": sha256(araw) == ad["sha256"]}
        # The coder: unchanged until round 6, which grows it.
        coder_row = {"parameters_before": coder}
        if rep["coder_v2"]:
            c = rep["coder_v2"]
            draw = joined(glob.glob(str(JUDAN / f"r0{r}/weights/judan_coder_r0{r}_neurogenic_delta.npz.part*")))
            delta = npz(draw)
            float_arrays = {k: a for k, a in delta.items() if a.dtype.kind == "f"}
            added = sum(int(a.size) for a in float_arrays.values())
            old_h = int(delta["old_h"][0])
            unread = delta["W2_bottom"][:, :old_h]  # Gemini's loader reads only W2_bottom[:, old_h:]
            coder_row.update({"w2_bottom_unread_block": {"parameters": int(unread.size), "all_zero": bool(not np.any(unread))}})
            coder_row.update({"delta_file_sha256": sha256(draw), "delta_file_bytes": len(draw),
                              "delta_sha256_matches_manifest": sha256(draw) == c["delta_patch_sha256"],
                              "delta_bytes_match_manifest": len(draw) == c["delta_patch_bytes"],
                              "delta_arrays": {k: list(a.shape) for k, a in delta.items()},
                              "counted_added": added, "reported_added": c["total_param_delta"]})
            coder += added
        coder_row["parameters_after"] = coder
        row["coder"] = coder_row
        total = counted["transformer"] + coder + adapters_total
        row["total"] = {"counted": total, "reported": rep["combined"], "growth_counted": total - prev_combined,
                        "growth_reported": rep["growth_delta"], "adapters_count": adapters_count, "adapters_total": adapters_total}
        row["reported"] = rep
        rows_checks = {
            "patch_matches_manifest": row["patch"]["bytes_match_manifest"] and row["patch"]["sha256_matches_manifest"],
            "experts_per_layer": E == rep["experts_per_layer"] == int(patch["meta"][6]),
            "transformer": counted["transformer"] == rep["transformer"],
            "active_per_token": counted["active_per_token"] == rep["active_per_token"],
            "slots_in_use": used == rep["slots_in_use"] and E * L == rep["expert_slots"],
            "adapter": a_counted == ad["param_count"] and row["adapter"]["sha256_matches_manifest"],
            "adapters_total": adapters_total == rep["adapters_total"] and adapters_count == rep["adapters_count"],
            "total": total == rep["combined"],
            "trained_experts_are_the_in_use_ones": row["what_training_changed"]["replaced_equals_in_use"],
            "new_expert_starts_from_its_seed": bool(included) and seeded_rel < 0.01,
            "two_slots_opened_per_layer": all(len(o) == 2 and new_e in o for o in opened),
            "dormant_router_biases_unchanged": dormant_unchanged,
            "first_dormant_slot_opened": first_dormant_opened,
            "open_slots_stay_open": open_stay_open,
            "opened_biases_end_near_zero": opened_bias_after_max_abs < 0.1,
            "dormant_router_columns_near_zero": groups["router_columns_of_dormant_slots"]["norm_after"] < 1e-5,
            "replaced_experts_all_differ": differ == sum(len(x) for x in replaced),
            "only_opened_slots_come_into_use": newly_in_use["never_opened"] == 0,
            "in_use_rules_agree": used_gemini == used,
            "new_expert_w_down_l2_mean": round(float(np.mean(new_l2)), 5) == rep["new_expert_w_down_l2_mean"],
        }
        if rep["coder_v2"]:
            rows_checks["coder_growth_counted"] = coder_row["counted_added"] == rep["coder_v2"]["total_param_delta"]
            rows_checks["coder_after"] = coder == rep["coder_v2"]["new_params"]
            rows_checks["coder_unread_block_all_zero"] = coder_row["w2_bottom_unread_block"]["all_zero"]
        row["checks"] = rows_checks
        for k, ok in rows_checks.items():
            checks[f"round{r}_{k}"] = ok
        prev_combined = total
        stage_used = used
        rounds.append(row)
        print(f"round {r}: transformer {counted['transformer']:,} (reported {rep['transformer']:,}), "
              f"slots in use {used}/{E * L} (reported {rep['slots_in_use']}), total {total:,} (reported {rep['combined']:,}); "
              f"failed: {[k for k, ok in rows_checks.items() if not ok]}", flush=True)
    result = {"run": {"commit": git_head(), "python": platform.python_version(), "numpy": np.__version__},
              "parent": {"file": parent.name, "sha256_matches_record": checks["parent_sha256_matches_record"], **stage0},
              "rounds": rounds, "checks": checks}
    out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    failed = [k for k, ok in checks.items() if not ok]
    print(json.dumps({"failed": failed, "checks": len(checks)}, indent=1))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
