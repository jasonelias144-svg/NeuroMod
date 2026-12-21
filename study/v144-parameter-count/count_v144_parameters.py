#!/usr/bin/env python3
"""Count NeuroMod v144's parameters from the published weights, without downloading them.

Usage (from the repository root):
    python3 study/v144-parameter-count/count_v144_parameters.py OUT.json [--hash] [--experts] [--cache DIR]

The two full-weight files of the v144 original edition (the 12-block
mixture-of-experts transformer, `golden_414m_v144_weights.npz`, and the
14,784-wide coder, `weights_judan_10dan.npz`) are split across twelve of the
sixteen release ZIPs. Each split piece is stored uncompressed inside its ZIP. This
script reads, through HTTP range requests only:

1. each release ZIP's directory, to find where its piece of the weight file starts;
2. the weight file's own ZIP directory, from the joined pieces;
3. the header of every array in it (shape and dtype).

It sums the element counts, and checks each piece's part number and size
against `study/v144-original/v144_parts_manifest.json`. Then it counts the
adapters from the milestone database in this repository
(`packages/v144-original/neuromod_v144_full_milestone.db`), from each adapter's
own arrays, under one rule (float arrays, leaving out `alpha.npy`, a single
LoRA scaling value, and `meta.npy`), checks each count against the size
recorded beside it, and checks each payload against its recorded SHA-256.

With `--hash` it also streams both weight files through SHA-256 (about 1.7 GB
of download, nothing written to disk) and compares them with the recorded
checkpoints. With `--experts` it reads the transformer's router biases and its
routed experts' down-projections (about 225 MB of download) and counts the
experts whose down-projection is all zeros. It exits nonzero if any check fails.

Needs Python 3.9+ and curl. CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import ast
import hashlib
import io
import json
import lzma
import math
import sqlite3
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "https://github.com/jasonelias144-svg/NeuroMod/releases/download/v144-original-20261209/"
ARTIFACTS = ROOT / "study" / "v144-original" / "artifacts.json"
DB = ROOT / "packages" / "v144-original" / "neuromod_v144_full_milestone.db"
WEIGHTS = {
    "golden_414m_v144_weights.npz": {
        "parts": [f"NeuroMod-v144.{n}.0.zip" for n in range(1, 6)],
        "recorded_sha256": "85a5f517051b284e444d72785d6fbaa4f0037a50a2c4db4b5355e764cd280db9",
        "recorded_in": "reference/python/judan/r00/experiments/judan_developmental/developmental_ledger.json (stage 0)",
        "non_parameter_arrays": ["meta.npy", "coefs.npy"],
    },
    "weights_judan_10dan.npz": {
        "parts": [f"NeuroMod-v144.{n}.0.zip" for n in range(6, 13)],
        "recorded_sha256": "680a6bd7437439313feb30a29a9c93e302d60cd188c5e47c04b0cc8700767733",
        "recorded_in": "study/judan-commons/full-parent-parity.json (v144_coder)",
        "non_parameter_arrays": [],
    },
}
# The manifest's adapter figure (86 adapters) leaves out these two of the 88 adapter files.
# The manifest names no adapters. These two are inferred: they are the only pair
# of the 88 whose recorded sizes leave the manifest's 567,503, and no single file
# or set of three does.
MANIFEST_ADAPTERS_LEFT_OUT = ["lora_python_algo_v45.npz", "lora_security_audit_v45.npz"]
# Adapter arrays that hold settings, not parameters.
ADAPTER_SETTINGS = {"alpha.npy", "meta.npy"}
PARTS_MANIFEST = ROOT / "study" / "v144-original" / "v144_parts_manifest.json"
CONFIG = ROOT / "reference/python/v144.0.0/hf_release_v144/config.json"
LEDGER = ROOT / "reference/python/judan/r00/experiments/judan_developmental/developmental_ledger.json"
MANIFEST = ROOT / "reference/python/judan/r00/hf_release_judan_414720579/judan_414720579_manifest.json"


CACHE_DIR = None  # set by --cache DIR: small blocks are kept on disk, so a rerun makes few requests


def fetch(url, a, b):
    """Bytes a..b of url, by one HTTP range request, retried up to four times."""
    for attempt in range(5):
        run = subprocess.run(["curl", "-sSL", "--fail", "-r", f"{a}-{b}", url], capture_output=True)
        if run.returncode == 0 and len(run.stdout) == b - a + 1:
            return run.stdout
        time.sleep(2 ** attempt)
    raise IOError(f"could not read {url} bytes {a}-{b} (curl exit {run.returncode})")


class Remote(io.RawIOBase):
    """A seekable view of a remote file, read in cached blocks by HTTP range requests."""

    def __init__(self, url, size, block=1 << 16):
        self.url, self.size, self.pos, self.block, self.cache = url, size, 0, block, {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _get(self, i):
        if i not in self.cache:
            a = i * self.block
            b = min(self.size, a + self.block) - 1
            disk = CACHE_DIR / f"{self.url.rsplit('/', 1)[-1]}.{a}-{b}" if CACHE_DIR else None
            if disk and disk.exists() and disk.stat().st_size == b - a + 1:
                data = disk.read_bytes()
            else:
                data = fetch(self.url, a, b)
                if disk:
                    disk.write_bytes(data)
            self.cache[i] = data
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n >= 1 << 20:  # a large read: one request, not cached
            data = fetch(self.url, self.pos, self.pos + n - 1)
            self.pos += n
            return data
        out = bytearray()
        while n > 0:
            i, o = divmod(self.pos, self.block)
            chunk = self._get(i)[o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


class Joined(io.RawIOBase):
    """Several (file, start, length) windows read as one file."""

    def __init__(self, windows):
        self.windows, self.size, self.pos = windows, sum(w[2] for w in windows), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out, base = bytearray(), 0
        for f, start, length in self.windows:
            if n > 0 and base <= self.pos < base + length:
                take = min(n, base + length - self.pos)
                f.seek(start + self.pos - base)
                d = f.read(take)
                out += d
                self.pos += len(d)
                n -= len(d)
            base += length
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def data_start(zf, info):
    zf.fp.seek(info.header_offset)
    head = zf.fp.read(30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    return info.header_offset + 30 + name_len + extra_len


def npy_header(raw):
    """The header dict of an .npy array, with "_data_offset" added: where its data starts."""
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy array")
    if raw[6] == 1:
        hlen, base = struct.unpack("<H", raw[8:10])[0], 10
    else:
        hlen, base = struct.unpack("<I", raw[8:12])[0], 12
    h = ast.literal_eval(raw[base:base + hlen].decode("latin1"))
    h["_data_offset"] = base + hlen
    return h


def weight_file(name, sizes, parts_manifest):
    (binary,) = [b for b in parts_manifest["binaries"] if b["target"].endswith("/" + name)]
    expected = {c["zip_part"]: c for c in binary["chunks"]}
    windows, pieces_ok = [], True
    for asset in WEIGHTS[name]["parts"]:
        f = Remote(RELEASE + asset, sizes[asset])
        zf = zipfile.ZipFile(f)
        (piece,) = [i for i in zf.infolist() if i.filename.startswith(f"weight_parts/{name}.part")]
        if piece.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{asset}: the weight piece is compressed")
        want = expected.get(int(asset.split(".")[1]))
        if not want or not piece.filename.endswith(want["chunk"]) or piece.file_size != want["size"]:
            pieces_ok = False
        windows.append((f, data_start(zf, piece), piece.file_size))
    joined = Joined(windows)
    return joined, pieces_ok and joined.size == binary["size"]


def read_array(w, a):
    """An array's values from the joined weight file, for small arrays and down-projections."""
    import numpy as np  # only --experts and the settings read need NumPy
    if a["dtype"] not in ("<f4", "<i8") or a.get("fortran_order"):
        raise ValueError(f"unexpected layout for {a['name']}")
    w.seek(a["_data"])
    raw = w.read(a["elements"] * np.dtype(a["dtype"]).itemsize)
    return np.frombuffer(raw, dtype=a["dtype"]).reshape(a["shape"])


def count_weights(name, sizes, parts_manifest, do_hash):
    w, pieces_ok = weight_file(name, sizes, parts_manifest)
    nz = zipfile.ZipFile(w)
    arrays = []
    for a in nz.infolist():
        if a.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{name}/{a.filename} is compressed")
        start = data_start(nz, a)
        w.seek(start)
        h = npy_header(w.read(4096))
        arrays.append({"name": a.filename, "shape": list(h["shape"]), "dtype": h["descr"],
                       "elements": math.prod(h["shape"]), "fortran_order": h["fortran_order"],
                       "_data": start + h["_data_offset"]})
    skip = set(WEIGHTS[name]["non_parameter_arrays"])
    params = sum(a["elements"] for a in arrays if a["name"] not in skip)
    out = {"file": name, "bytes": w.size, "pieces_match_parts_manifest": pieces_ok, "arrays": len(arrays),
           "dtypes": sorted({a["dtype"] for a in arrays}),
           "non_parameter_arrays": {a["name"]: a["elements"] for a in arrays if a["name"] in skip},
           "parameters": params,
           "array_list": [{k: v for k, v in a.items() if not k.startswith("_") and k != "fortran_order"} for a in arrays],
           "recorded_sha256": WEIGHTS[name]["recorded_sha256"], "recorded_in": WEIGHTS[name]["recorded_in"]}
    out["_joined"], out["_arrays"] = w, {a["name"]: a for a in arrays}
    if do_hash:
        digest = hashlib.sha256()
        for f, start, length in w.windows:
            proc = subprocess.Popen(["curl", "-sSL", "--fail", "--retry", "4", "-r", f"{start}-{start + length - 1}", f.url],
                                    stdout=subprocess.PIPE)
            for chunk in iter(lambda: proc.stdout.read(1 << 20), b""):
                digest.update(chunk)
            if proc.wait() != 0:
                raise IOError(f"download failed: {f.url}")
        out["sha256"] = digest.hexdigest()
        out["sha256_matches_record"] = out["sha256"] == out["recorded_sha256"]
    return out


def count_adapters():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = con.execute("SELECT filename, kind, param_count, sha256, payload_lzma FROM neural_adapter_weights").fetchall()
    adapters = []
    for filename, kind, recorded, sha, payload in rows:
        if kind != "adapter_npz":
            continue
        raw = lzma.decompress(payload)
        z = zipfile.ZipFile(io.BytesIO(raw))
        counted = settings = 0
        for a in z.infolist():
            h = npy_header(z.read(a))
            n = math.prod(h["shape"])
            if h["descr"] in ("<f2", "<f4", "<f8") and a.filename not in ADAPTER_SETTINGS:
                counted += n
            else:
                settings += n
        adapters.append({"file": filename, "recorded_param_count": recorded, "counted_parameters": counted,
                         "count_matches_record": counted == recorded, "setting_values": settings,
                         "sha256_ok": hashlib.sha256(raw).hexdigest() == sha})
    in_manifest = [a for a in adapters if a["file"] not in MANIFEST_ADAPTERS_LEFT_OUT]
    return {"adapter_files": len(adapters), "counting_rule": "float arrays, leaving out alpha.npy and meta.npy",
            "all_payload_hashes_ok": all(a["sha256_ok"] for a in adapters),
            "all_counts_match_record": all(a["count_matches_record"] for a in adapters),
            "counted_parameters_all": sum(a["counted_parameters"] for a in adapters),
            "recorded_param_count_all": sum(a["recorded_param_count"] for a in adapters),
            "manifest_left_out_inferred": MANIFEST_ADAPTERS_LEFT_OUT,
            "adapters_in_manifest_figure": len(in_manifest),
            "counted_parameters_in_manifest_figure": sum(a["counted_parameters"] for a in in_manifest),
            "recorded_param_count_in_manifest_figure": sum(a["recorded_param_count"] for a in in_manifest),
            "adapters": adapters}


def expert_anatomy(transformer):
    """Routed experts whose down-projection is all zeros, and their router biases."""
    import numpy as np
    w, arrays = transformer["_joined"], transformer["_arrays"]
    meta = read_array(w, arrays["meta.npy"]).tolist()
    blocks = len([n for n in arrays if n.endswith("_W_down.npy") and n.startswith("b")])
    experts = arrays["b0_W_down.npy"]["shape"][0]
    top_k = meta[7]  # the stored top-k; meta[6] and meta[8] repeat experts and blocks
    if meta[6] != experts or meta[8] != blocks:
        raise ValueError("meta.npy disagrees with the array shapes")
    per_block, live_bias_max, dormant_bias_max, zero_gate_or_up = [], None, None, 0
    for b in range(blocks):
        down = read_array(w, arrays[f"b{b}_W_down.npy"]).reshape(experts, -1)
        bias = read_array(w, arrays[f"b{b}_b_router.npy"]).reshape(experts)
        live = np.abs(down).max(axis=1) > 0
        per_block.append(int(live.sum()))
        if live.any():
            m = float(bias[live].min())
            live_bias_max = m if live_bias_max is None else min(live_bias_max, m)
        if (~live).any():
            m = float(bias[~live].max())
            dormant_bias_max = m if dormant_bias_max is None else max(dormant_bias_max, m)
    per_expert = sum(arrays[f"b0_{n}.npy"]["elements"] for n in ("W_gate", "W_up", "W_down")) // experts
    slots, live_total = blocks * experts, sum(per_block)
    routed = blocks * experts * per_expert
    outside_routed = transformer["parameters"] - routed
    return {"meta": meta, "blocks": blocks, "experts_per_block": experts, "top_k": top_k,
            "expert_slots": slots, "slots_with_nonzero_down_projection": live_total,
            "slots_with_all_zero_down_projection": slots - live_total,
            "live_slots_per_block": per_block,
            "lowest_router_bias_of_a_live_slot": live_bias_max,
            "highest_router_bias_of_a_zero_slot": dormant_bias_max,
            "parameters_per_expert": per_expert,
            "parameters_in_zero_down_projection_slots": (slots - live_total) * per_expert,
            "active_per_token_computed": outside_routed + blocks * top_k * per_expert,
            "active_per_token_note": "computed from shapes and the stored top-k; routing not run"}


def run_info():
    def out(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    curl = out(["curl", "--version"])
    return {"commit": out(["git", "rev-parse", "HEAD"]), "python": sys.version.split()[0],
            "curl": curl.split()[1] if curl else None}


def main(argv):
    if len(argv) < 2 or argv[1].startswith("--"):
        print("\n".join(__doc__.strip().splitlines()[2:4]), file=sys.stderr)
        return 2
    global CACHE_DIR
    out_path, do_hash, do_experts = Path(argv[1]), "--hash" in argv[2:], "--experts" in argv[2:]
    if "--cache" in argv[2:]:
        i = argv.index("--cache")
        if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
            print("--cache needs a directory", file=sys.stderr)
            return 2
        CACHE_DIR = Path(argv[i + 1])
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sizes = {a["name"]: a["bytes"] for a in json.loads(ARTIFACTS.read_text(encoding="utf-8"))}
    parts_manifest = json.loads(PARTS_MANIFEST.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    transformer = count_weights("golden_414m_v144_weights.npz", sizes, parts_manifest, do_hash)
    coder = count_weights("weights_judan_10dan.npz", sizes, parts_manifest, do_hash)
    adapters = count_adapters()
    anatomy = expert_anatomy(transformer) if do_experts else None
    total = transformer["parameters"] + coder["parameters"] + adapters["counted_parameters_in_manifest_figure"]
    b = manifest["breakdown"]
    checks = {
        "pieces_match_parts_manifest": transformer["pieces_match_parts_manifest"] and coder["pieces_match_parts_manifest"],
        "transformer_matches_manifest": transformer["parameters"] == b["sparse_moe_12L_95E_total"],
        "coder_matches_manifest": coder["parameters"] == b["coder_mlp_H14784"],
        "adapter_payload_hashes_match_record": adapters["all_payload_hashes_ok"],
        "adapter_counts_match_record": adapters["all_counts_match_record"],
        "adapters_match_manifest": adapters["counted_parameters_in_manifest_figure"] == b["adapters_86_total"],
        "total_matches_manifest": total == manifest["combined_trained_parameters"],
    }
    if do_hash:
        for k, part in (("transformer", transformer), ("coder", coder)):
            checks[f"{k}_sha256_matches_record"] = part["sha256_matches_record"]
    if do_experts:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        checks["top_k_matches_config"] = anatomy["top_k"] == config["transformer"]["top_k"]
        checks["active_per_token_matches_manifest"] = anatomy["active_per_token_computed"] == b.get("sparse_moe_12L_95E_active")
        ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
        (stage0,) = [st for st in ledger["stages"] if st["stage"] == 0]
        measured_slots = f"{anatomy['slots_with_nonzero_down_projection']}/{anatomy['expert_slots']}"
        checks["slots_in_use_match_ledger"] = stage0["active_expert_slots"] == measured_slots
    for part in (transformer, coder):
        part.pop("_joined"), part.pop("_arrays")
    result = {"run": run_info(), "manifest_total": manifest["combined_trained_parameters"],
              "counted_total_86_adapters": total,
              "counted_total_88_adapters": transformer["parameters"] + coder["parameters"] + adapters["counted_parameters_all"],
              "checks": checks, "transformer": transformer, "coder": coder, "adapters": adapters,
              "expert_anatomy": anatomy, "hashed": do_hash}
    out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    summary = {k: result[k] for k in ("manifest_total", "counted_total_86_adapters", "counted_total_88_adapters", "checks")}
    if anatomy:
        summary["expert_anatomy"] = {k: v for k, v in anatomy.items() if k not in ("meta", "live_slots_per_block")}
    print(json.dumps(summary, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
