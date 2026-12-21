#!/usr/bin/env python3
"""Count NeuroMod v144's parameters from the published weights, without downloading them.

Usage (from the repository root):
    python3 study/v144-parameter-count/count_v144_parameters.py results.json [--hash]

The two full-weight files of the v144 original edition (the 12-block
mixture-of-experts transformer, `golden_414m_v144_weights.npz`, and the
14,784-wide coder, `weights_judan_10dan.npz`) are split across twelve of the
sixteen release ZIPs. Each split piece is stored uncompressed inside its ZIP. This
script reads, through HTTP range requests only:

1. each release ZIP's directory, to find where its piece of the weight file starts;
2. the weight file's own ZIP directory, from the joined pieces;
3. the header of every array in it (shape and dtype).

It sums the element counts. Then it counts the adapters from the milestone
database in this repository (`packages/v144-original/neuromod_v144_full_milestone.db`),
from each adapter's own arrays, and checks each payload against its recorded SHA-256.
With `--hash` it also streams both weight files through SHA-256 (about 1.7 GB of
download, nothing written to disk) and compares them with the recorded checkpoints.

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
MANIFEST_ADAPTERS_LEFT_OUT = ["lora_python_algo_v45.npz", "lora_security_audit_v45.npz"]
MANIFEST = ROOT / "reference/python/judan/r00/hf_release_judan_414720579/judan_414720579_manifest.json"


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
            data = subprocess.run(["curl", "-sSL", "--fail", "-r", f"{a}-{b}", self.url],
                                  capture_output=True, check=True).stdout
            if len(data) != b - a + 1:
                raise IOError(f"short read from {self.url} at {a}")
            self.cache[i] = data
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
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
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy array")
    if raw[6] == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        return ast.literal_eval(raw[10:10 + hlen].decode("latin1"))
    hlen = struct.unpack("<I", raw[8:12])[0]
    return ast.literal_eval(raw[12:12 + hlen].decode("latin1"))


def weight_file(name, sizes):
    windows = []
    for asset in WEIGHTS[name]["parts"]:
        f = Remote(RELEASE + asset, sizes[asset])
        zf = zipfile.ZipFile(f)
        (piece,) = [i for i in zf.infolist() if i.filename.startswith(f"weight_parts/{name}.part")]
        if piece.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{asset}: the weight piece is compressed")
        windows.append((f, data_start(zf, piece), piece.file_size))
    return Joined(windows)


def count_weights(name, sizes, do_hash):
    w = weight_file(name, sizes)
    nz = zipfile.ZipFile(w)
    arrays = []
    for a in nz.infolist():
        if a.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{name}/{a.filename} is compressed")
        w.seek(data_start(nz, a))
        h = npy_header(w.read(4096))
        arrays.append({"name": a.filename, "shape": list(h["shape"]), "dtype": h["descr"],
                       "elements": math.prod(h["shape"])})
    skip = set(WEIGHTS[name]["non_parameter_arrays"])
    params = sum(a["elements"] for a in arrays if a["name"] not in skip)
    out = {"file": name, "bytes": w.size, "arrays": len(arrays),
           "dtypes": sorted({a["dtype"] for a in arrays}),
           "non_parameter_arrays": {a["name"]: a["elements"] for a in arrays if a["name"] in skip},
           "parameters": params, "array_list": arrays,
           "recorded_sha256": WEIGHTS[name]["recorded_sha256"], "recorded_in": WEIGHTS[name]["recorded_in"]}
    if do_hash:
        digest = hashlib.sha256()
        for f, start, length in w.windows:
            proc = subprocess.Popen(["curl", "-sSL", "--fail", "-r", f"{start}-{start + length - 1}", f.url],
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
        floats = other = 0
        for a in z.infolist():
            h = npy_header(z.read(a))
            n = math.prod(h["shape"])
            if h["descr"] in ("<f2", "<f4", "<f8"):
                floats += n
            else:
                other += n
        adapters.append({"file": filename, "recorded_param_count": recorded, "float_elements": floats,
                         "other_elements": other, "sha256_ok": hashlib.sha256(raw).hexdigest() == sha})
    in_manifest = [a for a in adapters if a["file"] not in MANIFEST_ADAPTERS_LEFT_OUT]
    return {"adapter_files": len(adapters), "all_payload_hashes_ok": all(a["sha256_ok"] for a in adapters),
            "recorded_param_count_all": sum(a["recorded_param_count"] for a in adapters),
            "float_elements_all": sum(a["float_elements"] for a in adapters),
            "manifest_left_out": MANIFEST_ADAPTERS_LEFT_OUT,
            "adapters_in_manifest_figure": len(in_manifest),
            "recorded_param_count_in_manifest_figure": sum(a["recorded_param_count"] for a in in_manifest),
            "float_elements_in_manifest_figure": sum(a["float_elements"] for a in in_manifest),
            "adapters": adapters}


def main():
    out_path, do_hash = Path(sys.argv[1]), "--hash" in sys.argv[2:]
    sizes = {a["name"]: a["bytes"] for a in json.loads(ARTIFACTS.read_text(encoding="utf-8"))}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    transformer = count_weights("golden_414m_v144_weights.npz", sizes, do_hash)
    coder = count_weights("weights_judan_10dan.npz", sizes, do_hash)
    adapters = count_adapters()
    total = transformer["parameters"] + coder["parameters"] + adapters["recorded_param_count_in_manifest_figure"]
    b = manifest["breakdown"]
    checks = {
        "transformer_matches_manifest": transformer["parameters"] == b["sparse_moe_12L_95E_total"],
        "coder_matches_manifest": coder["parameters"] == b["coder_mlp_H14784"],
        "adapters_match_manifest": adapters["recorded_param_count_in_manifest_figure"] == b["adapters_86_total"],
        "total_matches_manifest": total == manifest["combined_trained_parameters"],
    }
    result = {"manifest_total": manifest["combined_trained_parameters"], "counted_total": total, "checks": checks,
              "transformer": transformer, "coder": coder, "adapters": adapters, "hashed": do_hash}
    out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    summary = {k: result[k] for k in ("manifest_total", "counted_total", "checks")}
    summary.update({f"{k}_parameters": result[k]["parameters"] for k in ("transformer", "coder")})
    if do_hash:
        summary.update({f"{k}_sha256_matches_record": result[k]["sha256_matches_record"] for k in ("transformer", "coder")})
    print(json.dumps(summary, indent=1))
    return 0 if all(checks.values()) and (not do_hash or all(result[k]["sha256_matches_record"] for k in ("transformer", "coder"))) else 1


if __name__ == "__main__":
    sys.exit(main())
