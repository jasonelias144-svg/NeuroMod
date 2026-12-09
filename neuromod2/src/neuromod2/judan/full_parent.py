"""Offline, authenticated v144 and Judan inference using their full source weights.

Use stage=None for the original v144 parents, 0 for the independent prelude,
or 1..6 for the numbered rounds. edition_root may contain the named NPZ
patches directly or be an unpacked Judan PyTorch release. No model code is
loaded from a checkpoint. All model inputs and return values follow models.py.
"""
from contextlib import contextmanager
import hashlib
import io
import math
from pathlib import Path
import struct
import zipfile

import numpy as np

from .models import Coder, SparseTransformer
from .storage import Edition


GOLDEN_SHA256 = "85a5f517051b284e444d72785d6fbaa4f0037a50a2c4db4b5355e764cd280db9"
CODER_SHA256 = "680a6bd7437439313feb30a29a9c93e302d60cd188c5e47c04b0cc8700767733"
# Hashes of the actual archived members. The R6 coder delta's manifest gives
# a different digest from the preserved NPZ. Only the actual NPZ is accepted.
_CODER_DELTA = ("judan_coder_r06_neurogenic_delta.npz",
                "7ab3663674c9c3f38c01bd4427b5a29c75af31a4bea257dddeebad48ef8e6594")
_PATCHES = (
    ("stage_01_judan_sparse_patch.npz", "6b5ea84f36778fde652f83a6bbfad24997f872510a270921717fba83707fe4e3"),
    ("judan_416493459_r01_sparse_patch.npz", "e09d44bbda1ea5806ee81864e47b032cde95f2ac3ad4b890e767b3c2d49b7257"),
    ("judan_418266725_r02_sparse_patch.npz", "5b33f889283a57d02b3d815a2b414b27ee81680d11a6a5bde529bdea6897408d"),
    ("judan_420040446_r03_sparse_patch.npz", "818987aa68e9dfd7b68e323266fc06d87aa97bddbd26bbbddc99adccbe0a57b0"),
    ("judan_421813583_r04_sparse_patch.npz", "8a3c7df5412116d559f331eeba3df1597fa3cff009d1bd46fa3debe41a5f6ba6"),
    ("judan_423586654_r05_sparse_patch.npz", "850d0e5173e5c1bae78e3dccbbed70fed02588531695bd67b8bbada3990be697"),
    ("judan_428924589_r06_sparse_patch.npz", "ade15d933a5fc0e7b2affa8a4bff51a851804b91745d8f08076a876d1f8bc204"),
)
# SHA-256 of the original full save_weights NPZ for each edition in
# historical tensor order. These digests verify inherited and newborn rows.
FULL_SHA256 = (
    "b6e8297cbd1e8830ddb39eb5d615798f8cc4c0b50a75f383ebda71ded29d8c7b",
    "32d93262fe5dea71de029fdab250cf5a6bc1b1aeb4492e8eab8eb91e9ca1dda7",
    "d9b5431d1376d33340ffb505454100f239036f56d5f1fc4c255b2a40a295b850",
    "8bad2a472fd89177bfb16420b6a9bb0db5f8ee3aff8df251da521fb1a052ba61",
    "fc923da09a114382155d7603037243c9a1f54dd3df620162613a7dafb62e106b",
    "904bc17b5998f2f1f434ba0f3fc472d9ab60d57a6d137ed51113039847992878",
    "3ca452eb9bb2cb2ce03dbe701f595ec2c4b93367fd612792a8933cd2df829bf9",
)


@contextmanager
def _verified_npz(path, expected):
    with Path(path).open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {Path(path).name}: {actual}, expected {expected}")
        source.seek(0)
        with np.load(source, allow_pickle=False) as checkpoint:
            yield checkpoint


@contextmanager
def _patch(root, stage, spec):
    if root is None:
        raise ValueError("Supply the local Judan edition root or directory of original NPZ patches")
    name, expected = spec
    path = Path(root) / name
    if path.is_file():
        with _verified_npz(path, expected) as arrays:
            yield arrays
    else:
        edition = Edition(root, stage)
        member = next((m for m in edition.inventory if Path(m).name == name), None)
        if member is None or edition.inventory[member][0] != expected:
            raise ValueError(f"Missing original inventory entry for {name}")
        with edition.arrays(member) as arrays:
            yield arrays


def _check_stage(stage):
    if stage is not None and (type(stage) is not int or not 0 <= stage <= 6):
        raise ValueError("Choose stage=None (v144), 0 (prelude), or 1 through 6")


def _grow(arrays, stage):
    # Exact draw order from GoldenJubileeUnifiedTransformer.add_zero_routed_expert.
    # Even when a later patch overwrites one row, its two draws must take place.
    rng = np.random.default_rng(144 + stage)
    meta = arrays["meta"]
    width, hidden, layers = map(int, meta[[1, 5, 8]])
    scale = 1.0 / math.sqrt(width)
    for layer in range(layers):
        key = f"b{layer}_"
        for name in ("W_gate", "W_up"):
            row = (rng.standard_normal((1, width, hidden)) * scale).astype(np.float32)
            arrays[key + name] = np.concatenate((arrays[key + name], row), axis=0)
        down = np.zeros((1, hidden, width), np.float32)
        arrays[key + "W_down"] = np.concatenate((arrays[key + "W_down"], down))
        arrays[key + "W_router"] = np.concatenate(
            (arrays[key + "W_router"], np.zeros((width, 1), np.float32)), axis=1)
        arrays[key + "b_router"] = np.append(arrays[key + "b_router"], np.float32(-12))
    meta[6] += 1


def _overlay(arrays, patch):
    keys = set(patch.files)
    for key, previous in arrays.items():
        if key in keys:
            new = patch[key]
            if new.shape != previous.shape or new.dtype != previous.dtype:
                raise ValueError(f"Incompatible dense patch for {key}")
            arrays[key] = new
        elif key + "__idx" in keys:
            indices, rows = patch[key + "__idx"], patch[key + "__val"]
            if (indices.ndim != 1 or indices.dtype.kind not in "iu"
                    or np.any(indices < 0) or np.any(indices >= len(previous))
                    or len(np.unique(indices)) != len(indices)
                    or rows.shape != (len(indices), *previous.shape[1:])
                    or rows.dtype != previous.dtype):
                raise ValueError(f"Incompatible sparse patch for {key}")
            previous[indices] = rows


class _ArchiveDigest:
    """Seekable within the current ZIP member, retaining at most one member."""
    def __init__(self):
        self.buffer = io.BytesIO()
        self.consumed = 0
        self.digest = hashlib.sha256()

    def tell(self):
        return self.consumed + self.buffer.tell()

    def seek(self, offset):
        self.buffer.seek(offset - self.consumed)
        return self.tell()

    def write(self, data):
        return self.buffer.write(data)

    def flush(self):
        pass

    def finish_member(self):
        with self.buffer.getbuffer() as view:
            self.digest.update(view)
            self.consumed += len(view)
        self.buffer.seek(0)
        self.buffer.truncate()


def _archive_sha256(arrays):
    # Historical NumPy wrote ordinary 32-bit size fields plus the two 64-bit
    # sizes in each *local* ZIP header. Current np.savez instead writes sentinel
    # sizes and version 45. Match the historical envelope as well as the tensors.
    stream = _ArchiveDigest()
    with zipfile.ZipFile(stream, "w") as archive:
        for key, value in arrays.items():
            with io.BytesIO() as payload:
                np.lib.format.write_array(payload, value, allow_pickle=False)
                size = payload.tell()
                member = zipfile.ZipInfo(key + ".npy")
                member.create_system = 3  # originating Unix archive
                member.extra = struct.pack("<HHQQ", 1, 16, size, size)
                with payload.getbuffer() as data:
                    archive.writestr(member, data)
                member.extra = b""  # historical central directory has no ZIP64 field
            stream.finish_member()
    stream.finish_member()
    return stream.digest.hexdigest()


def reconstruct_transformer(golden_path, edition_root=None, stage=6):
    """Return complete CPU NumPy weights, validated against the original full digest."""
    _check_stage(stage)
    with _verified_npz(golden_path, GOLDEN_SHA256) as base:
        arrays = {name: base[name] for name in base.files}
    if stage is None:
        return arrays
    rounds = (0,) if stage == 0 else range(1, stage + 1)
    for number in rounds:
        if number:
            _grow(arrays, number)
        with _patch(edition_root, number, _PATCHES[number]) as patch:
            _overlay(arrays, patch)
    actual = _archive_sha256(arrays)
    if actual != FULL_SHA256[stage]:
        raise ValueError(f"Reconstructed R{stage} SHA-256 {actual}, expected {FULL_SHA256[stage]}")
    return arrays


def load_transformer(golden_path, edition_root=None, stage=6):
    """Return a complete CPU PyTorch transformer accepting one vector of token IDs."""
    arrays = reconstruct_transformer(golden_path, edition_root, stage)
    # Use the established SparseTransformer forward path with complete, ordered banks.
    ids = np.arange(int(arrays["meta"][6]), dtype=np.int64)
    for layer in range(int(arrays["meta"][8])):
        for bank in ("W_gate", "W_up", "W_down"):
            key = f"b{layer}_{bank}"
            arrays[key + "__idx"] = ids
            arrays[key + "__val"] = arrays.pop(key)
    return SparseTransformer(arrays).eval()


def load_coder(coder_path, edition_root=None, stage=6):
    """Return the authenticated CPU coder, taking batches of six 0..1023 token IDs."""
    _check_stage(stage)
    with _verified_npz(coder_path, CODER_SHA256) as parent:
        if stage != 6:
            return Coder(parent).eval()
        with _patch(edition_root, 6, _CODER_DELTA) as delta:
            return Coder(parent, delta).eval()
