#!/usr/bin/env python3
"""Build and check the complete original NeuroMod v144 edition using Python 3."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
BUNDLE = "NeuroMod-v144-Complete-Original-Edition.zip"
MANIFEST = "v144_parts_manifest.json"
SHARD_BYTES = 32 * 1024 * 1024
BLOCK = 1024 * 1024
PART_NAMES = [f"NeuroMod-v144.{n}.0.zip" for n in range(1, 17)]
METADATA_SHA256 = {
    "artifacts.json": "cf6c5569afc74efaececd71dff18735ecef5c250e4dd66c4062f9b2af5c786da",
    MANIFEST: "0be4d2df666b52cffb1b06b6d18f64a3ae8883ef58b82d85ad20df5662124637",
    "reassemble_v144_weights.py": "d93391a04e0472f312ac0e84bf16cb47d32ae80c5da9c87920edff99fd0e93e5",
}
README = b"""NeuroMod v144 complete original edition

The 21 original files are preserved under their supplied names. The 16
numbered ZIPs each hold one chunk of a weight file. The milestone ZIP,
two notebooks, Judan protocol ZIP and standalone SQLite database are
included separately. SHA256SUMS lists all 21 original files.

To check the extracted edition offline with Python 3, run in this folder:

    python bundle.py --verify-directory .

The check reads the originals, compares all 16 embedded manifests and
verifies the size and SHA-256 of every chunk and all four complete weight
files in order. Verification uses no network or third-party packages.

To save the reconstructed weight files, create a separate working folder
and copy v144_parts_manifest.json and reassemble_v144_weights.py into it.
From each verified numbered ZIP, extract its weight_parts/ member into
that folder, retaining the weight_parts/ subdirectory. From that folder run:

    python reassemble_v144_weights.py

The manifest lists all four destination paths under models/.
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_values(label, size, digest, expected_size, expected_hash):
    require(size == expected_size, f"{label}: expected {expected_size} bytes, got {size}")
    require(digest == expected_hash, f"{label}: SHA-256 mismatch (got {digest})")


def measure(stream, whole=None):
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(BLOCK), b""):
        size += len(block)
        digest.update(block)
        if whole is not None:
            whole.update(block)
    return size, digest.hexdigest()


def metadata():
    docs = {}
    for name, digest in METADATA_SHA256.items():
        data = (HERE / name).read_text(encoding="utf-8").encode("utf-8")
        require(hashlib.sha256(data).hexdigest() == digest, f"{name}: SHA-256 mismatch")
        docs[name] = data
    artifacts = json.loads(docs["artifacts.json"])
    checksum_text = "".join(f"{a['sha256']}  {a['name']}\n" for a in artifacts)
    require((HERE / "SHA256SUMS").read_text(encoding="utf-8") == checksum_text,
            "SHA256SUMS differs from the original file inventory")
    docs["SHA256SUMS"] = checksum_text.encode("utf-8")
    docs["bundle.py"] = Path(__file__).read_text(encoding="utf-8").encode("utf-8")
    docs["README.txt"] = README
    return artifacts, docs


def verify_weights(open_part, manifest_bytes):
    manifest = json.loads(manifest_bytes)
    part_index = 0
    for binary in manifest["binaries"]:
        whole = hashlib.sha256()
        total_size = 0
        target = binary["target"]
        for ordinal, chunk in enumerate(binary["chunks"], 1):
            part_name = PART_NAMES[part_index]
            chunk_name = f"{Path(target).name}.part{ordinal:02}"
            part = manifest["parts"][part_index]
            part_index += 1
            require(chunk["zip_part"] == part_index and chunk["chunk"] == chunk_name,
                    f"{part_name}: invalid chunk order in manifest")
            require(part == {"zip_name": part_name, "target": target, "chunk": chunk_name,
                             "size": chunk["size"], "sha256": chunk["sha256"]},
                    f"{part_name}: inconsistent manifest entry")
            member = "weight_parts/" + chunk_name
            with open_part(part_name) as part_file, zipfile.ZipFile(part_file) as archive:
                names = archive.namelist()
                require(len(names) == len(set(names)), f"{part_name}: duplicate ZIP member")
                require([n for n in names if n.startswith("weight_parts/")] == [member],
                        f"{part_name}: unexpected, misplaced or missing weight chunk")
                require(archive.getinfo(MANIFEST).file_size == len(manifest_bytes)
                        and archive.read(MANIFEST) == manifest_bytes,
                        f"{part_name}: embedded manifest differs")
                with archive.open(member) as source:
                    size, digest = measure(source, whole)
                check_values(member, size, digest, chunk["size"], chunk["sha256"])
                total_size += size
        check_values(target, total_size, whole.hexdigest(), binary["size"], binary["sha256"])
        print(f"Verified {target}  {total_size} bytes  {whole.hexdigest()}")
    require(part_index == manifest["total_parts"] == len(PART_NAMES), "Incomplete manifest")


def verify_originals(directory, artifacts, docs):
    # A folder of separate downloads can also contain unrelated documents.
    expected = {a["name"] for a in artifacts}
    for entry in directory.iterdir():
        if entry.name.startswith("NeuroMod-v144.") and (
                entry.name.endswith(".zip") or ".zip.part" in entry.name):
            require(entry.name in expected, f"Unexpected original or transport shard: {entry.name}")
    for artifact in artifacts:
        path = directory / artifact["name"]
        with path.open("rb") as source:
            size, digest = measure(source)
        check_values(path.name, size, digest, artifact["bytes"], artifact["sha256"])
    verify_weights(lambda name: (directory / name).open("rb"), docs[MANIFEST])
    print(f"Verified {len(artifacts)} original files and {len(PART_NAMES)} weight chunks.")


def shard_plan(staged, artifacts):
    archive = staged / "archive" if (staged / "archive").is_dir() else staged
    plan = {}
    expected = set()
    for artifact in artifacts:
        if "git_path" in artifact:
            continue
        name = artifact["name"]
        plan[name] = []
        for index, offset in enumerate(range(0, artifact["bytes"], SHARD_BYTES)):
            path = archive / f"{name}.part{index:02}"
            size = min(SHARD_BYTES, artifact["bytes"] - offset)
            require(path.is_file() and path.stat().st_size == size,
                    f"Missing or incorrectly sized transport shard: {path}")
            expected.add(path.name)
            plan[name].append(path)
    extras = sorted(path.name for path in archive.iterdir() if path.name not in expected)
    require(not extras, f"Unexpected entries in transport archive: {extras}")
    return plan


def write_bundle(path, artifacts, docs):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as bundle:
        for name in [a["name"] for a in artifacts] + list(docs):
            # ZipInfo defaults to 1980-01-01 00:00:00; fix platform and permissions too.
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            with bundle.open(info, "w") as dest:
                if name in docs:
                    dest.write(docs[name])
                else:
                    with (path.parent / name).open("rb") as source:
                        shutil.copyfileobj(source, dest, BLOCK)


def verify_bundle(path, artifacts, docs, *, check_weights=False):
    expected = [a["name"] for a in artifacts] + list(docs)
    with zipfile.ZipFile(path) as archive:
        require(archive.namelist() == expected, f"{path.name}: incorrect member list or order")
        for info in archive.infolist():
            require(info.compress_type == zipfile.ZIP_STORED, f"{info.filename}: expected stored ZIP")
        for artifact in artifacts:
            with archive.open(artifact["name"]) as source:
                size, digest = measure(source)
            check_values(artifact["name"], size, digest, artifact["bytes"], artifact["sha256"])
        for name, data in docs.items():
            require(archive.getinfo(name).file_size == len(data) and archive.read(name) == data,
                    f"{path.name}: {name} differs")
        if check_weights:
            verify_weights(archive.open, docs[MANIFEST])


def build(staged, output, artifacts, docs):
    if output.exists():
        require(output.is_dir() and not any(output.iterdir()), f"Output must be empty: {output}")
    plan = shard_plan(staged, artifacts)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v144-build-", dir=output.parent) as temporary:
        # Publish the complete, verified directory in one rename on the same filesystem.
        work = Path(temporary) / "release"
        work.mkdir()
        for artifact in artifacts:
            name = artifact["name"]
            if "git_path" in artifact:
                sources = [HERE.parents[1] / artifact["git_path"]]
            else:
                sources = plan[name]
            with (work / name).open("xb") as dest:
                for part in sources:
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, dest, BLOCK)
        verify_originals(work, artifacts, docs)
        write_bundle(work / BUNDLE, artifacts, docs)
        verify_bundle(work / BUNDLE, artifacts, docs)
        with (work / BUNDLE).open("rb") as stream:
            size, digest = measure(stream)
        os.replace(work, output)
    print(f"{BUNDLE}  {size} bytes  SHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--staged", type=Path, help="transport checkout root or its archive folder")
    modes.add_argument("--verify-directory", type=Path, help="folder with the 21 original files")
    modes.add_argument("--verify-bundle", type=Path, help="check one complete ZIP in place")
    parser.add_argument("--output", type=Path, help="new or empty release folder for --staged")
    args = parser.parse_args()
    if (args.staged is not None) != (args.output is not None):
        parser.error("use --output only with --staged, which requires it")
    artifacts, docs = metadata()
    if args.staged is not None:
        build(args.staged, args.output, artifacts, docs)
    elif args.verify_bundle is not None:
        verify_bundle(args.verify_bundle, artifacts, docs, check_weights=True)
        print(f"Verified all members of {args.verify_bundle.name}.")
    else:
        verify_originals(args.verify_directory, artifacts, docs)
        bundle = args.verify_directory / BUNDLE
        if bundle.exists():
            verify_bundle(bundle, artifacts, docs)
            print(f"Verified all members of {BUNDLE}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        sys.exit(f"Verification failed: {exc}")
