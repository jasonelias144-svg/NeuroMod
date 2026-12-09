#!/usr/bin/env python3
"""Zero-dependency Python 3 reassembler for NeuroMod v144.0.0 Full-Weight Split Release."""
import hashlib, json, os, sys

MANIFEST = "v144_parts_manifest.json"
CHUNKS_DIR = "weight_parts"

def main():
    if not os.path.isfile(MANIFEST):
        print(f"ERROR: {MANIFEST} not found in {os.getcwd()}", file=sys.stderr)
        sys.exit(1)
    with open(MANIFEST) as f:
        m = json.load(f)

    missing = []
    for b in m["binaries"]:
        for c in b["chunks"]:
            p = os.path.join(CHUNKS_DIR, c["chunk"])
            if not os.path.isfile(p):
                missing.append((c["zip_part"], c["chunk"]))
    if missing:
        print("Missing chunk files (extract all NeuroMod-v144.<k>.0.zip parts into this folder first):")
        for zp, ch in missing:
            print(f"  Part {zp}: {ch}")
        sys.exit(1)

    for b in m["binaries"]:
        target = b["target"]
        os.makedirs(os.path.dirname(target), exist_ok=True)
        h = hashlib.sha256()
        total = 0
        with open(target, "wb") as out:
            for c in b["chunks"]:
                p = os.path.join(CHUNKS_DIR, c["chunk"])
                with open(p, "rb") as src:
                    data = src.read()
                csha = hashlib.sha256(data).hexdigest()
                if csha != c["sha256"]:
                    print(f"CHECKSUM MISMATCH in {c['chunk']}!", file=sys.stderr)
                    sys.exit(1)
                out.write(data)
                h.update(data)
                total += len(data)
        got = h.hexdigest()
        assert total == b["size"] and got == b["sha256"], f"Final verification failed for {target}"
        print(f"OK  {target} ({total:,} B, sha256={got[:16]}...)")

    print("\nAll 4 full-weight NeuroMod v144.0.0 binaries reassembled and SHA-256 verified!")

if __name__ == "__main__":
    main()
