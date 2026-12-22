#!/usr/bin/env python3
"""Download the public editions of NeuroMod v34 to v43 and check their SHA-256.

Usage (from the repository root):
    python3 -I -B study/v144-parameter-count/fetch_editions.py DIR

Downloads the ten editions (about 740 MB) from release v34-v43-public-20261222
into DIR, skipping any file already there with the right SHA-256. A download
takes the edition's name only after its SHA-256 matches; the script exits
nonzero if one doesn't. growth_editions.py reads them from DIR.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-22.
"""
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/jasonelias144-svg/NeuroMod/releases/download/v34-v43-public-20261222/"

# The editions and their SHA-256, as the release's server digests and editions.json record them.
EDITIONS = {
    34: ("NeuroMod-v34.0.0-public.zip", "63a729c27b110e863b5c7b080c24a2451e393a65eb6a46cd1b46b9a27aa16c69"),
    35: ("NeuroMod-v35.0.0-public.zip", "312dad48c9a2fb6c467a3adea65745598966d88f61eba83f0effa32fd7694e1a"),
    36: ("NeuroMod-v36.0.0-public.zip", "16c2ac7c2c77c6a059f62995a8ca721bc1381366734691270c94909cc8d1c1bc"),
    37: ("NeuroMod-v37.0.0-public.zip", "d27ab7e85e7443f5e8c44d0556955977808a30638000219d32b7eb518fd91e04"),
    38: ("NeuroMod-v38.0.0-public.zip", "8ef25d6d38a128645b2725baf1b8e960b84732ed96c071c3795c11bbfdeee742"),
    39: ("NeuroMod-v39.0.0-public.zip", "bfd19718a421fe0474d11a1e2fda9449e86ccb6d4f055279190b70ea2d9d2be8"),
    40: ("NeuroMod-v40.0.0-public.zip", "7d587c2b0dcf31f28c74f8ea60c6ba77649ed18d28b4f9bee519a92a54ff323e"),
    41: ("NeuroMod-v41.0.0-public.zip", "97b54cba043ef8098dc54914e4bd9bf2ab792d91f1412abb11c3b3640918dacf"),
    42: ("NeuroMod-v42.0.0-public.zip", "019708cbbc25c9904b177af58f1d8b18654e1479f90fb650bb8df1305de6c87d"),
    43: ("NeuroMod-v43.0.0-public.zip", "f239e81a511f70e007ec819741ec966855143d853e0f27014733cb0a51843a4e"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv):
    if len(argv) != 2:
        print("usage: python3 -I -B fetch_editions.py DIR", file=sys.stderr)
        return 2
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for v, (name, digest) in EDITIONS.items():
        path = out / name
        if not (path.exists() and sha256(path) == digest):
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(RELEASE + name) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if sha256(tmp) != digest:  # checked before it takes the edition's name
                ok = False
                print(f"v{v} {name} SHA-256 MISMATCH; left as {tmp.name}")
                continue
            tmp.replace(path)
        print(f"v{v} {name} ok")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
