#!/usr/bin/env python3
"""Extract the model sizes Gemini reported, version by version, from the 014-01 record.

Usage: python3 extract_reported_sizes.py 014-01-00-GMNI-NeuroMod.txt growth_reported.tsv

The record (Gemini's NeuroMod conversation, 101,859 lines) isn't in this
repository yet. Each founder turn starts with "::". For each reply this finds
every figure written as a parameter count ("4,058,752 trained parameters",
"4.34M params" and so on), and every exact figure of a million or more on a
line that mentions parameters, a combined figure or a total (such as
"269,537,380 total across the ..." or "Combined ...: 367,811,675"), leaving out
figures given in bytes, lines, files and the like. From these it takes the
version the reply names first ("NeuroMod v36.0.0"), the largest exact figure
(the combined total; a rounded one only if no exact figure is given), and any
figure that fits the coder's shape (see growth.py). For each version, from v32 to v144, up to the v144 release
(exchange 372), it keeps the first reply that gives an exact total, or else
the first reply.

CC0-1.0. Written by Claude (AI), technical lead, 2026-12-21.
"""
import hashlib
import math
import re
import sys

NUM = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?\s?[MKB]\b|\d{4,})"
PARAM = re.compile(NUM + r"\s*(?:total\s+|trainable\s+|trained\s+|neural\s+|learned\s+|real\s+|dense\s+|combined\s+)*"
                   r"(?:param(?:eter)?s?\b)", re.I)
EXACT = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3}){2,})(?![\d,])(?!\s*(?:\(\d+(?:\.\d+)?\s?[KMG]B\b|B\b|bytes|lines|files|nodes|tokens|chunks|edges|rows|seq|steps|episodes))")
CONTEXT = re.compile(r"param|combined|\btotal\b", re.I)
NAMED = re.compile(r"NeuroMod[- ]?(?:O3-)?v(\d{1,3})(?:\.0\.0)?", re.I)
ANY_VERSION = re.compile(r"\bv(\d{1,3})(?:\.\d+)*\b", re.I)
LAST_TURN = 372  # the v144 release


def coder_width(p):
    """The hidden width H of a coder with p parameters, or None (p = H*H + 1602*H + 99328)."""
    d = 1602 * 1602 + 4 * (p - 99328)
    if d < 0:
        return None
    r = math.isqrt(d)
    return (r - 1602) // 2 if r * r == d and (r - 1602) % 2 == 0 else None


def value(text):
    m = re.match(r"([\d,\.]+)\s?([MKB])?", text.strip())
    x = float(m.group(1).replace(",", ""))
    return int(round(x * {"M": 1e6, "K": 1e3, "B": 1e9}.get(m.group(2), 1))), bool(m.group(2))


def main(src, out):
    raw = open(src, "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8", errors="replace").split("\n")
    turns, cur = [], None
    for i, line in enumerate(lines, 1):
        if line.startswith("::"):
            if cur:
                turns.append(cur)
            cur = [i, []]
        elif cur:
            cur[1].append((i, line))
    if cur:
        turns.append(cur)
    found = {}
    for n, (start, reply) in enumerate(turns, 1):
        if n > LAST_TURN:
            break
        hits = [(ln, m.group(0)) for ln, l in reply if not l.lstrip().startswith("<") for m in PARAM.finditer(l)]
        hits += [(ln, m.group(1)) for ln, l in reply if not l.lstrip().startswith("<") and CONTEXT.search(l)
                 for m in EXACT.finditer(l) if int(m.group(1).replace(",", "")) >= 1_000_000]
        if not hits:
            continue
        m = NAMED.search(" ".join(lines[start:start + 12]))
        if m:
            v = int(m.group(1))
        else:
            counts = {}
            for _, l in reply:
                for vm in ANY_VERSION.finditer(l):
                    counts[int(vm.group(1))] = counts.get(int(vm.group(1)), 0) + 1
            v = max(counts, key=counts.get) if counts else None
        if v is None or not 32 <= v <= 144:
            continue
        vals = [value(t) + (ln,) for ln, t in hits]
        coders = [x for x in vals if not x[1] and x[0] > 1_000_000 and coder_width(x[0])]
        exact = [x for x in vals if not x[1]]
        top = max(exact or vals, key=lambda x: x[0])
        coder = coders[0][0] if coders else None
        # From v38 the total includes other networks; a total equal to the coder figure is the coder alone.
        combined = top if not (coder and top[0] == coder and v >= 38) else None
        row = (v, combined[2] if combined else coders[0][2], n,
               combined[0] if combined else "", ("rounded" if combined[1] else "exact") if combined else "",
               coder or "", coder_width(coder) if coder else "")
        if v not in found or (found[v][4] != "exact" and row[4] == "exact"):
            found[v] = row
    rows = list(found.values())
    with open(out, "w", encoding="utf-8") as f:
        f.write("# NeuroMod sizes as Gemini reported them, from the 014-01 record (014-01-00-GMNI-NeuroMod.txt), one row per version.\n")
        f.write(f"# Record SHA-256 {digest}, {len(raw.splitlines())} lines. It isn't in this repository yet.\n")
        f.write("# Reported, not measured: only v27 to v33 and v144 have weights in this repository (growth.py checks those).\n")
        f.write("# line: the record line of the figure; turn: the exchange (each founder turn starts one).\n")
        f.write("# combined: the combined trained-parameter figure (rounded: given as, for example, 4.34M); empty where the extractor found none.\n")
        f.write("# coder: the NeurogenicCoderNet figure, where one fits its shape; coder_width_implied: the hidden width H it implies.\n")
        f.write("# Made by extract_reported_sizes.py.\n")
        f.write("version\tline\tturn\tcombined\tcombined_kind\tcoder\tcoder_width_implied\n")
        for r in sorted(rows):
            f.write("\t".join(map(str, r)) + "\n")
    print(len(rows), "versions")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__.strip().splitlines()[2])
    main(sys.argv[1], sys.argv[2])
