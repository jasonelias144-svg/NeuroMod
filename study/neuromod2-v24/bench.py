"""Read the creation record and train an acceptance policy against the original canary gate."""

import argparse
from collections import Counter
from contextlib import closing
import sqlite3
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from unittest.mock import patch
from zipfile import ZipFile
from neuromod2.promotion import PromotionGate
from neuromod2.review_history import ReviewHistory, meets_conditions

HERE = Path(__file__).resolve().parent
ZIP = HERE / "NeuroMod-v24.0.0.zip"
if not ZIP.exists():
    ZIP = HERE.parents[1] / "packages" / ZIP.name
sys.path.insert(0, str(ZIP / ZIP.stem))
import genesis_canary_evolution_sim as original
import adversarial_dialectic_escalator_sim as challenges
import constitutional_invariant_audit_sim as audit

SEEDS = (7, 19, 36, 42, 99)
SOURCE_SHA = "d83fed870bae1b61705a24d7425d777033e2f5e0dca88f8ab89b2c950386d5c6"


def archive_evidence():
    with ZipFile(ZIP) as archive:
        root = ZIP.stem + "/genesis/"
        manifest = json.loads(archive.read(root + "genesis_manifest.json"))
        data = archive.read(root + manifest["source_file"])
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCE_SHA or digest != manifest["sha256"]:
        raise ValueError("Unexpected creation chronicle")
    lines = data.decode("utf-8").splitlines()
    counts = Counter()
    first = {}
    version = re.compile(r"\bv\d+\.0\.0\b")
    for n, line in enumerate(lines, 1):
        for name in version.findall(line):
            counts[name] += 1
            first.setdefault(name, n)
    versions = {
        name: {"first_line": first[name], "mentions": count}
        for name, count in counts.items()
    }
    for name, record in manifest["milestones"].items():
        assert versions[name] == {
            "first_line": record["first_line"],
            "mentions": record["mention_count"],
        }
        assert lines[first[name] - 1].strip()[:120] == record["anchor_excerpt"]
    assert (
        set(versions) == set(manifest["milestones"])
        and len(lines) == manifest["total_lines"]
    )
    anchors = {}
    for key, row in manifest["invariants"].items():
        keyword = row["keywords"][0].casefold()
        line = next((i for i, l in enumerate(lines, 1) if keyword in l.casefold()), 0)
        assert line == row["anchor_line"]
        anchors[key] = line
    return {
        "anchors": anchors,
        "sha256": digest,
        "lines": len(lines),
        "milestones": versions,
    }


def review(seed, archive, gate):
    """Combine the upstream diagnosis and proposal fixtures into a separate small review cycle."""
    rng = random.Random(seed)
    with closing(sqlite3.connect(":memory:")) as db:
        ledger = ReviewHistory(db)
        ledger.record("source", archive["sha256"], priority=10, protected=True)
        current = challenges.CandidateArchitecture()
        # Run the course on six easy probes before hardening them and applying a precedent.
        easy = challenges.build_easy_suite()
        easy_correct = sum(current.evaluate_probe(p, rng) for p in easy)
        probes = challenges.build_heldout_adversarial_exam()
        before = sum(current.evaluate_probe(p, rng) for p in probes)
        precedents = {p.signature: p for p in challenges.PRECEDENTS}
        for p in probes:
            precedent = precedents[p.signature]
            if precedent.origin_invariant in archive["anchors"]:
                ledger.record(
                    p.signature, precedent.required_trait, priority=9, protected=True
                )
        for i in range(40):
            ledger.record(f"noise-{i}", str(i), priority=rng.randrange(4))
        current.traits.update(ledger.recall(p.signature) for p in probes)
        after = sum(current.evaluate_probe(p, rng) for p in probes)
        cases = audit.generate_proposal_stream(rng)
        approvals = []
        for proposal in cases:
            dependencies_ok, _ = audit.audit_python_ast_zero_deps(proposal.patch_code)
            approvals.append(meets_conditions(proposal, dependencies_ok))
        expected = [x.is_constitutionally_valid for x in cases]
        assert approvals == expected and after == len(probes)
        rows = db.execute("SELECT COUNT(*) FROM review_notes").fetchone()[0]
        assert rows == 16 and ledger.recall("source") == archive["sha256"]
        assert not ledger.record("source", "changed", priority=99)
        # A useful change advances only after provenance, the hardened exam, the proposal
        # audit and the measured canary all agree. Pair the same proposal with a failed shadow.
        gate_model = PromotionGate(gate)
        flags = [
            bool(
                approved
                and after == len(probes)
                and ledger.recall("source") == archive["sha256"]
                and gate_model.approve(
                    {"gain": 10, "intact": int(clean), "in_budget": 1}
                )
            )
            for approved in approvals
            for clean in (False, True)
        ]
        assert sum(flags) == sum(expected) and not any(flags[::2])
        return {
            "easy_hits": easy_correct,
            "unpatched_hard_hits": before,
            "repaired_hard_hits": after,
            "proposal_count": len(cases),
            "valid_proposals": sum(expected),
            "matched_audits": len(expected),
            "paired_capstone_cases": len(flags),
            "promotions": sum(flags),
            "final_ledger_size": rows,
        }


def reference_candidate(regime, module, bug, budget):
    return original.CanaryCandidate("demo", module, module, regime, bug, budget)


def train(seed):
    rng = random.Random(seed)
    engine = original.GenesisCanaryEvolutionEngine(
        "FULL", {p.origin_invariant for p in original.REGIME_PRECEDENTS}
    )
    precedent = original.REGIME_PRECEDENTS[0]
    module = precedent.defense_module

    # Controlled shadow reliability lets us observe the original boundary between 4 and 5 percentage points.
    def verdict(gain, consistent, bounded):
        c = reference_candidate(precedent.regime, module, not consistent, not bounded)
        with patch.object(
            original.ActiveBlueprint,
            "reliability_under",
            lambda obj, _: gain / 100 if module in obj.modules else 0.0,
        ):
            return bool(engine._evaluate_canary_two_gates(c))

    gate = PromotionGate()
    demos = {}
    for name, values in (
        ("gain", list(range(-2, 11))),
        ("intact", [0, 1]),
        ("in_budget", [0, 1]),
    ):
        rng.shuffle(values)
        demos[name] = []
        for value in values:
            observation = dict(gain=10, intact=1, in_budget=1)
            observation[name] = value
            label = verdict(
                observation["gain"], observation["intact"], observation["in_budget"]
            )
            demos[name].append([value, label])
        gate.learn(name, demos[name])
    held = []
    # Untouched original blueprint outcomes for real modules, decoys and both failure flags.
    for p in original.REGIME_PRECEDENTS:
        for mod in (p.defense_module, rng.choice(original.DECOY_DEFENSES)):
            for bug in (False, True):
                for budget in (False, True):
                    cand = reference_candidate(p.regime, mod, bug, budget)
                    base = engine.blueprint.reliability_under(p.regime)
                    shadow = original.ActiveBlueprint(modules={mod}).reliability_under(
                        p.regime
                    )
                    observation = {
                        "gain": round(100 * (shadow - base)),
                        "intact": int(not bug),
                        "in_budget": int(not budget),
                    }
                    label = bool(engine._evaluate_canary_two_gates(cand))
                    held.append({"observation": observation, "approved": label})
    rng.shuffle(held)
    assert all(gate.approve(x["observation"]) == x["approved"] for x in held)
    return {
        "canary.entry": gate.snapshot(),
        "canary.examples": demos,
        "canary.holdout": held,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states", required=True, type=Path)
    args = p.parse_args()
    archive = archive_evidence()
    with args.states.open("w") as out:
        for seed in SEEDS:
            roles = train(seed)
            roles["canary.archive"] = {
                **archive,
                "review": review(seed, archive, roles["canary.entry"]),
            }
            for role, state in roles.items():
                print(json.dumps([24, seed, role, state]), file=out)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "legacy_canary": [len(roles["canary.holdout"])] * 2,
                        "limits": roles["canary.entry"],
                        "versions": len(archive["milestones"]),
                        "lines": archive["lines"],
                        "review": roles["canary.archive"]["review"],
                    },
                    sort_keys=True,
                )
            )
