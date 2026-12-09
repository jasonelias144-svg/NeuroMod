"""Audit typed Rust peer claims with one-step outcomes from the original shifting world."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v2.0.0"))
from multi_agent_society import DOMAINS, MultiDomainSocietyWorld


def replay(binary, seed):
    world = MultiDomainSocietyWorld(seed=seed)
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        def send(*parts):
            print(*parts, file=p.stdin, flush=True)
        def reply():
            return p.stdout.readline().strip()
        def known(domain, stage):
            send("action", domain, stage)
            return reply()
        def check(domain, stage, action):
            send("claim", 1, domain, stage, action)
            send("verify")
            assert reply() == f"probe {domain} {stage} {action}"
            result = world.step(DOMAINS[domain], stage, action)
            send(result.stage_after, "hazard" if result.is_hazard else "safe")
            return reply()

        originals = {}
        for i, name in enumerate(DOMAINS):
            for stage in range(world.num_stages):
                action, _ = world.get_initial_truth(name, stage)
                originals[i, stage] = action
                assert known(i, stage) == "-"
                assert check(i, stage, action) == "accepted"
                assert known(i, stage) == str(action)

        changes = world.trigger_causal_shift(DOMAINS[:2])
        revoked = 0
        for name, stages in changes.items():
            i = DOMAINS.index(name)
            for stage, old, new in stages:
                assert check(i, stage, old) == "rejected"
                assert known(i, stage) == "-"
                revoked += 1
                assert check(i, stage, new) == "accepted"
                assert known(i, stage) == str(new)
        for (i, stage), action in originals.items():
            if i >= 2 or stage == 0:
                assert known(i, stage) == str(action)
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Rust social worker failed")
    return len(originals), revoked, len(originals) - revoked


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    print("seed\tinitial_verified\tstale_revoked_and_replaced\tunaffected_retained")
    for seed in (7, 19, 36, 42, 99):
        print(seed, *replay(sys.argv[1], seed), sep="\t")
