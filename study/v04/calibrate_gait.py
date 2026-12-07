"""Choose two gait parameters on one nominal virtual track; campaign worlds are held out."""
from itertools import product
import sys
from replay import physics, resident, walk

def main(binary):
    best = None
    print("cadence_hz\thip_center\tmeters\tfell")
    for hz, center in product((1.2,1.8,2.4,3.0), (-0.25,0.0,0.25,0.5)):
        with resident(binary, "--gait", str(hz), str(center)) as ask:
            meters, fell, _ = walk(ask, physics.NOMINAL_DOMAIN, 2026)
        rank = (not fell, float(meters))
        if best is None or rank > best[0]:
            best = rank, hz, center
        print(hz, center, meters, fell, sep="\t")
    with resident(binary) as ask:
        meters, fell, _ = walk(ask, physics.NOMINAL_DOMAIN, 2026)
    if (not fell, float(meters)) != best[0]:
        raise RuntimeError("Default gait did not reproduce the best nominal trial")
    print(f"Selected {best[1]} Hz and {best[2]} radians", file=sys.stderr)

if __name__ == "__main__":
    main(sys.argv[1])
