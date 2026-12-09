"""Compare Python and Rust on identical archived-world observations; score outside Rust."""
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v2.0.0"))
from purpose_aligned_intuition import (
    MultiPurposeSubtleWorld, PurposeAlignedIntuitionExecutive, GoalBlindIntuitionAgent
)

TAGS = dict(GATHER_ENERGY="energy", DISCOVER_RELIC="discovery", FORGE_ALLIANCE="alliance",
            AMBUSH="hazard")


def replay(binary, seed):
    world = MultiPurposeSubtleWorld(seed=seed)
    original = PurposeAlignedIntuitionExecutive(world, seed=seed + 2)
    blind = GoalBlindIntuitionAgent(world, seed=seed + 1)
    # Both gated agents receive the source world's cue vocabulary up front.
    # Hide all word/sector clues from Rust behind an arbitrary bijection for each seed.
    words = sorted(set(world.noise_pool).union(*world.cues_by_kind.values()))
    tokens = [f"x{i}" for i in range(len(words))]
    random.Random(seed).shuffle(tokens)
    encode = dict(zip(words, tokens))
    rows = []
    with subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        def send(*fields):
            print(*fields, sep="\t", file=p.stdin, flush=True)
        for (s, kind), cues in world.cues_by_kind.items():
            send("associate", s, TAGS[kind], " ".join(encode[c] for c in cues))
        for i in range(30):
            goal = original.purpose.active_purpose
            scene = world.sample_episode(goal, force_red_herring=(i % 5 == 0))
            py_choice, _ = original.choose_sector(scene)
            blind_choice = blind.choose_sector(scene)
            warnings = "" if scene.surface_warning_sector is None else str(scene.surface_warning_sector)
            send("scene", warnings, *(" ".join(encode[c] for c in tick) for tick in scene.ambient_ticks))
            rust_goal, suggestion, selected, vetoed = p.stdout.readline().strip().split("\t")
            if rust_goal != TAGS[goal]:
                raise AssertionError(f"goal trajectory differs at seed {seed}, episode {i}")
            rust_choice = None if selected == "-" else int(selected)
            actual = scene.sector_contents.get(rust_choice)
            rows.append((scene.sector_contents[py_choice] == goal, actual == goal,
                         scene.sector_contents[blind_choice] == goal, actual == "AMBUSH",
                         vetoed == "true", rust_choice == py_choice))
            original.purpose.update_self_determined_purpose(scene.sector_contents[py_choice])
            send("outcome", TAGS.get(actual, "none"))
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Rust simulation failed")
    return [sum(col) for col in zip(*rows)]


if __name__ == "__main__":
    print("seed\tepisodes\tpython_aligned\trust_aligned\tblind_aligned_to_shared_goal\trust_hazards\trust_vetoes\tsame_choice")
    for seed in (7, 19, 36, 42, 99):
        print(seed, 30, *replay(sys.argv[1], seed), sep="\t")
