"""Let the Rust planner act in the frozen Python world. Blocked actions are learned on failure."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v3.0.0"))
from hierarchical_action_planner import DynamicHorizonWorld, GRAND_GOALS, HierarchicalActionPlanner, WORLD_OPERATORS

symbols = sorted(set().union(*(op.produces | op.requires for op in WORLD_OPERATORS)))
assert len(symbols) <= 16
bits = {name: 1 << i for i, name in enumerate(symbols)}
def mask(facts):
    return sum(bits[fact] for fact in facts)

def replay(binary):
    world = DynamicHorizonWorld(seed=7)
    # Use the same memory contents and goal-scoped retrieval as the reference learner.
    library = HierarchicalActionPlanner(seed=7)
    blocked = set()
    print("step\tgoal\tdecision\tfeedback")
    step = 0
    for goal in GRAND_GOALS:
        may_review = True
        while step < 32:
            head = f"{mask(world.facts)} {bits[goal]} {int(may_review)}"
            lines = [f"{i} {mask(op.requires)} {mask(op.produces)}" for i, op in enumerate(WORLD_OPERATORS)
                     if op.name in library.known_ops and op.name not in blocked]
            response = subprocess.run([binary], input="\n".join([head, *lines]), check=True,
                                      capture_output=True, text=True).stdout.strip()
            if response == "DONE":
                assert goal in world.facts
                break
            step += 1
            if response == "REVIEW":
                assert may_review
                recalled = library._execute_internal_memory_review(goal)
                assert recalled > 0
                may_review = False
                decision, feedback = response, f"recalled {recalled} operators"
            else:
                decision = WORLD_OPERATORS[int(response)].name
                ok, feedback = world.execute_external(decision)
                if not ok:
                    assert feedback == f"BLOCKED:{decision}"
                    blocked.add(decision)
            print(step, goal, decision, feedback, sep="\t")
        else:
            raise AssertionError("Planner exhausted the episode")
    assert set(GRAND_GOALS) <= world.facts
    assert len(world.disruptions_triggered) == len(blocked) == library.memory_review_actions == 2

if __name__ == "__main__":
    replay(sys.argv[1])
