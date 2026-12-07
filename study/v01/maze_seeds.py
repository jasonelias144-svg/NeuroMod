"""Repeat rung 2 with paired seeds for the policy and the environment."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference/python/v1.0.0"))
from pomdp_memory_challenge import (
    ThreadSafeScratchpad, TraceNeurogenicPolicyBackend, SwappableOrder1Module,
    WorkingMemoryOrder2Module, run_pomdp_experiment,
)


def run(seed, memory):
    pad = ThreadSafeScratchpad()
    policy = TraceNeurogenicPolicyBackend(seed=seed)
    agent = SwappableOrder1Module("leaf", ["pomdp"], pad, policy)
    if memory:
        agent = WorkingMemoryOrder2Module("memory", agent, pad)
    return run_pomdp_experiment("paired-seed check", agent, policy, pad,
                                corridor_len=8, episodes=160, seed=seed)


if __name__ == "__main__":
    print("seed\tstateless_late\tmemory_late\tmemory_greedy_left\tmemory_greedy_right")
    for seed in (7, 19, 36, 42, 99):
        baseline, memory = run(seed, False), run(seed, True)
        print(seed, baseline.late_accuracy, memory.late_accuracy, memory.greedy_left_solved,
              memory.greedy_right_solved, sep="\t")
