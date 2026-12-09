"""Drive the Rust memory comparison inside the historical Python T-maze."""
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v1.0.0"))
from pomdp_memory_challenge import POMDPTMazeEnv


def episode(worker, env, goal=None):
    observation = env.reset(force_goal=goal)
    while True:
        print(observation[0], file=worker.stdin, flush=True)
        action = int(worker.stdout.readline())
        observation, _, done, info = env.step(action)
        if done:
            print("win" if info["solved"] else "lose", file=worker.stdin, flush=True)
            return info["solved"]


def measure(binary, condition, seed):
    with subprocess.Popen([binary, condition], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as worker:
        env = POMDPTMazeEnv(corridor_len=8, seed=seed)
        for _ in range(160):
            episode(worker, env)
        print("evaluate", file=worker.stdin, flush=True)
        result = []
        for length in (8, 23):
            env = POMDPTMazeEnv(corridor_len=length, seed=seed)
            goals = ["L", "R"] * 20
            random.Random(seed + length).shuffle(goals)
            result.append(sum(episode(worker, env, goal) for goal in goals))
        worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError("Rust maze worker failed")
        return result


if __name__ == "__main__":
    print("seed\tstateless_8\tmemory_8\tstateless_23\tmemory_23")
    for seed in (7, 19, 36, 42, 99):
        plain, memory = [measure(sys.argv[1], mode, seed) for mode in ("stateless", "memory")]
        print(seed, plain[0], memory[0], plain[1], memory[1], sep="\t")
