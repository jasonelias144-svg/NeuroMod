"""Run new policies inside the frozen v1 environments. No archived learner is invoked."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from neuromod2.control import MotorBank, balance, fit_motor
from neuromod2.planning import MapNavigator, RepeatableFields, TransitionModel
from neuromod2.sequence import AdaptiveTable, ContextMemory, CueAttention

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v1.0.0"))
from continuous_regime_shift import RegimeShiftCartPoleEnv
from executive_reversal_package import ReversibleOneTwoAXEnv
from gated_memory_challenge import DistractorTMazeEnv
from hard_challenges import KeyDoorMazeEnv
from intrinsic_motivation_sandbox import OpenEndedSandboxEnv
from open_ended_curriculum import (
    ChallengeSpec,
    ConfigurableChallengeEnv,
    build_unseen_hard_holdout,
)
from pomdp_memory_challenge import POMDPTMazeEnv
from world_model_imagination import NonStationaryCausalWorldEnv


def run_graph(env, graph, encode, reached, rng, episodes):
    solved = []
    for _ in range(episodes):
        state = encode(env.reset())
        while True:
            action = graph.choose(state, rng)
            obs, reward, done, _ = env.step(action)
            nxt = encode(obs)
            success = bool(reached(obs, reward))
            graph.observe(state, action, nxt, goal=success)
            state = nxt
            if success or done:
                solved.append(success)
                break
    return sum(solved[-20:])


def key_door(seed):
    rng = np.random.default_rng(seed)
    env, graph = KeyDoorMazeEnv(), TransitionModel(4)
    phases = []
    for phase in range(2):
        if phase:
            env.shift_world()
        phases.append(run_graph(env, graph, tuple, lambda obs, r: r == 1, rng, 120))
    return {"last_20_each": phases, "revisions": graph.revisions}


def cue_episodes(env, seed, count, model=None, *, contradictory=False):
    rng = np.random.default_rng(seed)
    examples, actions, rewards = [], [], []
    for i in range(count):
        goal = "LR"[i % 2]
        if contradictory:
            obs = env.reset(force_goal=goal, force_decoy="RL"[i % 2])
        else:
            obs = env.reset(force_goal=goal)
        cues = torch.zeros(32)
        while obs[0] != "JUNCTION":
            symbol, position = obs
            if symbol.startswith("CUE_"):
                cues[position] = 1 if symbol == "CUE_R" else -1
            obs, _, _, _ = env.step(0)
        if model is None:
            action = int(rng.integers(2))
        else:
            with torch.inference_mode():
                action = int(model(cues) > 0)
        _, reward, _, _ = env.step(action + 1)
        examples.append(cues)
        rewards.append(reward)
        actions.append(action)
    return torch.stack(examples), torch.tensor(actions), torch.tensor(rewards)


def cues(seed):
    results = []
    baselines = []
    for env_cls in (POMDPTMazeEnv, DistractorTMazeEnv):
        model = CueAttention(32)
        samples = cue_episodes(env_cls(seed=seed), seed, 120)
        model.fit_returns(*samples)
        _, _, rewards = cue_episodes(
            env_cls(seed=seed + 1, corridor_len=23),
            seed + 1,
            40,
            model,
            contradictory=env_cls is DistractorTMazeEnv,
        )
        results.append(int((rewards > 0).sum()))

        def baseline(cues, env_cls=env_cls):
            if env_cls is POMDPTMazeEnv:
                return torch.tensor(-1.0)  # the same choice at every blind junction
            return cues[cues.nonzero()[-1].item()]  # the last visible cue

        _, _, control = cue_episodes(
            env_cls(seed=seed + 1, corridor_len=23),
            seed + 1,
            40,
            baseline,
            contradictory=env_cls is DistractorTMazeEnv,
        )
        baselines.append(int((control > 0).sum()))
    return {
        "blind": results[0],
        "decoy": results[1],
        "stateless": baselines[0],
        "last_cue": baselines[1],
        "per_test": 40,
    }


def ax_run(model, seed, reverse, episodes, *, training=False, nested=True):
    env = ReversibleOneTwoAXEnv(seed=seed, reversed_rules=reverse)
    correct = count = 0
    for _ in range(episodes):
        memory = ContextMemory(("12", "ABC") if nested else ("ABC",))
        obs = env.reset()
        while True:
            key = memory.observe(obs[0])
            decision = model.predict(key)
            obs, reward, done, info = env.step(decision)
            if info["is_probe"]:
                correct += int(info["correct"])
                count += 1
                if training:
                    model.learn(key, decision, reward)
            if done:
                break
    return [correct, count]


def ax(seed):
    model, flat = AdaptiveTable(), AdaptiveTable()
    ax_run(flat, seed, False, 80, training=True, nested=False)
    ax_run(model, seed, False, 80, training=True)
    flat_score = ax_run(flat, seed + 500, False, 40, nested=False)
    before = ax_run(model, seed + 500, False, 40)
    shock = ax_run(model, seed + 500, True, 40)
    ax_run(model, seed + 100, True, 100, training=True)
    recovery = ax_run(model, seed + 500, True, 40)
    return {
        "flat": flat_score,
        "nested": before,
        "shock": shock,
        "recovery": recovery,
        "active_cells": len(model.cells),
    }


def cart(seed, *, snapshot=None):
    rng = np.random.default_rng(seed)
    bank = MotorBank()
    rounds = []
    for sign in [1, -1, 1]:

        def make(s, sign=sign):
            return RegimeShiftCartPoleEnv(seed=s, actuator_polarity=sign)

        def score(m):
            return np.mean([balance(make(seed + 100 + s), m) for s in range(4)])

        index = bank.adapt(score, lambda: fit_motor(make, rng), 180)
        scores = [balance(make(seed + 1000 + s), bank.motors[index]) for s in range(10)]
        rounds.append({"occupant": index, "mean_steps": float(np.mean(scores))})

    def make(s):
        return RegimeShiftCartPoleEnv(seed=s)

    instant = fit_motor(make, np.random.default_rng(seed), temporal=False)
    stateless = [
        balance(make(seed + 1000 + s), instant, temporal=False) for s in range(10)
    ]
    if snapshot is not None:
        snapshot.update(
            {
                "active": bank.active,
                "motors": [m.weight.tolist() for m in bank.motors],
                "stateless": instant.weight.tolist(),
            }
        )
    return {"regimes": rounds, "stateless_mean": float(np.mean(stateless))}


def sandbox(seed):
    # Calibrate on paired free-play streams. Only the action scripts are shared.
    left, right = (
        OpenEndedSandboxEnv(seed=seed + 100),
        OpenEndedSandboxEnv(seed=seed + 200),
    )
    fields = RepeatableFields(left.reset())
    probes = np.random.default_rng(seed + 300)
    for _ in range(100):
        left.reset()
        right.reset()
        for action in probes.integers(5, size=35):
            fields.compare(left.step(action)[0], right.step(action)[0])
    env = OpenEndedSandboxEnv(seed=seed)
    initial = env.reset()
    successes = run_graph(
        env,
        TransitionModel(5),
        fields.key,
        lambda obs, _: fields.combined_goal(initial, obs),
        np.random.default_rng(seed),
        180,
    )
    return {"last_20": successes, "variable_channels": sorted(fields.unstable)}


def causal(seed):
    def encode(obs):
        return (
            tuple(obs["pos"]),
            obs["has_crystal"],
            obs["has_catalyst"],
            obs["has_alloy"],
            obs["has_masterwork"],
        )

    graph = TransitionModel(5)
    env = NonStationaryCausalWorldEnv(seed=seed)
    rng = np.random.default_rng(seed)
    phases = []
    for regime in (1, 2):
        env.regime = regime
        phases.append(
            run_graph(
                env, graph, encode, lambda obs, _: obs["has_masterwork"], rng, 240
            )
        )
    return {"last_20_each": phases, "revisions": graph.revisions}


def curriculum(seed):
    from neuromod2.curriculum import ChallengeCourse, DirectionPolicy

    rng = np.random.default_rng(seed)
    policy, course = DirectionPolicy(), ChallengeCourse()
    while course.level <= 3:
        n = course.level + 2
        # New starting tasks vary their start, target and key on each generation.
        points = rng.choice(n * n, 3, replace=False)
        start, key, goal = [tuple(map(int, divmod(int(x), n))) for x in points]
        spec = ChallengeSpec(
            course.level, "practice", n, start, goal, (key,), (), 8 * n, 0, float(n)
        )
        env = ConfigurableChallengeEnv(spec)
        obs = env.reset()
        while True:
            action = int(rng.integers(4))
            nxt, _, done, _ = env.step(action)
            policy.learn_move(obs["pos"], nxt["pos"], action)
            obs = nxt
            if done:
                break
        solved, _ = navigate(env, policy)
        course.record(solved)
    holdout = ConfigurableChallengeEnv(build_unseen_hard_holdout(), sparse_only=True)
    success, steps = navigate(holdout, policy)
    return {
        "generations": course.level - 1,
        "practice_episodes": course.episodes,
        "holdout_solved": success,
        "holdout_steps": steps,
    }


def navigate(env, policy):
    obs = env.reset()
    nav = MapNavigator(policy.preference)
    while True:
        obs, _, done, info = env.step(nav.choose(obs))
        if done:
            return bool(info["solved"]), info["steps"]


PROBES = (key_door, cues, ax, cart, sandbox, causal, curriculum)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 36, 42, 99])
    p.add_argument("--only", choices=[fn.__name__ for fn in PROBES])
    args = p.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        for fn in PROBES:
            if args.only is None or args.only == fn.__name__:
                print(
                    json.dumps(
                        {"seed": seed, "probe": fn.__name__, "result": fn(seed)}
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
