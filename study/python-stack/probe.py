"""Compare the v1 learner with NumPy/PyTorch, then test recall and learning after restart."""
import json
import platform
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reference/python/v1.0.0"))
from cls_module_memory import ModuleMemoryDB
from neurogenic_kernel import MicroPerceptronBackend

SEEDS = (7, 19, 36, 42, 99)
RATE = 0.4
EPISODE = "lantern rehearsal"


def examples(stream, pairs):
    rng = np.random.default_rng(stream)
    positive = rng.uniform(-1, 1, size=(pairs, 3))
    positive[:, 0] = rng.uniform(0.8, 1.4, size=pairs)
    rows = np.concatenate([positive, -positive])
    rows = rows[rng.permutation(len(rows))]
    return rows, (rows[:, 0] > 0).astype(np.float64)


def neuron():
    model = torch.nn.Linear(3, 1, dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    return model


def train_neuron(rows, labels):
    archived = MicroPerceptronBackend("archived", lr=RATE)
    weights = np.zeros(3)
    bias = 0.0
    model = neuron()
    optimizer = torch.optim.SGD(model.parameters(), lr=RATE)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    max_error = 0.0

    for row, target in zip(rows, labels):
        prediction = 1 / (1 + np.exp(-(row @ weights + bias)))
        archived_prediction = archived.train_step(row.tolist(), float(target))
        np.testing.assert_allclose(prediction, archived_prediction, atol=1e-12, rtol=0)
        delta = RATE * (target - prediction)
        weights += delta * row
        bias += delta

        optimizer.zero_grad()
        logit = model(torch.from_numpy(row)).squeeze()
        loss_fn(logit, torch.as_tensor(target)).backward()
        optimizer.step()

        expected = np.r_[weights, bias]
        observed = np.r_[model.weight.detach().numpy().ravel(), model.bias.item()]
        original = np.r_[archived.weights, archived.bias]
        for values in (observed, original):
            max_error = max(max_error, float(np.max(np.abs(values - expected))))
            np.testing.assert_allclose(values, expected, atol=1e-12, rtol=0)

    return model, max_error


def train(directory, seed):
    train_stream, _, memory_stream = np.random.SeedSequence(seed).spawn(3)
    rows, labels = examples(train_stream, 32)
    model, max_error = train_neuron(rows, labels)
    torch.save(model.state_dict(), directory / "neuron.pt")
    ticket = int(np.random.default_rng(memory_stream).integers(1, 2**31))
    memory = ModuleMemoryDB(str(directory / "episodes.db"))
    try:
        memory.store_experience(EPISODE, {"ticket": ticket}, verified=True)
        memory.store_experience(EPISODE, {"ticket": -1}, verified=False)
    finally:
        memory.close()
    return ticket, max_error


def read_back(directory, seed):
    _, test_stream, _ = np.random.SeedSequence(seed).spawn(3)
    rows, labels = examples(test_stream, 16)
    result = {}
    for load_weights in (False, True):
        model = neuron()
        if load_weights:
            model.load_state_dict(torch.load(directory / "neuron.pt", weights_only=True))
        model.eval()
        with torch.inference_mode():
            logits = model(torch.from_numpy(rows)).squeeze(-1).numpy()
        correct = int(np.count_nonzero((logits >= 0) == labels))
        for load_memory in (False, True):
            database = "episodes.db" if load_memory else "empty.db"
            memory = ModuleMemoryDB(str(directory / database))
            try:
                hits = memory.retrieve_few_shot(EPISODE)
            finally:
                memory.close()
            key = f"weights={int(load_weights)},memory={int(load_memory)}"
            result[key] = [correct, [hit["output"]["ticket"] for hit in hits]]
    return result


def check_growth():
    # Add a zero-initialized branch to an existing scalar predictor.
    branches = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(()))])
    optimizer = torch.optim.SGD(branches.parameters(), lr=0.1)
    added = torch.nn.Parameter(torch.zeros(()))
    branches.append(added)
    for enrolled in (False, True):
        if enrolled:
            optimizer.add_param_group({"params": [added]})
        branches.zero_grad()
        loss = (sum(branches) - 1).square()
        loss.backward()
        if added.grad is None or added.grad.item() == 0:
            raise AssertionError("New branch should receive a gradient on both steps")
        optimizer.step()
        if (added.item() != 0) != enrolled:
            raise AssertionError("New weight should move only after optimizer enrollment")
        print(f"enrolled={enrolled} gradient={added.grad.item():.3g} weight={added.item():.3g}")


def run():
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, "
          f"PyTorch {torch.__version__}, SQLite {sqlite3.sqlite_version}", flush=True)
    check_growth()
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as temp:
            ticket, error = train(Path(temp), seed)
            output = subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), "--reopen", temp, str(seed)],
                text=True,
            )
        result = json.loads(output)
        expected = {
            "weights=0,memory=0": [16, []], "weights=0,memory=1": [16, [ticket]],
            "weights=1,memory=0": [32, []], "weights=1,memory=1": [32, [ticket]],
        }
        if result != expected:
            raise AssertionError((seed, result, expected))
        print(f"seed={seed} max_parameter_error={error:.3g} {json.dumps(result)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--reopen":
        print(json.dumps(read_back(Path(sys.argv[2]), int(sys.argv[3]))))
    else:
        run()
