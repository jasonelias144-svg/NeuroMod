# NeuroMod2 v1.0.0

A from-scratch, CPU-first Python edition of the original v1 design. The installable package contains the learners, recursive offices, local memory and planners. Python's SQLite must include FTS5. Install a CPU PyTorch wheel for your platform if needed, then install this directory with `python -m pip install ./neuromod2` from the repository root.

```sh
neuromod2 train resident.sqlite --seed 7
neuromod2 predict resident.sqlite 1 0 0
neuromod2 recall resident.sqlite training
```

Each command runs in its own process. The four-parameter binary classifier learns a sign rule in PyTorch. SQLite retains its parameters and one verified observation after held-out evaluation. See the [source comparison, benchmark protocol and coverage](https://github.com/jasonelias144-svg/NeuroMod/blob/codex/neuromod2-v1/study/neuromod2-v1/README.md) for the larger modules and tests.

To use the packaged executive immediately, play a sequence of outer cues (1 or 2), inner cues (A, B or C), and probes (X, Y or Z).

```sh
neuromod2 sequence 1 B Y 2 A X 2 B Y
# [0, 0, 1, 0, 0, 1, 0, 0, 0]
```

The command loads locally trained weights. A 1 marks a predicted target. The original v1 reversal task changes which pairing is rewarded in each outer context. The shipped executive learned the final, reversed condition.

For another model to occupy a role, supply an object with a `predict(features)` method to `Office(name, occupant)`. An `Assembly` can sit in another assembly. Both support `invoke(features, verify, domain=..., limits=...)`. The verifier belongs to the caller. The `Resident` interface composes verified episodic answers with the local classifier on the same decision. For example, with a trained database from the CLI:

```python
from neuromod2 import Memory, Resident

with Memory("resident.sqlite") as memory:
    resident = Resident("sign", memory)
    reply = resident.decide("calibration", [1, 0, 0], verify=lambda label: label == 1)
    print(reply.status, reply.value, reply.path)
```

When installing from the ZIP, unzip it and run `python -m pip install .` inside its top-level directory. It also contains the unit tests (`python -m pytest -q tests`). A checkout adds the original worlds and the five-seed comparison harness.
