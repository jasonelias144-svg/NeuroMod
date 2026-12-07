# v1.0.0 evidence

The first prompt asked whether small specialists could be coordinated and presented through the same interface as a single model. The December 5 freeze goes further. It includes working memory, adaptive routing, neural growth and pruning, simulated control problems, and a curriculum that generates new challenges. The original ten benchmarks exercise different combinations of modules. A successful reload exercises the exported executive on its reversed-rule 1-2-AX task.

## Python reproduction on December 7, 2026

The supplied [NeuroMod-v1.0.0.zip](../../packages/NeuroMod-v1.0.0.zip) is 192,412 bytes, SHA-256 `a69a7ea5b90ac2d2a6efb049bbbcf1043a685299a9cbc621c3f10d122acd9833`. [All 51 members](../../reference/python/v1.0.0) matched the ZIP byte for byte after removal of the common top-level directory. The pre-release budget excerpt also occurs verbatim in the frozen `fractal_ummi_v2.py`.

- The shipped test command passed **96 tests**, using Python 3.12.14 and the standard library. Its manifest lists 33 test modules.
- A fresh run of the complete ladder passed **10/10**. Every rung record, including scores and details, matched the archived `benchmarks.json`. Only elapsed time differed in that file. The exported executive weights and blueprint matched byte for byte.
- The shipped verifier checked four files, loaded 244 neurons, and passed the untrained-on-reload reversed-rule probe. The pre-exported model and the freshly regenerated export each passed this check.
- A separate five-seed rerun of the blind T-maze changed the random seed for both the environment and the policy. Each pair used the same seed, 160 training episodes and an eight-step corridor. The memory-equipped agent solved 97.5–100% of the last 40 episodes at every seed and followed each cue correctly in the separate greedy probe. The stateless agent scored 0–27.5% over those windows. These scores include learning to navigate the maze. They are not accuracies on a forced choice between two arms. [Per-seed scores](maze_results.tsv)

## First Rust reconstruction

One Rust `Module` interface accepts a request and a delegation budget. It can front a specialist or a group of specialists. This first implementation uses deterministic local functions so routing and verification can be observed independently of a model. A group tries its children, checks each candidate against an independent predicate and remembers a successful fallback for the next call. A test exercises that behavior through two levels of grouping.

Both languages use [the same four cases](cascade.tsv). Starting with 4 as input, the specialists can add one or double the input. Only the verifier knows which output the caller requires.

| Case | Frozen Python | Rust |
| --- | --- | --- |
| Verifier accepts 5 | Returns 5, `ok` | Returns 5, `Ok` |
| Verifier accepts 8 | Falls back, returns 8, `ok` | Falls back, returns 8, `Ok` |
| Verifier requires 7 | Both checks fail, returns 5 with `ok` | Returns `NoVerifiedCandidate` |
| Parent has zero depth, verifier accepts 5 | Still delegates and returns 5 with `ok` | Returns `BudgetExhausted` |

Rust reserves a fraction of the remaining allowance for each child. At depth two with 20 milliseconds and ten tokens, the original default slice grants 100 milliseconds and 64 tokens. The new default slice grants 12 milliseconds and six tokens. Reservations bound the declared allocations within a group. Measuring a real backend's consumption or cancelling it at a wall-clock deadline remains future work. Rust uses the most recently verified peer as its first choice. Python's weighted trust and confidence updates are a separate comparison still to make.

The seven Rust tests cover the budget rules and the first compositional routing behavior. The ten-task ladder and the multi-seed results above are Python measurements. A second Rust experiment tests the memory mechanism in the original Python maze.

## Rust working-memory experiment

A Rust specialist learns which arm to choose from the terminal reward. It can run alone or behind a second module that remembers the start cue. The Python driver owns the original environment and only sends the current observation to the Rust process during play. Both conditions walk forward in the corridor by design. At the junction the learner must select an arm. This isolates the value of carrying the cue through the same specialist interface.

At each of five seeds, each condition trained for 160 episodes in an eight-step corridor, then froze its policy. Evaluation included 20 left and 20 right cues in shuffled order at both the training length and a held-out length of 23. At both lengths and every seed, the agent with memory solved 40/40 and the agent without memory solved 20/40. This controlled arm-choice result and the Python full-navigation scores measure different tasks. The Rust experiment does not implement the original neurogenic learner or establish overall parity with its ten rungs. [Per-seed counts](rust_maze_results.tsv) · [Rust learner and memory module](../../rust/examples/maze.rs) · [Driver using the frozen environment](check_rust_maze.py)

The later [model interchange check](../models/README.md) equips the v1 Rust checkout with stable roles. [Real-weight v1 calls](model-switch.tsv) record the specialist, reviewer and coordinator receiving the same two remembered-cue tasks across five model configurations.
