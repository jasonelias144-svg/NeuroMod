# NeuroMod

Can a group of locally runnable specialists present the same interface as one specialist? NeuroMod explores that question by building and testing successive versions. Gemini wrote the historical Python implementation. Codex is rebuilding the design in Rust from the original questions and comparing observable behavior at each stage.

An order-1 role describes a job and its input/output contract. The graph calls that role. A separate occupant supplies the implementation and holds what it learns. Development starts with the smallest local occupant that can do the job. For example, the numerical-sense role starts empty and learns from labeled readings in-process. Larger models can later implement the same contract. [Role design and optional model experiments](study/models/README.md).

| Version | Original | Reproduction and reconstruction |
| --- | --- | --- |
| 1.0.0 | [ZIP](packages/NeuroMod-v1.0.0.zip) · [Frozen Python tree](reference/python/v1.0.0) | [Benchmarks, new probes and Rust progress](study/v01/README.md) |
| 2.0.0 | [ZIP](packages/NeuroMod-v2.0.0.zip) · [Frozen Python tree](reference/python/v2.0.0) | [Seven new mechanisms and paired replays](study/v02/README.md) |
| 3.0.0 | [ZIP](packages/NeuroMod-v3.0.0.zip) · [Frozen Python tree](reference/python/v3.0.0) | [Reconstruction, paired replays and model swaps across three stages](study/v03/README.md) |
| 4.0.0 | [ZIP](packages/NeuroMod-v4.0.0.zip) · [Frozen Python tree](reference/python/v4.0.0) | [Four simulated bodies, a paired memory experiment and the Rust replay](study/v04/README.md) |

The [engineering decision register](study/design/README.md) traces the full conversation through v77 and identifies earlier requirements to preserve during the first v1–v25 study. The [SQLite contract](study/design/sqlite.md) describes what survives a restart and which gaps remain in Rust.

The first study covers v1 through v25 in order. Each snapshot keeps its original notices. The four Python releases identify Apache-2.0 in their source and metadata. The original notice is in each snapshot and a full copy of the license is alongside it. The rebuilding work has no public release tag yet.

Run the current stage checks with Python 3.10+ and Rust/Cargo on PATH. Python 3.12.14 and Rust 1.91.1 were used for the recorded run.

```sh
sh study/v01/check.sh
sh study/v02/check.sh
sh study/v03/check.sh
sh study/v04/check.sh
```
