# NeuroMod

Can a group of locally runnable specialists present the same interface as one specialist? NeuroMod explores that question by building and testing successive versions. Gemini wrote the historical Python implementation. Codex is rebuilding the design in Rust from the original questions and comparing observable behavior at each stage.

| Version | Original | Reproduction and reconstruction |
| --- | --- | --- |
| 1.0.0 | [Frozen Python tree](reference/python/v1.0.0) | [Benchmarks, new probes and Rust progress](study/v01/README.md) |

The first study covers v1 through v25 in order. Each snapshot keeps its original notices. The v1 Python release identifies Apache-2.0 in its source and metadata. The original notice is in the snapshot and a full copy of the license is alongside it. The rebuilding work has no public release tag yet.

Run the current stage checks with Python 3.10+ and Rust/Cargo on PATH. Python 3.12.14 and Rust 1.91.1 were used for the recorded run.

```sh
sh study/v01/check.sh
```

## NeuroMod2

[NeuroMod2 v1.0.0](neuromod2/README.md) begins a separate Python/PyTorch line using the original v1 package as its reference. The [five-seed study](study/neuromod2-v1/README.md) covers the ten historical challenge topics, numerical and SQLite compatibility, and the reversed-rule executive included in the [installable source ZIP](packages/NeuroMod2-v1.0.0.zip).
