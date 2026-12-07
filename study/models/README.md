# Replaceable model roles

A role has a stable ID, architectural order and typed input/output contract. Its occupant carries a model profile and an implementation of the existing Rust Module trait. The controller can replace the occupant between calls and restore the previous live instance, including its local state. Each role and its parent stay in place throughout. This API is for a single-threaded graph.

## Starting an order-1 role

For each base role, choose the smallest local learner that can carry its responsibility. The Rust types `Role<I, O>` and `Occupant<I, O>` make this distinction explicit. Order describes the role's place in the graph. Replacing its occupant preserves that order and the contract. Each occupant keeps its own learned state.

The [numerical-sense office](../../rust/src/v3/senses.rs) accepts three readings with an optional training label. Its initial occupant keeps one count and a three-number mean for each of four classes. It starts with empty state and learns in-process. The five-seed sensory replay uses this office directly. It needs only Rust and the supplied Python test world. TriNet, an Involute network, or a neurogenic network are candidate occupants for future responsibilities. The choice depends on the task.

Run the native Rust checks with `cargo test --offline --locked --manifest-path rust/Cargo.toml`. Each stage can test its new behavior with its own lightweight occupant. Repeat the live comparison below when investigating a specific model or adapter.

## Optional live-model experiment from v1–v3

The live experiment builds one three-level hierarchy for the selected historical stage. The specialist answers, the reviewer receives that answer and the task, and the coordinator receives the reviewer's answer and the task. Each level can disagree. The sequence of occupants (specialist, reviewer, coordinator) is SSS, QSS, QQS, QQQ, SSS. The caller supplies two choices to the grammar and scores the answer separately after inference. The grammar contains both choices on every call. This is a model-interchange test and a small behavioral probe; full stage suites have their own measurements.

The small model used in this experiment is [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c). The larger backend is the project's earlier [Qwen2.5-3B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe). The launcher pins the SHA-256 of both files, selects the small model by default, starts its own loopback-only servers, checks the returned model and generation usage, and stops those servers on exit. Each model's weights remain external to Git. This pairing is a tested baseline, with no claim of a universal minimum model size.

Run from the root with Python and Cargo on PATH, llama.cpp (tested CPU build 12780, 09c141064) and the two GGUF files:

```sh
python3 study/models/run.py --mode matrix --server /path/to/llama-server \
  --small-weights /path/to/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  --large-weights /path/to/qwen2.5-3b-instruct-q4_k_m.gguf
```

Rust owns the graph and the role replacement. A small standard-library Python bridge serializes each request to the local inference server. The interchange API accepts any compatible module; the live fixture constrains generation to a two-choice decision and treats protocol failures separately from incorrect choices. The output is TSV, one row per inference. Phase 0 is the original all-default configuration and phase 4 is its restoration.


Invoking this optional launcher without a mode loads only SmolLM2. Supply `--server` and `--small-weights` to run the two cases once with all three roles occupied by the lightweight model. For a larger-only run, supply `--mode large`, `--server` and `--large-weights`. The switch-and-restore experiment above uses `--mode matrix`.
