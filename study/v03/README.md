# NeuroMod v3.0.0

Version 3 adds a loop from observation to creation, followed by a check against the world. Two especially clear tests in the original are a detuned actuator that must learn again from its actual output and a planner that must consult memory when an expected resource disappears.

## Original release

[Supplied ZIP](../../packages/NeuroMod-v3.0.0.zip) · [64-file Python snapshot](../../reference/python/v3.0.0) · [Supplied ladder](../../reference/python/v3.0.0/dist/NeuroMod-O3-v3.0.0/benchmarks.json)

The 290,705-byte ZIP has SHA-256 `4f6099d1683b85b4d3a9b1ee856ac1e50c89a8719310d1f95efb14baee599d71`. Each member matches its expanded counterpart. Python 3.12.14 passed 114 tests on December 7, 2026. A fresh 23-rung run matched every stored rung, including the detailed measurements. It also regenerated the blueprint and executive weights byte for byte. The supplied artifact verifier checked four files and loaded the 244-neuron executive.

## Rust reconstruction

The same dependency-free Rust crate now carries three stages. Each v3 row below identifies what the compact reconstruction measures. The 23-rung numerical results above belong to the Python release.

| Original rung | Rust mechanism and evidence | Extent |
| --- | --- | --- |
| 18. Multimodal sensation | Five evidence slots vote with confidence weights. Ties and missing evidence abstain. A separate numerical classifier learns class centroids. It classified 400/400 held-out temperature, pressure and flux readings from the archived generator across five seeds. | The sample classes are well separated. The release's five raw encoders and jamming benchmark are broader. [Sensory replay](senses.tsv) |
| 19. Checked creation | The actuator compares the requested output with an independently returned measurement. With a seven-unit offset it issued 30 then 23 to produce a measured 30. The learned offset carried to a second target. | A one-dimensional additive drift test. Missing readback and exhausted retries fail. |
| 20. Learning through creation | Recognition opens practice. A separate verified creation completes the frontier. Repeated unproductive attempts stall it. | Controlled inputs test the graduation rule. The original runs a seven-frontier curriculum. |
| 21. Poetry revision | An acrostic editor preserves lines that meet the form, revises a failing line and leaves the whole draft intact if a later constraint cannot be met. | Supplied candidate lines, initial letters and word counts. The Python benchmark covers five poetic forms. |
| 22. Speculation and grounding | A generator proposes routes. An independent graph verifier rejects a fictional shortcut and accepts a supported route. The bounded search can abstain. | A finite proposal stream and an external predicate. Generative quality and the Python discard rate are separate questions. |
| 23. Multi-step planning | The Rust planner acts one decision at a time in the original Python world. After two real failed actions it requested memory twice, used the recalled options, opened the observatory and powered the beacon. | The reference provides the simulator and contents of goal-scoped memory. Rust chooses when to recall and which external action to try. [Full episode](planning.tsv) |

## Live model substitution

Each of the three Rust versions was built and run separately with the same switchable role API. The graph retained its specialist, reviewer and coordinator throughout. Two local quantized models occupied those roles in turn. S denotes SmolLM2-135M-Instruct, Q denotes Qwen2.5-3B-Instruct. Each cell gives correct answers out of six decisions across two tasks and three levels.

| Rust stage and task | SSS | QSS | QQS | QQQ | Restored SSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| [v1, remembered maze cue](../v01/model-switch.tsv) | 3/6 | 4/6 | 4/6 | 4/6 | 3/6 |
| [v2, sector selection after a change of purpose](../v02/model-switch.tsv) | 3/6 | 4/6 | 4/6 | 4/6 | 3/6 |
| [v3, available energy source for a beacon](model-switch.tsv) | 3/6 | 4/6 | 5/6 | 6/6 | 3/6 |

All 90 calls returned the intended occupant and generated tokens. Each stage also ran separately with only the small model loaded and with only Qwen loaded. All 36 standalone replies reproduced their matching matrix rows. Returning to the default reproduced its original answers. Each reviewer sees the task and its child's reply, so the six decisions in a cell are correlated. With only two distinct cases per stage, this test establishes compatibility and exposes some mistakes. It cannot rank the models generally. SmolLM2's particular answers warrant a verifier when a wrong action matters.

The [model runner](../models/README.md) includes weight hashes, configuration choices and commands. It verifies role identity, a two-choice output contract and positive generation usage independently of task accuracy. The two-choice protocol measures model decisions at all three orders. The wider deterministic stage checks exercise different mechanisms.

## Reproduce

With Python and Cargo available, run the archive, benchmark, Rust and paired replay checks. They use synthetic test worlds and a temporary export directory.

```sh
sh study/v03/check.sh
```

The live model experiment uses llama.cpp and the two external GGUFs. Run the [same command](../models/README.md) from each stage's own checkout to reproduce the corresponding workload.
