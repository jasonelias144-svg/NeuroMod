# NeuroMod2 v31.0.0 — When two stations disagree about a reading

Gemini’s original v31 adds a repository audit, a checked edit on a copy of the code, a JavaScript/Python/SQLite event bridge and a wider coder. Codex rebuilt the bridge and continued the same five native PyTorch residents from the published v30 checkpoints. This study asks whether an interface can carry valid readings while the receiver still misunderstands their order.

## Original and independent rebuild

The original capstone regenerated its four bridge files from fixed templates. Its auditor examined 207 top-level Python modules. Its refactoring exercise inserted a supplied helper and rejected a deliberately incorrect edit. Starting with the delivered v30 arrays and databases, 48 training steps reproduced all seven v31 arrays exactly at step 628. All five v31 certification suites passed. The archived code’s wider discovery run had two import errors in 366 entries. The existing metadata adapter ran 368 tests successfully. The archived loss decrease from 5.2817 to 0.5754 uses 256 examples from the training set. [Original replay](original-replay.json) · [Certificate](certificate.json)

The two original bridge paths disagreed over a numeric string and a blank language tag. JavaScript rejected both, while the Python store wrote both to SQLite. The native bridge runs the same incoming batch through Node and Python, with deterministic retention of the 16 highest-salience events. Of 27 offers, 24 crossed the JavaScript boundary. The expected 16 survived reopening the database. An invalid batch left the stored rows intact. [Original comparison](original-contract.json) · [Native comparison](bridge-results.json)

## Two rounds with the same residents

1. The coding round widened two hidden layers from 960 to 1,024 and trained the coder for 20 updates. Across seeds 7, 19, 36, 42 and 99, next-token accuracy on 419 held-out contexts from two new bridge modules went from 45.4% to 46.3%. The v27 set rose from 39.9% to 41.0%. The v29 set fell from 43.6% to 41.5% and the v30 set from 48.4% to 47.1%. These are small, fixed Python evaluations. [Course](course.json)
2. At three Wayfarer workbenches the resident inspected actual simulated circuit outputs under four switch settings. A local transport adapter reordered the readings. Each resident tried two known calibration circuits per desk, then faced 12 other truth tables. Each table was tested against an exact request, a single-bit change and a rotation with the same number of lit readings. One calibration circuit left multiple mappings possible. Two uniquely identified the mapping among 24 permutations. The receiver stored it as a 4×4 PyTorch matrix for that desk. The inherited readiness gate made the final decision. [Decisions](choices.json) · [Receipts](commons-receipts.jsonl)

At the garden desk, seed 7 received 0010 for a physical 0001. A request for 0010 was approved before calibration and declined afterwards. Across 540 decisions per stage, correct readings rose from 237 to 540 and correct commission decisions from 445 to 540. Before calibration, 16 incorrect commissions passed and 79 correct ones were declined. After calibration both counts were zero. The sender orders were fixed during each run. This finite calibration result establishes no claim about arbitrary communication protocols. World service revision b52df02f87ffb42d9ca84b15e22090d98b1ad819 supplied the circuit workbench. [Results by resident](commons.json)

| Measured quantity | v30 | v31 |
|---|---:|---:|
| Hidden layers × width | 2 × 960 | 2 × 1,024 |
| Coder parameters | 2,558,848 | 2,788,352 |
| Native active parameters per resident including director | 2,561,765 | 2,791,509 |
| Native SQLite states / tensor blobs across five seeds | 970 / 176 | 990 / 224 |
| Native four-tier memory entries across five seeds | 625 | 675 |
| Original four-tier entries | 2,997 | 3,007 |

The full edition also carries one shared frozen Qwen coder with 494,032,768 parameters. The five native residents store their own learned weights and memory. [Architecture and retention](architecture.json)

## Download and run

[Complete model and Qwen weights](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v31.0.0-study/NeuroMod2-v31.0.0-with-Qwen-full.zip) · [Complete native model alone](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v31.0.0-study/NeuroMod2-v31.0.0-full.zip) · [Optional notebook](NeuroMod2_v31_Colab.ipynb)

Extract either ZIP and enter NeuroMod2-v31.0.0-full. Python alone can verify every stored state and hash. With PyTorch, NumPy, and the ordinary Python packaging tools available locally, install the included source and query a resident. The native bridge test also uses Node. The optional Qwen interface uses Transformers and its tokenizer dependencies.

```sh
python -I -S audit.py
python -m pip install --no-index --no-deps --no-build-isolation ./NeuroMod2-v31.0.0.zip
python use_coder.py decode garden/0101 --seed 7
python study/bridge_course.py bridge-results.json
python -m zipfile -e NeuroMod-v31.0.0.zip original
python study/translation_room.py original/NeuroMod-O3-v31.0.0 . study/commons-receipts.jsonl replay.json decisions.json
```

From the Git checkout run `sh study/neuromod2-v31/check.sh` for the cold rebuild. Set `V30_CORE` to a saved v30 native ZIP to run it offline. The published editions already contain the resulting trained weights.
