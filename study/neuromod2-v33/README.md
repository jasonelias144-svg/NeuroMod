# NeuroMod2 v33.0.0

**Python requirement.** Use Python 3.11 or newer for portable ONNX inference with either full v33 download. The pinned ONNX Runtime wheel requires 3.11. The v33 base package specifies 3.10 for core operations. Rebuilding v30–v33 from the training scripts also requires 3.11 or newer.


Five continuing Wayfarer residents can now run their native code predictor in ONNX Runtime. In the browser studio you can submit the same prompt to different residents and compare their next five token suggestions. The complete download includes their trained weights, five portable graphs, tokenizer vocabulary, SQLite memories, source, Gemini's untouched v33 package and the shared frozen Qwen checkpoint.

[Complete offline ZIP](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v33.0.0-study/NeuroMod2-v33.0.0-with-Qwen-full.zip) · [Native-only trained ZIP](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v33.0.0-study/NeuroMod2-v33.0.0-full.zip) · [Optional Colab notebook](NeuroMod2_v33_Colab.ipynb)

## Using the edition locally

Extract the ZIP and enter its NeuroMod2-v33.0.0-full folder. On a CPU environment with Python, PyTorch, NumPy and the portable dependencies available, run:

```sh
python -I -S audit.py
python -m pip install './NeuroMod2-v33.0.0.zip[portable]'
python use_coder.py next 'def pulse(n):' --seed 19
neuromod2-web-studio --exports exports --port 8765
```

Open the displayed loopback address. The graphs have one int64 input named `ids` of shape [batch, 6] and one float32 output named `logits` of shape [batch, 1024]. The studio checks the graph digest and its embedded resident identity before inference. The richer workshop tools and memory still use the PyTorch/SQLite edition. With dependencies preinstalled, `python -m pip install --no-index --no-build-isolation --no-deps ./NeuroMod2-v33.0.0.zip` suffices. Node.js is needed only for a new live Wayfarer workbench experiment. An installed CPU runtime and tokenizer dependencies are needed to run the optional Qwen collaborator.

## What changed

Gemini's rungs 178–182 export the coder, compare runtimes, provide a local web studio and bind eight artifacts by SHA-256. Replaying 48 training steps from the supplied v32 checkpoint (676 to 724) reproduced all seven arrays and the original ONNX bytes. Its five benchmark seeds sample inputs to one model. The native study trains and exports five separate resident checkpoints. Each made identical PyTorch and ONNX top-token choices across 1,063 contexts. The largest absolute logit difference was 0.00001240. The browser API also reproduced every resident's PyTorch top five for a sample prompt. [Original replay](original-replay.json) · [Snapshot](original-snapshot.json) · [Resident comparisons](exports.json)

The two hidden layers grew from 1,088 to 1,152 units each. The seven-tensor coder grew from 3,026,048 to 3,271,936 parameters. Including the director and native learned heads, each resident grew from 3,029,401 to 3,275,493 active parameters. A 12-coefficient head learns a separate probe order for each of three desks. Across the five residents, SQLite states grew 1,010 to 1,030, unique tensor blobs 268 to 312, and tier-memory entries 705 to 735. The Qwen collaborator stays frozen. [Architecture and retention](architecture.json)

## Two complementary simulations

The native coding round trains for 20 updates on the original export and server sources with historical rehearsal. On 789 withheld token windows per resident from two separate files, next-token accuracy rose from 48.49% to 49.96%. The fixed v32 test rose from 45.10% to 45.43%. The oldest retained test slipped from 41.56% to 41.48% and the v30 test slipped from 48.17% to 47.91%. These are matched-source token predictions. [Coding results](course.json)

In a local Wayfarer workbench, a resident operates two real simulated circuits at one switch setting per measurement. Different circuits can compute the same function. One mismatch is sufficient to establish a fault. Equivalence requires all four settings. Calibration showed 8 faults per desk. Held-out trials used different reference truth tables. The familiar population kept the calibration pattern; the shifted population moved the most frequent fault two settings away.

| 240 comparisons per population | Familiar before | Familiar after | Shifted before | Shifted after |
|---|---:|---:|---:|---:|
| Faults found within two probes, out of 120 | 69 | 105 | 51 | 15 |
| Paired measurements used | 764 | 660 | 800 | 840 |
| Correct final decisions | 240 | 240 | 240 | 240 |

The resident learned where to look first. The four-setting equivalence rule preserved correctness when that habit became a disadvantage. Each population contains 120 equivalent pairs and 120 faulty pairs across the five residents. Two independent local runs reproduced the decisions and individual observations. The graph comparisons test output preservation; the workbench tests behavior under a changed distribution. [Decisions](choices.json) · [Run totals](commons.json) · [Individual observations](commons-receipts.jsonl)

From the release checkout, run `sh study/neuromod2-v33/check.sh` with the portable extra and pytest installed. Set `V32_CORE` to a local copy of the v32 native ZIP for an offline replay. The script checks the original, repeats training, reconstructs the v33 release, and compares every native SQLite state and tensor. The original historical suite retains two stock metadata import errors; its compatibility adapter ran all 368 checks successfully. The separate five-suite release certificate passed. [Certificate](certificate.json)
