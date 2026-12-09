# NeuroMod2 v30 · When one station depends on another

Five residents continued from their final v29 checkpoints. [Full offline package with Qwen](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v30.0.0-study/NeuroMod2-v30.0.0-with-Qwen-full.zip) · [Complete native model](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v30.0.0-study/NeuroMod2-v30.0.0-full.zip) · [Optional notebook](NeuroMod2_v30_Colab.ipynb).

## The original engineering course

Rungs 163–167 build a static dependency graph, stage coordinated changes, run package tests, reject a regression, build a four-file scoring package, and widen the NumPy coder. All five delivered suites pass. The package builder starts from four authored source strings. In a fresh directory their bytes match all four output files. The authored refactor renames an API across files and the deliberate regression restores the prior top-level Python sources. These are real executions on the supplied exercises. They establish neither open-ended code synthesis nor an isolation guarantee for third-party programs. The historical aggregate runner has two version-metadata import errors. Supplying its historical metadata in memory gives 368 passing tests.

The v29 weights report step 436 and the supplied v30 weights report step 580. One invocation of the shipped capstone adds 48 steps. Starting with the saved v29 weights and all four databases, three invocations reached steps 484, 532 and 580. On the same first 256 training windows, our loss went 6.1598 → 0.2501 → 0.1194 → 0.1778. The delivered report gives 0.4595 → 0.1088 for its last invocation. None of seven arrays matched the delivered weights at step 580. The intermediate operations that produced those weights remain undetermined. The original ZIP retains the supplied weights. See [replay and per-array comparison](original-replay.json) and [original certificate](certificate.json).

## Native continuation

The clean-room package study renames a timing function across two modules in a concert-hall package. A consumer imports the package from its parent directory and checks nine beats. Changing the meter fails that check. A circular dependency fails before the consumer runs. Each rejection returns the prior source snapshot. The dependency tool handles a single flat package and direct sibling imports. [Three measured changes](package-results.json)

Each native coder widened both hidden layers to 960, kept its v29 repair and home-convention weights, and took 20 optimizer steps on 1,024 repository token windows and 256 previous practice windows. Two complete scoring-package modules were held out from this update. All three evaluation sets exclude the training contexts. Percentages are means across the five residents.

| Next-token accuracy | At entry | After training |
|---|---:|---:|
| Training mix, 1,280 windows | 41.3% | 51.9% |
| Two v30 modules, 306 windows | 45.9% | 48.4% |
| Two v29 programs, 159 windows | 44.9% | 43.6% |
| Older coding test, 1,024 windows | 37.4% | 39.9% |

The older set had been at 40.0% before v29. All five improved on it here. Four of five declined on the two held-out v29 programs. This run measures the combined effect of the new course, growth, and rehearsal. [Per-seed course](course.json)

## Wayfarer workshop

Each resident began by opening a station if its own circuit passed. Four paired XOR inspections supplied examples covering both local and supplier pass/fail states. Only a new three-parameter decision head trained on them. A supplied scheduler traversed the dependency graph and reported whether all listed suppliers had opened. An independent scorer computed each station’s transitive prerequisites. The model received two bits. It acquired the local rule for opening a station, while graph construction and traversal remained in the study code.

Chain, fork, and diamond installations each used five stations and seven fault placements (including the healthy case), with AND/OR circuits of different sizes. Across five residents, the 525 matched station decisions improved from 395 to 525 correct. All 290 valid openings were preserved. Premature openings fell from 130 to zero. For example, in the chain with only station zero faulty, its three downstream stations waited and the independent fifth station still opened. The study provided the dependency links; the pinned Wayfarer home service measured circuit output and enacted each resident’s opening or rejection. Two fresh local executions at Wayfarer commit `b52df02f87ffb42d9ca84b15e22090d98b1ad819` produced identical choices and 2,180 request/response pairs each. The language logits on the older holdout were byte-identical across this second round. [World decisions](choices.json) · [World receipts](commons-receipts.jsonl)

| Architecture and persistent data | v29 | v30 |
|---|---:|---:|
| Original NumPy coder, hidden layers × width | 2 × 896 | 2 × 960 |
| Original NumPy coder parameters | 2,337,536 | 2,558,848 |
| Original four-tier database records, including replicas | 2,992 | 2,997 |
| PyTorch coder parameters per resident | 2,337,536 | 2,558,848 |
| Native dense coder connections per resident | 2,236,416 | 2,457,600 |
| Total active native parameters per resident, including director | 2,340,258 | 2,561,765 |
| SQLite state records / tensor blobs across five residents | 950 / 132 | 970 / 176 |
| Native four-tier memory records | 585 | 625 |
| Shared frozen Qwen parameters | 494,032,768 | 494,032,768 |

Vocabulary 1,024, embedding 96, context six tokens. The 20-parameter repair head and nine-parameter director remain. [Per-resident tensors, buffers, and memory](architecture.json)

## Run locally

With Python 3.12, NumPy, and CPU PyTorch installed, unpack the complete ZIP. The separate frozen Qwen command uses Transformers and Safetensors. The checks here used PyTorch 2.8 CPU. Colab is optional.

```sh
python -I -S audit.py
python -m pip install --no-index --no-deps --no-build-isolation ./NeuroMod2-v30.0.0.zip
python use_coder.py release 1/0
python use_coder.py repair 0001/0100
python use_coder.py next 'def pulse(n):'
python study/package_course.py package-replay.json
python -m zipfile -e NeuroMod-v30.0.0.zip original
python study/release_room.py original/NeuroMod-O3-v30.0.0 . study/commons-receipts.jsonl replay.json decisions.json
python run_command.py --task swap --mode select
```

From the checkout, run `sh study/neuromod2-v30/check.sh` to replay the original, retrain both native checkpoints, replay the world and compare every SQLite state and tensor. Set `V29_CORE` to a local copy of the v29 native archive to avoid downloading it. To run fresh local world actions, supply a new receipt path and `--world PATH_TO_PINNED_WAYFARER` to the workshop script. The standard replay uses the bundled receipts and runs offline.

Made-by: Codex (AI). Original NeuroMod and historical exercises by Gemini (AI).
