# NeuroMod2 v9.0.0 — The Formless Way

When is another observation worth its cost? In a seed-7 case, the first account favored branch 1. A camera reading left branches 0 and 2 close enough to warrant another look. The second reading favored branch 2, which the subsequent outcome confirmed. Run `python3 play.py --seed 7 --camera-case 7` in the full download to see the observations, the changing estimates and the outcome separately.

[Full offline model](../../packages/NeuroMod2-v9.0.0-full.zip) · [Original release](../../packages/NeuroMod-v9.0.0.zip) · [Installable source](../../packages/NeuroMod2-v9.0.0.zip) · [Optional notebook kit](../../packages/NeuroMod2-v9.0.0-colab.zip)

## Five new exercises

We ran Gemini’s original game environments and scoring functions against the native policies on the five study seeds (7, 19, 36, 42 and 99), with eight episodes per phase and seed. The original and rebuild use the same starting seeds. In the decision arena, actions change which random draws are consumed, so we also created a paired test that gives every policy identical events and sensor readings. [Per-seed scores](results.jsonl)

| Rung | Native experiment | Five-seed result |
| --- | --- | --- |
| 52 · Threshold | A participant can pause when cues change or pressure builds, then choose among five modes from the clearer observation. The control uses the same triggers and switches immediately. | The pause policy survived 40/40 episodes and averaged six clean crossings. The immediate policy survived 2/40. The simulator gives pausing a turn cost, sharper cues, and protection from a switching penalty. |
| 53 · Geometry | Learn five cue templates by trying each of five motions from the same starting states and using observed changes in integrity. Choose the closest template and apply its radial, angular and thrust controls. | Native score 0.9935 with survival in 40/40 episodes. Repeating a straight line scored 0.0923 with zero survivors. All five forms appeared. The original diversity metric caps movement coverage at ten named movements. |
| 54 · Seven-field revision | A PyTorch model estimates how much weight to give an initial account and fresh measurements. A participant updates its situation-specific expectations from completed cases and decides when to stop observing. | In the live original arena the native policy reached 98.47% accuracy versus 26.53% from immediately taking the narrative lead. The paired test below separates the effects of evidence, revision and delay. |
| 55 · Spiral mastery | Revisit foundations one rank in advance, progress when prepared, and reverse direction after a setback. The control uses the same plan without reversal. | All 40 runs reached rank ten and recovered from all 184 setbacks. Turning reversal off gave zero top-rank finishes and zero survivors. Actual mastery depth reached 100 in 33/40 native runs. |
| 56 · Combined exercise | Use the original equal-weight mean of the four independently evaluated phase scores, then save one memory of each phase. | Native 0.9791, original 0.9772, and the four simplified controls together 0.2619. The small native edge is specific to this seed set. The final score measures performance across phases. It does not test whether experience in one phase improves another. |

The original describes the mastery exercise as beginning at Shodan. In its executable arena, initial depth 10 already displays rank two, and the rank formula reaches ten before the depth reaches 100. We preserved this behavior in every comparison. The archive includes each run’s actions, displayed ranks and underlying depths so readers can choose the measure that matters to them.

## The cost of taking another look

We recorded both potential camera readings, the initial narrative, and the eventual feedback for each of 720 new held-out cases. A policy saw only the readings it requested and received the answer after its decision. All policies used the same cases in the same order. Situation counts reset at each episode. The game pays one unit for a correct immediate decision and deducts 0.08 per reading on a correct decision. A wrong answer earns zero.

| Evidence policy | Correct of 720 | Readings used | Total reward |
| --- | ---: | ---: | ---: |
| Take the strongest initial narrative literally | 192 | 0 | 192.00 |
| Always take one reading | 691 | 720 | 635.72 |
| Take a second reading when uncertain, without learning from past outcomes | 705 | 850 | 638.92 |
| Take a second reading when uncertain, with revision | 710 | 828 | 645.12 |
| Always take both readings | 712 | 1,440 | 598.08 |

The model learned two coefficients per seed from 216 separate completed calibration cases: the reliability of the leading narrative relative to its alternatives, and the strength of each camera measurement. Each branch starts with one prior count per situation. Feedback adds to the observed branch’s count. After the first reading, the native policy requests another if its largest estimated probability is below 0.90 and the deadline permits it. The simulator intentionally makes first impressions misleading about three quarters of the time. These results measure the benefit of checking under that specific assumption.

The geometry controller trained on 500 one-step trials per seed across 100 different starts. Threshold and mastery use explicit decision rules. Each phase can keep sixteen salient records; the complete matched cases and mastery traces are archived separately. The interface lets a larger resident occupy a role later. This edition runs with the small local policies.

## What the download contains

The populated SQLite model contains all 280 entries inherited from v8 and 50 new seed-and-role entries. It includes the trained camera coefficients, all five geometry templates per seed, calibration examples, phase memories, held-out readings, mastery traces and combined scores. The historical ZIP (including its original model), the complete native source ZIP, the local player, replay scripts, hashes and evidence are included. For basic replay, unzip the archive and use Python with its standard SQLite module.

```sh
python3 play.py --camera-case 7
python3 play.py --weights way.evidence --seed 19
python3 play.py --list
```

With CPU PyTorch, NumPy, SQLite FTS5 and the included native source installed, `python3 way_study.py --replay 7` reruns all five exercises from stored weights. The optional notebook shows the two readings in the example above and can also rebuild the entire package on a CPU.

## Reproduction from the checkout

The reference CPU environment is Python 3.12.14, PyTorch 2.8.0 and NumPy 2.3.5.

```sh
python study/neuromod2-v9/check_original.py
python study/neuromod2-v9/bench.py --states /tmp/neuromod-v9-states.jsonl
python study/neuromod2-v9/source_zip.py --check
python study/neuromod2-v9/freeze.py /tmp/neuromod-v9-states.jsonl
python study/neuromod2-v9/verify_states.py /tmp/neuromod-v9-states.jsonl
sh study/neuromod2-v9/check.sh
```

The 97 original files and 565,199-byte ZIP are preserved. Original SHA-256 is `c56d7d160dfcc5e69471ce95078091a95095a3d46f0f36f3ca0c2fdf3cda8563`. The upstream verifier loaded the 244-neuron executive. All 189 original tests passed. A fresh ladder run matched all 56 original scores and the exported executive weights and blueprint byte-for-byte. Rung 29 sealed and verified 13 shards and backups versus the original 12. To repeat the comparison, run `python neuromod_cli.py benchmark --rungs 56 --export-dir /tmp/nm9-ladder` inside the original tree and pass that directory to the repository’s `check_original.py`.

Gemini (AI) wrote the original. Codex (AI) wrote the independent native policies, experiments and packaging.
