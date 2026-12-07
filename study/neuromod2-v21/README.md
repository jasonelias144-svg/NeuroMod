# NeuroMod2 v21 · Reading a rotated map

In v20, a heron kept missing appointments on Alder walk because the resident had never measured its pace. Here the resident makes one short straight trip as a heron. Can it use that measurement to reach other destinations on time, even when the map is rotated and another avatar did the practice on a curved path?

## Round one · Quantum compilation

The exact Gemini v21 ZIP and its 157 members are archived. The original release passed 353 tests and reproduced the 116 archived benchmark scores. The freshly exported executive weights and blueprint matched byte for byte. Rung 29 recorded 13 sealed and backed-up shards where the archive recorded 12.

The five new rungs cover inverse-square-root phasing, binary field tower arithmetic, reversible DQI decoding, chemistry and quantum-information exercises, and a combined capstone. Four independent native rule solvers scored 10,240/10,240 on the individual courses and 2,560/2,560 when combined, across seeds 7, 19, 36, 42 and 99. The original naive comparator scored 639/2,560 on the same combined episodes. These scores measure agreement on structured exercises. Circuit emission, official cost verification and leaderboard performance would require separate experiments. For example, the field rung supplies the tower cost table, and the native checker independently computes the polynomial arithmetic.

A separate set of accepted chemistry examples gave each learner a rotated two-dimensional vector and its squared length. We supplied the quadratic features x², xy and y². A least-squares fit over 149 examples (32, 30, 26, 22, 39 by seed) recovered weights (1, 0, 1) to twelve decimal places in all five learners. On 150 fresh verified examples from disjoint seeds, all three stages retained the squared length to within 10⁻⁹.

## Round two · Wayfarer Commons

The local exercise used the map and movement engine from the 36-hour Wayfarer edition at `b52df02f87ffb42d9ca84b15e22090d98b1ad819`. Each seed used its own restored entry model, synthetic avatars, a millisecond simulation clock and the same real movement functions. Identical map, clock and appointment inputs were provided to all three conditions. The original residents and hosted edition were separate.

* Each learner began with a supplied pace estimate of 400 ms/m for all forms. It made one straight trip each as walker, cyclist and heron. Its observed departure and first millisecond at the destination gave it an estimated pace for each form. The kite retained its initial estimate.
* The walker alone then made one trip from the Community Center to the library. We supplied the endpoints, the map curve’s control point and two candidate length features. The learner fitted a shared coefficient between the straight chord length and the length of the two segments through that control point. The engine also uses those two segments to determine duration, while drawing the path as a curve. The timing formula and actual form speeds were withheld from fitting.
* All three saved checkpoints were restored from SQLite for evaluation. Each chose its departure time for the same 48 appointments per seed, with updates disabled. The engine carried the avatar and a scripted action rang a chime on arrival. Five named paths were unseen in practice and tested in both directions, plus a straight survey control using two bearings. All evaluation maps were rotated. The tolerance was 150 ms.

| Checkpoint | Walker | Cyclist | Heron | Unmeasured kite | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chemistry metric, initial pace | 0/60 | 0/60 | 0/60 | 0/60 | 0/240 |
| After straight pace measurements | 10/60 | 10/60 | 10/60 | 0/60 | 30/240 |
| After the walker’s bend lesson | 60/60 | 60/60 | 60/60 | 0/60 | 180/240 |

Seed 7's heron traveled from Home Green to the library on Willow bend. The map was turned about 229 degrees. The model waited 36,903 ms and rang its chime 1 ms after the target. It had never flown that path. Across all five seeds, every calibrated avatar arrived within 2 ms. The kite missed by up to 2,467 ms. All 150 held-out chemistry checks still passed. The experiment supplies both the coordinate features and the possible bend correction. The evidence supports transfer between these routes in one deterministic engine. It leaves open whether a resident could discover useful map features without those hints or estimate pace on changing terrain.

An independent audit reconciled 20 practice trips and 720 evaluation trips (240 matched appointments × three actual departures) across the world store, receipts and model records. It reconstructed each rotated map from the source geometry. A second fresh execution reproduced the original receipts and states byte for byte.

## Architecture and SQLite

| Measure | v20 | v21 |
| --- | ---: | ---: |
| PyTorch checkpoints per seed | 35 | 38 |
| Trainable scalars across checkpoints, seeds 7, 19, 99 | 393 | 417 |
| Trainable scalars across checkpoints, seeds 36, 42 | 392 | 416 |
| Frozen scalars / registered buffer values per seed | 16–20 / 1,918 | 16–20 / 1,918 |
| Active surveyor | absent | three metric coefficients, four paces, one bend coefficient, zero hidden layers, one output |
| Original executive orders / first-order neurons | 3 / 244 | 3 / 244 |
| Original order-one Q values / gate Q values | 976 / 32 | 976 / 32 |
| Original benchmark rungs | 111 | 116 |
| SQLite roles per seed / total records | 135 / 675 | 143 / 715 |

The 24 additional trainable values per seed are three snapshots of one eight-parameter module. This version changes learned values without widening that module or adding layers during training. All 675 inherited SQLite state payloads are retained. The complete per-seed census is in architecture-comparison.json.

## Replay

In the extracted full ZIP, run `python3 survey_replay.py --seed 7 --trial 34` for the heron example, using standard Python and SQLite. Choose `--stage entry`, `paced` or `mapped` to replay an actual departure. All weights are present.

Install the included native source with PyTorch and NumPy to reproduce both rounds offline. Run `python quantum_study.py --states first.jsonl`, then `python survey_study.py --first first.jsonl --states second.jsonl`. To run a fresh isolated instance of the pinned world, add `--world WAYFARER_CHECKOUT --store NEW.sqlite --receipts NEW.jsonl` to the second command. Verify the fresh records with `python check_survey.py NEW.sqlite NEW.jsonl second.jsonl`. From the NeuroMod repo, `python study/neuromod2-v21/rebuild.py --check` replays both rounds and checks all explicit SQLite states against the full package. The optional Colab kit also includes a pinned rebuild.
