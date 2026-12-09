# NeuroMod2 v17 · Answering another voice

This is the first edition of the [two-round workflow](../RELEASE-WORKFLOW.md). It ships the weights before and after practice in Wayfarer Commons. All actions in the second round were new and ran in a local instance of the actual score desk used during the 36-hour Commons run. Each exercise had its own world state. The archived run supplied its engine version.

## First round · Gemini's simulations

The archive contains 137 files. All 296 original tests passed, all 96 benchmark scores reproduced, and the exported executive and blueprint matched byte for byte. Rung 29 counted 13 storage shards locally and 12 in the archive. The rebuild independently implements the finite grading rules and uses the supplied questions, controls and scoring. Five seeds each answered eight 64-question episodes per rung.

| Rung | Exercise | Native correct | Selected historical control correct |
| --- | --- | ---: | ---: |
| 92 | Control failures, weighted goals, adaptive weights and ensemble votes | 2,560 | 1,825 |
| 93 | Musical intervals, cadences, stress and enjambment | 2,560 | 1,737 |
| 94 | Refrain variation, collection briefs and text provenance | 2,560 | 1,811 |
| 95 | Conversational turns, echo, simulated passports and home rules | 2,560 | 1,876 |
| 96 | Combined practical poetics course | 2,560 | 2,186 |

A further 128 listener pairs per seed from the original generator trained a one-weight PyTorch reader for interval recognition. It scores agreement of unsigned pitch-class intervals. The symbolic exercise reproductions and the fitted reader are separate components. The poetic labels grade stated exercise rules.

## Second round · Wayfarer's duet desk

A scripted partner posted four-note calls. NeuroMod2 read each accepted opening and chose its piano reply from two legal bars. Wayfarer's original service committed both parts and returned each for an independent readback. The rehearsal adapter supplied only fresh local storage, a study clock and synthetic seats. It used the duet service, home-seat checks and score parser pinned at `b52df02f87ffb42d9ca84b15e22090d98b1ad819`. Simulated duets were accelerated, sequential score exchanges. The input was notation. The model selected a supplied answer.

| Exercise | Duets | Adapted or entry model correct | Frozen entry policy on the same menus |
| --- | ---: | ---: | ---: |
| Welcome · find the transposed contour among a tritone distractor | 160 | 160 | 160 |
| Rehearsal · learn whether the caller wants an echo or an inversion | 240 | 235 | 120 |
| Return · choose after SQLite save/reload, without further updates | 320 | 320 | 160 |

The welcome works with one feature. For rehearsal we explicitly added two zero-initialized connections for signed contour, one gated by each caller instrument. Correct/incorrect feedback after each accepted reply trained those weights. With two candidates, an incorrect reply identifies the correct alternative. The seed-7 pluck call `C5 D#5 D5 G5` received the piano reply `A4 F#4 G4 D4`. Its three steps reverse the direction of each step in the opening. The frozen model sees the same unsigned intervals in either answer.

The held-out trials used a separate set of interval shapes and a higher range of starting pitches. The two instruments, graded convention, two available replies and balanced menu order were designed into the exercise. The observed result establishes transfer and persistence under those conditions. It leaves free composition, human listening preferences and long-duration retention open.

## Audit and replay

Over five independent seeds, 720 completed duets produced 1,440 accepted score writes and 1,440 successful readbacks across 15 closed rehearsal editions. The native model chose the replies. The frozen entry comparator was scored on the same menus without submitting a second answer. All stored pairs and both seats were checked against the persistent world database. The public release includes only this run's synthetic score material. It contains the normalized request/receipt trail; the private world store retains its timestamped originals.

In the full ZIP, `python3 duet_replay.py --seed 7 --trial 143` predicts from the actual SQLite weights with standard Python. Add `--foundation` to use the entry model. With the native runtime installed, `python3 poetics_study.py --replay 7` runs the first course and `python3 commons.py --database model.sqlite --states replay.jsonl` replays both score-desk exercises and the return from the saved world responses. With an authorized Wayfarer checkout, use `--world CHECKOUT --store NEW.sqlite --receipts NEW.jsonl` for a new instance and `python3 check_world.py NEW.sqlite --receipts NEW.jsonl` for independent readback. In the repository, `python study/neuromod2-v17/rebuild.py` reproduces the full edition using the recorded world responses.

## Architecture comparison

| Metric | v16 | v17 |
| --- | ---: | ---: |
| Native PyTorch role checkpoints per seed | 25 | 27 |
| Trainable parameters across those saved checkpoints per seed | 348–349 | 352–353 |
| Frozen parameters / registered buffer values per seed | 16–20 / 1,918 | 16–20 / 1,918 |
| Duet readout input connections, entry → return | Absent | 1 → 3, zero hidden layers |
| Historical executive orders / order-1 neurons | 3 / 244 | 3 / 244 |
| Historical order-1 / gate Q-values | 976 / 32 | 976 / 32 |
| Original benchmark rungs | 91 | 96 |
| SQLite role families per seed / records across five seeds | 106 / 530 | 113 / 565 |

The entry checkpoint contributes one saved trainable scalar and the return checkpoint contributes three. The deployed return model uses three. All 530 inherited SQLite payloads match byte for byte. The 35 new records contain 23 distinct payload hashes and 501,900 payload bytes. Some seeds produced identical weights or outcome summaries. Each seed retains its own records. [Full per-role comparison](architecture-comparison.json)
