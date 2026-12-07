# NeuroMod2 v19 · A greeting within earshot

The transfer question was whether a resident who learned **when** a presence expires could also learn **how** to greet someone who is still there. All five runs used the same two-threshold architecture. Each saved entry model continued first through ordinary experience and then through a short sequence of sound checks. The five seeds were independent. The v18 route and v17 duet specialists remain available in the same SQLite release.

## First round · Original and native courses

The exact Gemini ZIP and all 147 files are preserved. Its 325 tests passed and all 106 benchmark scores matched. The historical executive weights and blueprint reproduced byte for byte. In rung 29 the original run recorded 12 sealed and backed-up shards and the new local run recorded 13. This variation concerns storage telemetry.

The independent native finite-rule solvers cover world hierarchy, coupled adapters and scheduling, portable individuals, and curator and home rules. Each seed answered six 64-question episodes for each of those four topics and another six combined episodes. The solvers answered 9,600/9,600. On the combined course, Gemini's naive control answered 493/1,920 on the same questions. The signature checks implement the archive's simplified MAC fixtures for simulation.

To train the time component we drew 326 eligible owner/presence examples from separate Gemini-generated episodes. They contain two time cases repeated across seeds, one tick left and zero ticks left. We excluded unrelated ownership or transcript refusals. The midpoint between the nearest accepted and rejected integer time values was 0.5. The exercise supplied the elapsed-time calculation and the assumption of a single monotone threshold. No distance labels appeared in this round. The initial radius was a deliberately generous 50 metres.

## Second round · Wayfarer greetings

The run used the clean avatar movement engine, visual mirror and PCM audio renderer at Wayfarer revision `b52df02f87ffb42d9ca84b15e22090d98b1ad819`, the source used by the 36-hour Commons edition. We created local synthetic residents for each turn and used an accelerated clock. A scripted visitor had invited a greeting while their presence was current. The sender could ring a chime, wave, or stay quiet. We supplied the preference for an audible chime, with a wave as the fallback. The world expires avatar presence after 120,000 milliseconds. Milliseconds and Gemini ticks were each represented in whole local clock units.

On 320 practice turns, the entry policy chose its own actions. We fitted the range from the outcomes of the model's own chimes on active turns. Each seed then used a supplied bisection procedure to request its next sound check between its farthest successful and its nearest unsuccessful distance, stopping when they were one centimetre apart. These 38 deliberate chimes were separate from the ordinary greeting trials. The model never received the engine's earshot constant. After every choice a separate diagnostic emitter allowed the evaluator to determine whether a chime could have reached this position. Its output was excluded from fitting. Audibility was read from the rendered PCM peak. A wave was checked against the visual gesture.

The entry, coarse-practice and final checkpoint were each saved to SQLite and restored. All three were scored on the same 400 return cases, on the north/south axis with new delays. The adapted model executed the world actions. The entry and coarse scores are paired counterfactual choices. Probe and return distances may overlap. Ages, east/west practice positions, and north/south return positions were kept distinct except for testing the exact expiry boundary in both. Counts represent trials, with repeats across sides and seeds.

| Preferred response observed in the world | Cases | After Gemini | After ordinary practice | After active probing |
| --- | ---: | ---: | ---: | ---: |
| Chime reaches the visitor | 80 | 80 | 80 | 80 |
| A visible wave is needed | 120 | 0 | 60 | 100 |
| Invitation expired, stay quiet | 200 | 200 | 200 | 200 |
| Total | 400 | 280 | 340 | 380 |

For seed 7, a sound check at 18.20 m was silent. The chime carried at 17.80 and 18.00 m, then fell silent at 18.10, 18.05, 18.02 and 18.01 m. Across seeds the coarse estimate was 18.20–18.35 m. All five final estimates lay halfway between 18.00 and 18.01 m. On the held-out return, at 18.0025 m, each model still chose a chime when its waveform was silent. All 20 misses occurred at that one distance. This is a known error inside the last probe interval. The experiment measured a frozen simulator on a small fixed task, using the supplied monotone geometry and search rule. Hearing means a nonzero digital waveform at the receiver.

The world audit matched 758 distinct turns from the SQLite observation store to the immutable receipts and model decisions. No original resident transcripts or private home data were used.

## Architecture and artifacts

| Measure | v18 | v19 |
| --- | ---: | ---: |
| Native PyTorch checkpoints per seed | 29 | 32 |
| Trainable scalars across saved checkpoints per seed | 356–357 | 362–363 |
| Frozen scalars / registered buffer values per seed | 16–20 / 1,918 | 16–20 / 1,918 |
| Greeting model | absent | 2 inputs, 2 learned thresholds, 0 hidden layers, 3 fixed actions |
| Historical executive orders / order-one neurons | 3 / 244 | 3 / 244 |
| Historical order-one Q values / gate Q values | 976 / 32 | 976 / 32 |
| Historical benchmark rungs | 101 | 106 |
| SQLite roles per seed / total rows over five seeds | 119 / 595 | 127 / 635 |

Six additional saved parameter values correspond to three checkpoints of one two-parameter model. The geometry stays fixed during this study. All 595 inherited SQLite state payloads are preserved. A full machine-readable census is in architecture-comparison.json.

## Replay

With the full ZIP extracted, run `python3 greeting_replay.py --seed 7 --trial 2`. The portable inference path needs only standard Python and SQLite. Choose `--stage entry`, `--stage coarse`, or `--stage adapted` to compare predictions at a single position. The full model contains its populated SQLite database, all historical documents from the attached ZIP, native source and both rounds' records.

With the native source installed and PyTorch and NumPy available, run `python3 hierarchy_study.py --states first.jsonl`, then `python3 greeting_study.py --first first.jsonl --states second.jsonl` to reproduce fitting and the recorded return offline. A fresh local world execution additionally takes `--world WAYFARER_CHECKOUT --store NEW.sqlite --receipts NEW.jsonl`. Read it back with `python3 check_mirrors.py NEW.sqlite NEW.jsonl second.jsonl`. From this release's Git checkout, `python study/neuromod2-v19/rebuild.py --check` reruns and compares both rounds and the saved weights. The optional Colab kit offers an inference example and a pinned full rebuild. [Release workflow](../RELEASE-WORKFLOW.md)
