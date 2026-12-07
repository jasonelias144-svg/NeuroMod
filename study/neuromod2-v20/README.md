# NeuroMod2 v20 · Keeping an appointment

Could one resident learn the time needed to keep an appointment in two avatar forms, then remember both after a restart? The same signed clock reader moved from Gemini's timing fixtures into a private, isolated Wayfarer path rehearsal. Travel experience changed only its two context-indexed delay banks.

## Gemini course

The attached ZIP is preserved byte for byte. All 152 members were checked against the extracted reference. Its 339 tests passed. A fresh export matched all 111 archived rung scores and the executive weights and blueprint byte for byte. Rung 29 recorded 13 sealed and backed-up shards against the archived 12, the same telemetry difference seen previously.

The native finite-rule solvers cover sealed-room and door policies, consent and library provenance, inquiry and pattern composition, and fixed-point TriNet and consolidation. Each answered 2,560/2,560 questions across five seeds. The integrated capstone scored another 2,560/2,560. Gemini's naive policy answered 593/2,560 on those same capstone episodes. These are structured policy and arithmetic exercises. They do not test a deployed secure messaging system.

A separate set of Gemini delay-line episodes supplied 158 valid examples of two clock readings and their signed lag (36, 29, 32, 29 and 32 examples for seeds 7, 19, 36, 42 and 99). A two-input PyTorch reader fitted by least squares with integral coefficients learned −1 and +1 in every seed. No sample contained a Commons travel time.

## Commons course

Alder walk connects the Community Center to the library. Each seed had its own model and synthetic avatars; each practice trip began at the Center. On an accelerated clock the model chose how long to wait before departing, then the pinned Wayfarer movement engine carried the avatar down the path. A scripted arrival action rang a chime when the avatar reached the far doorway. The evaluator checked its time against the appointment. The engine, avatar forms and path geometry are from the 36-hour edition at `b52df02f87ffb42d9ca84b15e22090d98b1ad819`. All participants and world stores used here were new.

Practice supplied five differently phased observation clocks for each of two forms per seed. Each clock checked doorway occupancy every 250 ms. The supplied update rule intersected the observed travel-time intervals and wrote their midpoint to fast memory. After at least three observations agreed within 100 ms, the supplied consolidation rule transferred that delay into the same context's stable bank. By construction this preserves their sum. Neither the engine's pace constant nor the evaluator's exact arrival time was an input to fitting. The model chose the wait. The experimenter supplied the contexts, itinerary, practice opportunities, consolidation rule, 150 ms scoring tolerance and timing of the chime.

On return, the direction reversed. All four model conditions executed independently on the same 240 appointments with fresh start times and target beats. There were 60 appointments per form or location, 12 for each seed. All evaluation checkpoints had been written to and restored from SQLite. Fast-memory clearing models a cold return.

| Condition | Already at venue | Walker | Bicycle | Unpracticed heron | Total within 150 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| After Gemini | 60 | 0 | 0 | 0 | 60/240 |
| After practice, temporary memory available | 60 | 60 | 60 | 0 | 180/240 |
| After practice, temporary memory cleared before consolidation | 60 | 0 | 0 | 0 | 60/240 |
| After consolidation, temporary memory cleared | 60 | 60 | 60 | 0 | 180/240 |

Each return worker rang the chime at the destination. Only the timing was scored. The practiced bicycle finished 17 ms from the beat and the walker 21 ms, versus 17,823 ms late for the unpracticed heron. The stationary control remained exact. For instance, seed 7's walker left the library after a 30,785 ms wait, then reached the Community Center and chimed at 163,869 ms against a 163,848 ms appointment. The forward and reverse legs have the same modeled length. The 240 appointments vary clocks and order over a single deterministic path. A useful next discrimination would be whether the resident can predict a new journey from measured pace and distance.

An independent check matched all 1,010 actual actions (50 practice and 960 evaluation) across the world observation database, the immutable receipt export and the model records. A second fresh execution produced identical receipts and states.

## Architecture

| Measure | v19 | v20 |
| --- | ---: | ---: |
| Saved PyTorch checkpoints per seed | 32 | 35 |
| Trainable parameter values across saved checkpoints per seed | 362–363 | 392–393 |
| Frozen parameter values / registered buffer values per seed | 16–20 / 1,918 | 16–20 / 1,918 |
| Active rendezvous head | absent | 2 clock inputs, 2 clock weights, 4 contexts × 2 delay values, 0 hidden layers, 1 output |
| Original executive orders / order-one neurons | 3 / 244 | 3 / 244 |
| Original order-one Q values / gate Q values | 976 / 32 | 976 / 32 |
| Original benchmark rungs | 106 | 111 |
| SQLite roles per seed / total state rows | 127 / 635 | 135 / 675 |

The additional 30 saved values are three snapshots of one ten-parameter head. No neurons or layers grew during practice. All 635 inherited state payloads are preserved. The machine-readable census in architecture-comparison.json lists all five seeds separately.

## Replay

With the full ZIP extracted, run `python3 rendezvous_replay.py --seed 7 --trial 4` to restore the illustrated walker example using standard Python and SQLite. Use `--stage entry`, `warm`, `reset` or `consolidated` to compare an actual departure under each condition. The full model includes all weights and both study rounds.

With the native package installed, run `python timing_study.py --states first.jsonl`, then `python rendezvous_study.py --first first.jsonl --states second.jsonl` to reproduce the fits against the receipts offline. A fresh world run adds `--world WAYFARER_CHECKOUT --store NEW.sqlite --receipts NEW.jsonl`. From the checkout, run `python study/neuromod2-v20/rebuild.py --check` to verify the saved states and both rounds. The optional Colab kit provides a small inference demonstration and a pinned full rebuild.
