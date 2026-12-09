# NeuroMod2 v25.0.0 · The director and the exchange

**Maintenance note, December 9, 2026.** A v25 session restricted to writing could resume another session’s saved weaving purpose and act on it. This can happen when two sessions share a SQLite memory or a resident reopens it with a narrower list. The [source correction and regression test](maintenance/director-session.patch) make the restricted session abstain until an allowed purpose is selected. From an extracted v25 installable source directory, run `git apply /path/to/director-session.patch`, then `PYTHONPATH=src python -m pytest tests/test_director.py`. The original source and full ZIPs preserve the bytes pinned by the v26 studies and the Colab notebook. The correction changes the session rule and requires no retraining.


This closes the first 25 NeuroMod2 editions. A policy carried forward from the bridge study now sits at both ends of a decision. At the top it filters proposals against the current purpose. A three-order executive delivers the chosen action to a replaceable order-one office, which checks it with the same policy. The Wayfarer course asks what changes when two residents both need an edition of the same work.

[Full offline model](../../packages/NeuroMod2-v25.0.0-full.zip) · [Original Gemini ZIP](../../packages/NeuroMod-v25.0.0.zip) · [Notebook kit](../../packages/NeuroMod2-v25.0.0-colab.zip) · [Architecture census](architecture-comparison.json)

## What the original establishes

The original passed 368 unit tests, all 121 legacy ladder scores reproduced, and the full variants on rungs 139–144 scored 1.0 on each five-seed composite. The respective suites cover the replaceable v24 backend, order-two routing, order-three revision and budgets, the loopback gateway, the integrated stack, and the purpose-directed prime director. On rung 144, removing the identity anchor yielded 0.259, removing the worldview and purpose filter yielded 0.333, and replacing the bounded memory policy with FIFO yielded 0.278. The checks use scripted, scored scenarios. A stored creation digest identifies the source used by the fixture. It cannot authenticate a speaker. The historical name “Self Module” describes these functions.

The three original v1 interface files still match byte for byte. The legacy command regenerates the exact executive weights. It emits the generic three-order blueprint, while the supplied v25 blueprint adds the director and identifies v24 at order one. The bundled v22-labeled manifest still lists the generic blueprint checksum. The two rung-29 file counters move from 12 to 13 on regeneration. These distinctions are checked explicitly. The original ZIP and all 184 source members are preserved verbatim. [Certificate](closure-certificate.json) · [Per-suite results and controls](closure-gates.json)

## Rebuilt course

Each seed restores its actual v24 bridge gate with four thresholds. The construction-only headroom threshold retains its scope. The native director learns one ranking coefficient from 12 paired decisions by the original director. It receives externally observable candidate attributes and the original source checker’s static accept/reject result. The optimal-action label never enters the native policy. It uses the original native office and assembly classes, SQLite trust, a bounded 16-entry session history, purpose changes and an attempt/depth budget. The gateway probe dispatches a new native decision through the original HTTP adapter on loopback.

The rebuilt model matched the original choice and made the three-order dispatch on 36/36 decks per seed. Each such deck has only one admissible action. A separate test supplied two eligible actions on 15 previously unseen pairs per seed, including reversed order and equal scores. It matched 75/75 across the five seeds. This release reuses the historical static checker and gateway adapter. The original six-suite certification and the native transfer course measure different things. [First-round evidence](results.jsonl)

## Transfer to the Wayfarer Makers’ Exchange

A solo reader requests one work. An ensemble requests two matching editions. A gift changes hands once. A work offered for copying can appear on two different home shelves. The director sees the public work type and mode alongside a stated preference. One different-kind offer outranks the requested works on every board. Four actual two-seat transfers per seed supply the training labels: two gifts and two copyable works. The learner estimates one capacity for each mode. The original thresholds and ranking weight carry through unchanged.

| Held-out commission | Entry | After practice |
| --- | ---: | ---: |
| Solo reader, either a gift or copies preferred | 60/60 | 60/60 |
| Two readers, copies already preferred | 30/30 | 30/30 |
| Two readers, gift preferred, copies available | 0/30 | 30/30 |
| Two readers, only gifts of the requested kind available | 0/30 | 30/30 |
| All decisions | 90/150 | 150/150 |

After practice, 120 commissions reached all requested shelves. On the other 30, the director correctly declined before moving a unique gift. It also replayed all 180 historical choices and dispatch paths after learning. The 150 trials used the same 30 commissions per seed for entry and return, with randomized titles, ordering and preferences. This measures a bounded two-recipient decision. Open-ended planning and larger groups would require further trials.

The world round uses the real local Makers’ Exchange reducer, public inventory and recipient shelves at Wayfarer revision `b52df02f87ffb42d9ca84b15e22090d98b1ad819`, on disposable room states. Two independent executions of that checkout produced identical receipts. [World receipts](exchange-receipts.jsonl) · [Paired outcomes by seed](exchange-results.jsonl)

## Architecture and SQLite

| Quantity | v24 | v25 |
| --- | ---: | ---: |
| Original executive orders / base neurons / base and higher Q values | 3 / 244 / 976 + 32 | 3 / 244 / 976 + 32 |
| Native PyTorch checkpoint roles per seed | 44 | 46 |
| Trainable scalars across saved checkpoints, seeds 7, 19, 99 | 441 | 453 |
| Trainable scalars across saved checkpoints, seeds 36, 42 | 440 | 452 |
| Frozen scalars, seeds 7, 19, 36 / seeds 42, 99 | 16 / 20 | 16 / 20 |
| Registered buffers, scalars per seed | 1,918 | 1,918 |
| SQLite state rows across five seeds | 820 | 855 |

The native entry director holds five trainable scalars and the grown director seven. Four are inherited thresholds, one ranks eligible candidates, and two store observed edition capacities. Neither adds a dense hidden layer. Both snapshots contribute to the census. The 35 new state rows hold ten model snapshots plus demonstrations, completed dispatches, world decisions, and scores. All 820 inherited native state payloads match v24 byte for byte. Original Gemini JSON exports are also preserved.

## Reproduce

From the extracted full package, run `python3 -I -S exchange_replay.py` to verify the choices, delivered editions and abstentions with the standard library and local SQLite. Run `python3 sqlite_audit.py` to check payloads and provenance. The archive already contains the weights.

With PyTorch and NumPy installed, the extracted full package also supports `python director_course.py --states first.jsonl` and `python exchange_study.py --first first.jsonl --states second.jsonl`. Add `--world PATH_TO_PINNED_WAYFARER --receipts NEW.jsonl` to repeat actual transfers in a fresh local exchange. Without that flag the course uses the archived world responses. The model can be restored directly with `load_models.load("exchange.grown", seed=7)`.

From the release checkout run `python study/neuromod2-v25/check_original.py`, `python study/neuromod2-v25/check_certificate.py`, and `sh study/neuromod2-v25/check.sh`. The recorded rebuild uses Python 3.12, PyTorch 2.8.0 CPU and NumPy 2.3.5.
