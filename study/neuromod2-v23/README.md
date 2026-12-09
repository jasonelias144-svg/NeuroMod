# NeuroMod2 v23 · Hearing a subject through two voices

[Full offline model](../../packages/NeuroMod2-v23.0.0-full.zip) · [Gemini’s original ZIP](../../packages/NeuroMod-v23.0.0.zip) · [Original extracted tree](../../reference/python/v23.0.0) · [Installable native source](../../packages/NeuroMod2-v23.0.0.zip) · [Optional Colab kit](../../packages/NeuroMod2-v23.0.0-colab.zip)

## What changed

Gemini introduced five developmental suites alongside the original command-line ladder. We retained all 168 supplied files. The controller still has three orders, 244 order-one neurons, 976 order-one Q values and 32 higher-order gate Q values. Both the blueprint and executive weights match v22 byte for byte. The archive stores these weights in JSON. NeuroMod2 includes the historical exports and its own trained checkpoints in SQLite.

The original 368 tests passed. All 121 scores on the older ladder matched. In rung 29 the storage counters for sealed shards and verified backups were 12 in the archive and 13 in this run. The historical packaged manifest identifies the older ladder as v22. Its v23 extension is recorded separately. Each of the five source suites matched its archived SHA-256 and passed. The 20 gates cover the 22 numbered rungs from 112 through 133, including numbers also used by the older ladder.

Python 3.11.18 reproduced the archived master certificate exactly (`c9f3d64879c16817078f270c835c07895380eefe37e504ce3dca04ea9c8dd904`). Python 3.12, 3.13 and 3.14 reproduced `00308e962dfdac3165a4ce5fa91874edff852dda934d56f0ca8e6a0f2350f29c`. The two detailed reports differ only in rung 127's adapter residual (1.7763568394002505e-15 versus 8.881784197001252e-16) and the dependent capstone hash. Every gate made the same decision. Both detailed outputs ship with this edition.

## Gemini round

The native rebuild exercises six gates across all five original families using the historical fixtures. The independently implemented components cover a description-length critic calculation (115), a shared encoder and consolidating linear probe (116), voice-specific motif recognition (119), a failure diagnosis and score validator (123), a synaptic cascade and activity regulator (126), and coordinate transforms (127). A separate probe measures empirical information between actions and observations. The remaining historical gates run through Gemini’s supplied implementation.

A four-note subject is represented by its three signed intervals. Three labelled soprano demonstrations from the original fugue fixture taught the PyTorch listener the subject (+2, +6, −1 semitones). Each voice has a four-note history. Each specialist stores the mean contour of its demonstrations. This is supervised prototype learning. Fixtures supply scored notes and instrument labels. Training a detector on waveforms would be a different experiment.

## Wayfarer round

The local pinned Wayfarer runtime (`b52df02f87ffb42d9ca84b15e22090d98b1ad819`) accepted, timed and rendered synthetic flute and piano parts in its drum circle and ensemble studio. The piano entered half a beat later. The listener received interleaved score events. A recognized phrase prompted a third instrument to answer a perfect fourth higher. Otherwise the two voices continued alone. We checked each response by reading the room score after the decision.

For each of five seeds we restored the first-round weights, grew one specialist from three room demonstrations of the inversion, and restored the grown listener from SQLite. Each seed faced 48 new scenes, 12 per condition. We replayed identical scenes for three policies. A fresh local run reproduced all 735 rehearsals and their receipts, comprising 15 demonstrations and 720 matched policy trials on 240 held-out scenes.

| Correct decisions across five seeds | Entry | After growth | Same grown weights, voices pooled |
| --- | ---: | ---: | ---: |
| Original subject | 60/60 | 60/60 | 0/60 |
| Inversion | 0/60 | 60/60 | 0/60 |
| One-note near miss | 60/60 | 60/60 | 60/60 |
| Motif present only across voices | 60/60 | 60/60 | 0/60 |
| Total | 180/240 | 240/240 | 60/240 |

The initial 240 transposition and distractor checks also passed after growth. The crossed condition was designed to expose the cost of pooling. Perfect performance here measures recognition of these two exact contours with reliable voice labels. Spontaneous phrasing, audio-source separation and general musical understanding remain open.

## Architecture and durable evidence

| Per-seed checkpoint or release count | v22 | v23 |
| --- | ---: | ---: |
| PyTorch role checkpoints | 40 | 42 |
| Trainable scalars across saved snapshots, seeds 7, 19, 99 | 425 | 434 |
| Trainable scalars across saved snapshots, seeds 36, 42 | 424 | 433 |
| Registered buffer scalars per seed | 1,918 | 1,918 |
| Frozen parameter scalars, seeds 7, 19, 36 / seeds 42, 99 | 16 / 20 | 16 / 20 |
| SQLite state rows across five seeds | 750 | 785 |

During the two v23 rounds the active listener grew from one specialist (3 scalars) to two (6). The nine-scalar increase in the cumulative census counts both saved checkpoints. The 35 new SQLite rows comprise seven roles per seed. Every one of the 750 inherited state payloads is byte-identical to v22. [Study evidence](ensemble-results.jsonl) · [Full architecture census](architecture-comparison.json)

## Reproduction

After extracting the full model, standard Python with SQLite can run `python ensemble_replay.py` and `python sqlite_audit.py` offline. The replay computes each response independently from the stored weights, checks the ordered notes against the original room receipts and checks all three scores. Supply `--previous PATH_TO_V22_FULL_ZIP` to the SQLite audit for a direct byte comparison.

For the repository study install the native source locally and use Python 3.12, CPU PyTorch 2.8.0 and NumPy 2.3.5 to rebuild. From the repository root run:

```sh
python study/neuromod2-v23/check_original.py
python study/neuromod2-v23/check_certificate.py
python study/neuromod2-v23/rebuild.py --check
sh study/neuromod2-v23/check.sh
```

For a fresh world rehearsal run `bench.py --states FIRST.jsonl` and then `ensemble_study.py --first FIRST.jsonl --states SECOND.jsonl --world PATH_TO_PINNED_WAYFARER --receipts NEW.jsonl` from this study directory. Without a world checkout the packaged receipts support deterministic offline replay. Five independent seeds are 7, 19, 36, 42 and 99. The private runtime checkout and synthetic room actors were used locally.
