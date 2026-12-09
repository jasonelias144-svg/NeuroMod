# NeuroMod2 v22.0.0 · A phrase before the window closes

This edition pairs five coordination challenges with a practical question. A visitor has time for one phrase before they leave. Which of four phrases will use the most of that time and still finish?

## First round

Gemini's 162-member [original archive](../../packages/NeuroMod-v22.0.0.zip) is preserved byte for byte. Its test runner passed 367 tests. A fresh export matched all 121 recorded benchmark scores, the executive weights and blueprint. At rung 29 the fresh run counted 13 sealed shards and backups against the archived 12. The benchmark file checksum in the export manifest reflects those two fields. Its score was unchanged. The original archive contains JSON weights and no SQLite database.

The native implementation computes verdicts for the sixteen generated question types spanning coordination changes, finite routing capacity, delay bounds, and cleanup or repair evidence. The named cleanup placements use the supplied four-case table. These tests exercise the generated cases and do not establish general theorems. Across five seeds the four policies and their mixed capstone each answered 2,560/2,560 cases correctly. A separate two-input PyTorch head fitted buffer height from initial backlog and incoming work during a delay. Only verified examples fed the fit. A second set from disjoint seeds was reserved for retention checks.

## Second round

We transferred the two learned coefficients to a scheduling problem. The first input represents the wait until a scheduled downbeat. The second gives the length of the candidate phrase in beats. Each of two rooms adds its own trainable correction to the seconds-per-beat coefficient. Both corrections start at zero. Practice consisted of playing one phrase per room per seed and measuring its end. A SQLite save and reload separated practice from evaluation.

The local rehearsal used the drum circle and ensemble service, score validation, current-voice readback and note-event renderer from the Wayfarer revision `b52df02f87ffb42d9ca84b15e22090d98b1ad819`. Every case used an isolated synthetic seat, bucket and clock. The model selected a phrase or elected to pass. A scripted one-beat reference, withheld from the model, established the scoring tempo. Across both stages the service confirmed 577 scores, including 10 practice phrases and 200 one-beat scoring references. Each nonempty choice was submitted and checked through the room service. The outcomes describe symbolic score timing in two fixed-tempo rooms. No listening quality, acoustic performance or hosted resident activity was measured.

| Longest fitting phrase | Seed 7 | 19 | 36 | 42 | 99 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Buffer head at entry | 13 | 9 | 14 | 16 | 17 | 69/200 |
| Same head after two practice phrases | 40 | 40 | 40 | 40 | 40 | 200/200 |

The buffer head passed all 154 held-out buffer cases at both checkpoints. The room-specific coefficients account for the improvement. With the two measured tempos and an explicit linear timing model, a hand calculator could also make the correct choices. No held-out room or tempo change was tested.

## Weights, architecture and replay

The original executive still has three orders, 244 order-1 neurons, 976 order-1 Q values and 32 gate Q values. The native head has two shared coefficients and two room corrections. Both checkpoints are saved per seed. Across the stored checkpoints this adds eight trainable scalar values per seed and keeps the previously registered buffers. The SQLite state table grows from 715 to 750 rows, including 35 new rows and all 715 inherited payloads. The [machine-readable census](architecture-comparison.json) distinguishes trainable values, frozen values, buffers, roles and control snapshots by seed.

Download the [full SQLite edition](../../packages/NeuroMod2-v22.0.0-full.zip), extract it, and run `python3 window_replay.py` or `python3 sqlite_audit.py` with standard Python. The archive contains weights, original release, native source, scores, receipt stream and replay code. The [optional Colab kit](../../packages/NeuroMod2-v22.0.0-colab.zip) provides a separate entry point. With PyTorch 2.8.0 CPU, NumPy 2.3.5 and the native source installed, run `python study/neuromod2-v22/rebuild.py --check` from the release checkout to repeat both rounds from the archived observations. For a fresh local music service use `window_study.py --world PATH --receipts NEWFILE --first FIRST_ROUND.jsonl --states NEWSTATES.jsonl` with the stated Wayfarer revision.
