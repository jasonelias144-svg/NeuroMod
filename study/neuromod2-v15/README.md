# NeuroMod2 v15 · Where to listen to a standing wave

Gemini's v15 adds five exercises about resonant patterns. NeuroMod2 implements the decision rules independently in Python and adds a PyTorch reader trained on noisy synthetic recordings. The full edition includes an audible example, the 127-file historical ZIP and the complete native source.

## Rungs 82–86

Both implementations used the original arenas and their scoring rules on seeds 7, 19, 36, 42 and 99. A stand-alone rung has nine 64-question episodes per seed. Each combined episode visits all four phases in order. The native model records individual decisions in bounded ledgers of up to sixteen entries per ledger.

| Rung | What the native solver does | Native correct | Selected original baseline correct |
| --- | --- | ---: | ---: |
| 82 | Computes standing-wave frequencies, coupled-mode efficiency, ideal cavity modes and diffraction offsets | 2,880 / 2,880 | 1,932 (half-wave linear) |
| 83 | Checks expression types, distributes products, measures overlap and entropy, and selects a valid expression by loss | 2,880 / 2,880 | 1,522 (untyped, without distribution) |
| 84 | Reads the supplied symmetry signatures, solves a two-mode eigenproblem, and checks chain and loop classifications | 2,880 / 2,880 | 1,879 (periodic, uncoupled) |
| 85 | Quantizes a signal, evaluates a comparator window, recalls a nearest binary prototype, and propagates delayed credit | 2,880 / 2,880 | 2,141 (single-threshold linear) |
| 86 | Switches between the four solvers over each 64-turn episode | 2,560 / 2,560 | 2,090 (simplified topology and analog decisions) |

Gemini's full combined solver also scored 2,560/2,560. These figures measure agreement on the benchmark's generated questions. The rung-84 solid-to-mode assignments are stipulated by its catalog, and its chain label uses its own unit-cell convention. Neither score is evidence that the catalog predicts material properties. Gemini's original passed 268 tests. All 86 archived rung scores reproduced, with the previously observed rung-29 storage count of 13 sealed and backed-up shards versus the archived 12. Its exported executive weights and blueprint matched byte for byte.

## Two resonators, one note

In this finite-mode simulation a half-wave resonator and a quarter-wave resonator of half its length have the same fundamental. They share a fixed end, a drive and two odd harmonics. Only the longer resonator can produce the second harmonic. At the midpoint of its length, this harmonic has a node. At one quarter of its length, its mode amplitude is maximal. Both sensor positions lie on both modeled resonators.

At each of five seeds, a PyTorch classifier fits a single second-harmonic amplitude threshold on 160 balanced calibration pairs measured at the quarter point. Testing uses another 128 pairs per seed, drawn independently. Each pair shares its fundamental, drive, phases and noise realizations across the two resonators. Each reading is a synthesized quarter second at 8,192 samples per second. A discrete Fourier transform measures amplitude at twice the fundamental. Test results are pooled across 640 pairs, or 1,280 classifications per condition.

| How the reading is taken | Correct | Accuracy |
| --- | ---: | ---: |
| One midpoint recording | 640 / 1,280 | 50.0% |
| Two midpoint recordings, averaging their measured amplitudes | 640 / 1,280 | 50.0% |
| Read at the quarter point | 1,193 / 1,280 | 93.2% |
| Read at the quarter point with the even harmonic removed from the drive | 640 / 1,280 | 50.0% |

At the midpoint, the two waveforms in a pair coincide. More observations there cannot recover the missing distinction. Moving works when the drive excites the distinguishing mode. If you can choose the position from the outset, a single quarter-point reading gives the same decision as moving there after listening at the midpoint. This tests a supplied family of resonators with known fundamentals and coherent recordings. The classifier learns its threshold. It does not learn the wave equation.

For seed 7, pair 1, both instruments play 128 Hz. At the midpoint they give identical 256 Hz band amplitudes of 0.03357601. At the quarter point the amplitudes are 0.04204647 and 0.12337320, falling on opposite sides of the learned threshold of 0.069536875. With that harmonic removed, both return 0.04204647. Listen to `resonators-demo.wav` for a separate clean 220 Hz demonstration. The first two one-second tones are the midpoint pair, the next two are the quarter-point pair. All four use the same gain and fundamental.

## What went into SQLite

All 475 v14 state rows are inherited byte for byte. Five new roles are stored for each of the five seeds. The 25 new rows contain 538,106 bytes of canonical JSON. Their payload hashes are distinct. The provenance table identifies each role and the edition in which it was introduced.

| New role | Data in each seed's row |
| --- | --- |
| `resonance.reader` | Explicit fitted threshold for local inference |
| `resonance.calibration` | 160 calibration pairs with drive, phases, noise seed and measured amplitudes |
| `resonance.trials` | 128 held-out pairs, recording parameters and noise seeds, four sets of paired measurements and five sets of decisions |
| `resonance.ledgers` | Bounded decisions made by the native solvers on the reference arenas |
| `resonance.combined` | Native per-phase counts, original full-solver score and baseline score |

The original ZIP contains SQLite runtime code and four JSON distribution exports. It ships no SQLite database file. The four exports are copied verbatim to the native `documents` table. A separate storage check sends the same 640 native trial pairs through the original and native SQLite scratchpads, closes both databases, and compares the stored rows. Sharing the inputs lets us distinguish how the writers serialize data from which model generated the observations.

## Try it offline

From the extracted full ZIP, standard Python can replay the bands and inspect their provenance.

```sh
python3 resonator_replay.py --seed 7 --pair 1
python3 sqlite_audit.py
python3 sqlite_audit.py --previous /path/to/NeuroMod2-v14.0.0-full.zip
```

With the included source and native dependencies installed, run `python3 resonance_study.py --replay 7` to regenerate the recordings and score them with the stored weights. Run `python3 compare_scratchpads.py` to repeat the cross-implementation storage check. To inspect the stored measurements in a SQLite client:

```sql
SELECT json_extract(CAST(data AS TEXT), '$[1].bands.moved')
FROM states WHERE seed=7 AND role='resonance.trials';
```

The build used Python 3.12, PyTorch 2.8.0 on CPU and NumPy 2.3.5. From the checkout, `python study/neuromod2-v15/bench.py --states states.jsonl` fits all five readers. Use `python study/neuromod2-v15/freeze.py states.jsonl` for the full ZIP and `sh study/neuromod2-v15/check.sh` for cumulative verification.
