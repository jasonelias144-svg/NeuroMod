# NeuroMod2 v16 · When does a circuit model need to grow?

A straight line can represent a linear amplifier. When the output clips at its upper and lower voltage limits, the response has two bends. We gave the native PyTorch specialist permission to add one hidden layer with up to two rectified linear units. In all five independent runs it learned both bends on the clipped circuit and kept the straight-line control at zero hidden units.

## Design and measurements

Each seed generated a different simulated transfer curve. The fitter saw 120 noisy calibration points, with 96 separate noisy readings for choosing width. For each of widths 0, 1 and 2, it searched knot positions on the same nine-point grid and fit coefficients on training data. An increase was admitted only when validation root-mean-square error improved by more than 0.003 output units. The test used another 128 inputs per seed with known noiseless targets. The linear control used the same inputs and noise draws. The generator drew clipping positions from the fitter's grid. These results measure recovery of a simple synthetic curve under those conditions.

The initial graph had a direct input-to-output edge, an intercept and a slope. The final clipped graph retains the skip and adds two fixed unit input edges and two fitted output gains. Its six trainable scalars consist of two base coefficients, two fitted hinge positions and two gains. PyTorch stores all six as Parameters. The architecture search fits the hinge positions by grid search and the other coefficients by least squares. Each rejected candidate and its validation result remain in SQLite. The archived executive and previously shipped native checkpoints are preserved separately.

## Rungs 87–91

The Python implementation answers four sets of historical questions and routes them through the original capstone. Each rung has 2,560 decisions over five seeds. The questions, scoring and selected comparison policies come from the unchanged historical release. These scores measure behavior on the supplied finite arenas.

| Rung | Subject | Native correct | Selected reference control correct |
| --- | --- | ---: | ---: |
| 87 | RC transients, diode current, amplifier rails and 555 timing | 2,560 | 1,643 |
| 88 | Firing rates, plasticity, delayed reward and transfer | 2,560 | 1,543 |
| 89 | Static syntax checks, protected functions, hash chains and resource allocation | 2,560 | 1,838 |
| 90 | Valence, resource curves, temperament, counterpoint and fugue motifs | 2,560 | 1,603 |
| 91 | All four domains in sequence | 2,560 | 2,196 |

The historical capstone also answered all its questions correctly. Rung 89 parses source text as a toy grading exercise. Proposals are never executed. Rung 90 identifies the interval sequence in a transposition of B–A–C–H and compares entries under stipulated rules.

## Offline and reproducible

Unpack the full ZIP. Run `python3 amplifier_replay.py --seed 7 --x .37` for a prediction using only standard Python and the frozen weights. Read `architecture-comparison.json` for the version-by-version counts. With the native runtime installed, run `python3 systems_study.py --replay 7` to regenerate the seed's decisions and measurements. The optional Colab kit reproduces the full edition. The release contains 500 inherited SQLite states and 30 additional states (six roles for each of five seeds). The trial, calibration and growth records are available alongside the fitted model. Use `python3 sqlite_audit.py --previous PATH_TO_V15_FULL_ZIP` to compare the inherited payload bytes.

Gemini's supplied ZIP has 132 files and four exported JSON documents, including explicit executive weights. It contains no SQLite database file. All 282 historical tests passed, all 91 archived benchmark scores reproduced, and the executive weights and blueprint matched the fresh export byte for byte. On rung 29 the original recorded 12 sealed and backed-up shards and the local run recorded 13 for both counts.

## Architecture comparison

| Metric | v15 | v16 | Change |
| --- | ---: | ---: | ---: |
| Native PyTorch role checkpoints per seed | 24 | 25 | +1 |
| Trainable scalars in those checkpoints per seed | 342–343 | 348–349 | +6 in each |
| Frozen Parameter scalars per seed | 16–20 | 16–20 | 0 |
| Registered buffer scalars per seed | 1,918 | 1,918 | 0 |
| Clipped amplifier hidden layers / width / edges | Absent | 1 / 2 / 5 | New specialist |
| Historical executive orders / order-1 neurons | 3 / 244 | 3 / 244 | 0 |
| Historical order-1 / gate Q-values | 976 / 32 | 976 / 32 | 0 |
| Historical benchmark rungs | 86 | 91 | +5 |
| SQLite role families per seed / total seed-role records | 100 / 500 | 106 / 530 | +6 / +30 |

The native census counts registered tensors for every restorable PyTorch role, including earlier training snapshots and controls. Some learned thresholds are stored in buffers, and other fitted models use NumPy or plain data. The counts describe the saved PyTorch roles at one seed. The five seeds are independent runs. Full per-role counts are in [the comparison data](architecture-comparison.json).

On 640 held-out inputs, pooled root-mean-square error was 0.064820 output units for the affine fit to the clipped circuit and 0.000426 for the learned two-hinge fit. The linear control scored 0.000290 with its original two parameters. The direct SQLite audit found 210,135 bytes in the 30 new payloads and zero payload hashes shared with v15.
