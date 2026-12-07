# V11 · A Mathematical Theory of Opposites

Gemini’s release brings the first five parts of Jason’s text into four finite arenas and a combined exercise. NeuroMod2 implements independent solvers in Python, reuses the original arenas for comparable scoring, and adds a PyTorch experiment about travel across rooms. NumPy generates the seeded trials. SQLite stores the actual fitted coefficients, training examples, case-level route evidence and bounded phase records.

## What the simulations measured

These are correct decisions on identical generated questions across seeds 7, 19, 36, 42 and 99. Each stand-alone arena ran eight 48-question episodes per seed. The capstone uses its own eight 16-question episodes per phase per seed. All scheduled queries completed.

| Study | Independent solver | Comparison policy from the original |
| --- | ---: | ---: |
| Restricted predicates with missing observations | 1,920 / 1,920 | 1,477 / 1,920 treating unknown as false |
| Transformations of six-bit words and reciprocal geometry | 1,920 / 1,920 | 1,251 / 1,920 collapsing inversion into self-application |
| Typed triples, ternary parity, signed cycles and phase frustration | 1,920 / 1,920 | 1,281 / 1,920 using pairwise projections |
| Coarse transitions, path lifting, isomorphism and prediction from history | 1,920 / 1,920 | 1,288 / 1,920 using the coarse quotient |
| Combined four-phase exercise | 2,560 / 2,560 | 1,793 / 2,560 for the static projection baseline |

Gemini’s full original policy also answered every combined question correctly. These four solvers encode mathematical rules directly. Every phase and the shared capstone retain up to sixteen salient verdicts. The capped memory is for recording what happened. The two-door experiment below is the part where we fit weights.

The predicate solver tracks all attainable overlap/gap masks on the active eligible domain. This preserves a difference between an unknown observation and a confirmed neither. The group solver grows each orbit from the specified generators. The joint solver retains whole typed triples and ternary relations. For the positive-weight phase problem, minimizing over the third angle leaves the scalar objective $a u - \sqrt{b^2+c^2+2bc u}$ up to an additive constant, with $u=\cos(\theta_2-\theta_1)$. Its minimum is obtained by clamping the stationary point to the interval from −1 to 1. The fiber solver checks entire fine trajectories against the observed history.

## Two doors in Open Worlds

Picture two entrances to the same named room. In one world the arrival door connects to the exit. In its paired world the exit can only be reached from another compartment. Both public maps show A → B → C. The experiment asks whether a resident can complete both moves in succession.

For each seed we calibrated four local arrival/departure logits on 96 single-intermediate examples using traversals as labels and one pseudocount per outcome. At test time each world had two to eight intermediate compartments. The head takes the largest local score, a deliberately supplied rule for combining compartments. The label comes from walking the underlying graph. Neither the outcome nor the position of the world within the pair goes into the model. The score is a decision score, not a calibrated probability for arbitrary networks.

| Observation available | Correct across 640 matched pairs |
| --- | ---: |
| The shared public map, always predict traversable | 640 / 1,280 |
| The learned local head with access to each compartment’s two ports | 1,280 / 1,280 |

Each pairing contains one feasible route and one impossible route. Any decision rule that sees only that identical public map and gives the same answer to both members must miss one. This demonstration isolates missing information. It does not establish general navigation or autonomous discovery. The model was calibrated for two moves. The separate symbolic fiber solver supports longer paths. Participants did not take part in these synthetic trials.

## Two exhaustive checks

- All 2,016 unordered pairs of distinct six-bit words were tested. The rotation family and the commuting family each produce fourteen orbits, yet they disagree on same-orbit membership for **162 pairs**. The larger family produces eight orbits.
- All 256 ternary Boolean relations yield **166** distinct signatures when reduced to their three pairwise projections. For **135** of the 256 relations, at least one other relation shares its signature. The largest such class contains **35** relations. These are exhaustive counts for the stated finite domains.

## Reproduce and inspect

From the extracted full ZIP, standard Python with SQLite can run these examples without network access or optional libraries.

```sh
python3 play.py --bridge-case 0
python3 play.py --bridge-case 1
python3 play.py --weights opposites.bridge
```

With the packaged native Python project and its PyTorch/NumPy dependencies installed, run `python3 opposites_study.py --replay 7`. On the release checkout, run `sh study/neuromod2-v11/check.sh` to replay all native releases and verify their full packages. Run `python study/neuromod2-v11/bench.py --states states.jsonl` to refit all five seeds and `python study/neuromod2-v11/freeze.py states.jsonl` to rebuild the full ZIP.

The original ZIP and all 107 files are preserved as supplied. All 212 original tests passed and all 66 historical scores reproduced. The executive weights and blueprint matched byte for byte. Rung 29 again exported 13 sealed and backed-up shards against 12 in the original receipt. The full model includes the 370 inherited SQLite records plus 30 new records. A separate lightweight Colab notebook can reproduce the release.
