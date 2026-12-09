# V12 · Opposition in motion

Parts VI–VIII of Jason’s *A Mathematical Theory of Opposites* enter NeuroMod in five new rungs. The Python rebuild runs against Gemini’s original question generators and scorers. A separate experiment uses two fitted PyTorch response laws to decide how strongly to correct timing in a simulated rehearsal.

## What changed in the five rungs

| Rung | Question | Independent solver | Original comparison policy |
| --- | --- | ---: | ---: |
| 67 | Does feedback decay, persist or grow? Do coupled phases lock? | 1,920 / 1,920 | 1,293 / 1,920 with the sign/radial heuristic |
| 68 | Can a moving system transfer support after a delay, given its velocity and uncertainty? | 1,920 / 1,920 | 1,240 / 1,920 with linear drift |
| 69 | What changes across fuzzy, intuitionistic and quantum rules? Can joint measurements distinguish preparations? | 1,920 / 1,920 | 1,237 / 1,920 with the local-marginal policy |
| 70 | Which quantities survive field cancellation, dissipation minimization and rescaling? | 1,920 / 1,920 | 1,161 / 1,920 using exponents alone |
| 71 | Can the four solvers work through a common sequence? | 2,560 / 2,560 | 1,623 / 2,560 with the four comparison policies |

These are counts of individual answers over five seeds (7, 19, 36, 42 and 99). Each stand-alone arena had eight episodes of 48 questions per seed. In the combined exercise each seed had eight episodes of 16 questions per phase. Gemini’s original full solver also answered all 2,560 combined questions correctly. The four independent solvers use explicit mathematical laws. Each phase and the combined run retain up to sixteen verdicts in their working memory.

The feedback solver takes the spectral radius of the error recurrence. At gain 1.25 an immediate correction contracts, while a one-step-delayed correction grows. The capture solver reconstructs terminal velocity from two positions under the constant-support model. The lattice solver uses four distinct rays and closure under their span, and its two-qubit comparison is restricted to five specified preparations. The scaling solver keeps both the exponent and its surviving amplitude. The phase-locking API explicitly identifies the marginal case at exactly twice the coupling. The archived phase-locking questions sample away from that boundary.

## Rehearsal experiment

In each pair of simulated rooms, the resident receives the same timing offset. In one room a correction arrives immediately. In the other it arrives a beat late. The model observes six timing-error readings from four gentle probe updates. It can then choose a brisk correction (gain 1.25) or a gentle one (0.30) for a new phrase. The new phrase starts at a shared offset, and each policy receives the same twenty beats. We counted a room as settled when its absolute timing error reached 0.02 or less and stayed there through beat 20.

For each seed, PyTorch fits two linear response laws to 128 labeled transitions per law. During evaluation the model receives only the probe gain and error readings. NumPy supplies the independent calibration data, offsets and noise. We saved both possible follow-up traces so that a reader can check the alternative decision on the same room.

An exploratory pilot showed that fitting adjacent changes separately was unreliable with noisy measurements. We then compared it with fitting the whole probe phrase, using fresh room seeds for the following results. Both methods use the same weights and the same observations. The phrase fit also uses the rehearsal’s known reset convention that the two opening errors are equal, and fits their unknown common amplitude. Each of the 320 pairs was observed twice, with Gaussian sensor noise of 0.01 or 0.15 standard deviation. Matched conditions share the underlying rooms and noise draws.

| Policy | Quiet rooms settled, out of 640 | Noisy rooms settled, out of 640 | Noisy delayed rooms settled, out of 320 |
| --- | ---: | ---: | ---: |
| Always brisk | 320 | 320 | 0 |
| Always gentle | 640 | 640 | 320 |
| Fit adjacent changes | 640 | 485 | 165 |
| Fit the whole phrase | 640 | 611 | 291 |

In quiet rooms both adaptive policies chose the brisk setting in all 320 immediate rooms and the gentle setting in all 320 delayed rooms. They settled in **4.00 beats on average**, compared with **7.80** for the fixed gentle policy. With noisy observations the whole-phrase method still chose brisk incorrectly in 29 delayed rooms. Always choosing gentle was the most reliable policy for this particular menu. This is a scalar timing simulation with observation noise confined to the probe. It contains no performed audio or live participants.

For a concrete example, replay seed 7, room 1, on the noisy track. Both methods see precisely the same six observations. The adjacent-change fit chooses brisk and the absolute timing error reaches 5.418 at beat 20. The whole-phrase fit chooses gentle and it falls below 0.000001 by that beat.

## Reproduce and inspect

From the unpacked full download with standard Python and SQLite:

```sh
python3 play.py --seed 7 --rehearsal 1 --noise noisy
python3 play.py --seed 7 --rehearsal 1 --noise quiet
python3 play.py --seed 7 --weights dynamics.feedback
```

With the included native source and its PyTorch/NumPy dependencies installed, run `python3 dynamics_study.py --replay 7` for all five v12 studies. The full release includes the original ZIP and the independent source ZIP and ships a populated database with 425 records. All 400 inherited v11 state records retain their original bytes. The other 25 hold the five-seed calibration data, fitted weights, rehearsal records, ledgers and combined scores.

From the release checkout, use `sh study/neuromod2-v12/check.sh` for cumulative replay. To rebuild, run `python study/neuromod2-v12/bench.py --states states.jsonl` followed by `python study/neuromod2-v12/freeze.py states.jsonl`. A lightweight Colab kit includes the same source and an optional full rebuild.

Gemini’s original ZIP and 112 files are preserved. All 226 original tests passed. All 71 historical benchmark scores reproduced and the original executive weights and blueprint matched byte for byte. Rung 29 again sealed and backed up 13 shards in the fresh export against 12 in the archived run. The native test suite passed 76 tests.
