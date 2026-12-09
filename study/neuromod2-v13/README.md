# V13 · Synthesis and living inquiry

This release closes the fifteen-rung study of Jason’s *A Mathematical Theory of Opposites* begun in v11. Parts IX–XII ask what survives a change in operation order, constraints, reporting or domain. The rebuild answers the original arenas with independent finite solvers, then puts the routing question to a small PyTorch model that can request a second observation.

## Original arenas and independent rebuild

| Rung | What is tested | Native correct | Comparison policy correct |
| --- | --- | ---: | ---: |
| 72 | Pitch reflection in two coordinate systems, order of pitch and synth operations, passing-tone resolution | 1,920 / 1,920 | 1,562 / 1,920 with static consonance and chromatic coordinates |
| 73 | Repair with a resource ceiling and a floor, compatibility of roles, incentives and a repeated-game threshold | 1,920 / 1,920 | 1,608 / 1,920 with addition and one-shot reasoning |
| 74 | Dependence when another input is held fixed, injectivity, additive contrast and recovery from a report | 1,920 / 1,920 | 1,625 / 1,920 with injectivity and nonempty-domain shortcuts |
| 75 | Transferring an optimum under a new bound, odd-cycle obstruction, limitations of a representation and revision audits | 1,920 / 1,920 | 1,468 / 1,920 with surface-level transfer |
| 76 | All four phases in a shared sequence | 2,560 / 2,560 | 2,091 / 2,560 with the combined comparison policy |

All counts use seeds 7, 19, 36, 42 and 99. Each stand-alone phase had eight episodes of 48 questions per seed. The capstone had eight episodes of 16 questions per phase per seed. Gemini’s original full solver also scored 2,560 / 2,560 in that sequence. These four solvers apply explicit rules to the finite families and conventions specified by the arenas. The synthetic payoff categories use strict preferences. The music labels describe the supplied motifs and passing-tone convention. They are not a general classifier for counterpoint. Each phase and the combined run retain up to sixteen salient verdicts.

In the score example, D–A–F–D becomes A–D–F–A. In scale-degree coordinates 0–4–2–0 and 4–0–2–4, every corresponding pair sums to four. In MIDI semitones the sums are 131, 131, 130 and 131. Calling the passage an exact reflection makes sense once we specify which quantity is being reflected.

## Can a resident identify two synth patches by sound?

Both patches multiply a carrier tone by a modulating tone and apply the same low-pass filter. Multiplication creates a lower and an upper frequency. A filter applied afterward attenuates those frequencies separately. Filtering the carrier first gives both new frequencies the same initial attenuation. The experiment asks a reader to identify the order from noisy measurements of the two resulting amplitudes.

NumPy synthesizes 2,048 samples per observation at 8,192 Hz. It executes the filter on a periodic waveform and measures both sidebands by Fourier transform. The test tones fall on transform bins. Before adding shared noise, each patch output is normalized to the same RMS level. Each pair uses the same carrier, cutoff, modulation and noise in both wiring orders. The model sees only the sideband measurements. The route label, cutoff and noise seed are retained for audit.

For each seed, two one-feature logistic models are fitted with PyTorch on 128 labeled patch pairs, one model per probe width. A separate 64-pair validation set selects the uncertainty interval that justifies a second probe, charging 0.05 units per extra probe against one unit for a correct answer. Testing uses 128 fresh filtered pairs and 16 bypass pairs per seed. Both potential probe readings are saved for comparison. During a selective decision the second reading is requested through a callback only when required.

| Listening policy | Correct on filtered patches | Observations used |
| --- | ---: | ---: |
| One narrow probe | 1,040 / 1,280 | 1,280 |
| Start narrow, request a wider probe when uncertain | 1,249 / 1,280 | 2,142 |
| Start with one wide probe | 1,279 / 1,280 | 1,280 |

Here “wide” refers to greater separation between the two modulation sidebands. The wide observation can be used first because the patch returns to the same steady state for every probe. Selective follow-up improved the narrow probe but was dominated by starting wide on this set. For a musician allowed to choose a test tone, the informative choice costs no extra turn.

With the filter bypassed, both wiring orders generate exactly the same waveform and see the same noise within each pair. All three policies scored 80 / 160 under forced choice. The selective reader still asked 132 times, exposing a limitation of its uncertainty rule. The results apply to these two wiring orders and this noise distribution, not to arbitrary instruments or a general ability to hear music.

## Listen and replay

Open `synth-demo.wav` directly from the full ZIP. It contains a short synthesized four-note A/B example, with a half-second pause between phrases. The first filters before modulation. The second filters afterward. Both play the same pitches. This noise-free listening example is separate from the scored trials.

From the extracted full edition, the following commands run in standard Python with SQLite.

```sh
python3 play.py --seed 7 --patch-case 4
python3 play.py --seed 7 --patch-case 4 --wide-first
python3 play.py --seed 7 --patch-case 0 --bypass
python3 play.py --weights synthesis.patch
```

Seed 7, case 4 used a 360 Hz carrier. A 16 Hz modulation gave the reader a 0.644 model score for filtering last. A 232 Hz modulation changed that score to 0.061. The stored routing confirms that the filter came first. Scores are outputs of the fitted models.

With the included native source and PyTorch/NumPy installed, `python3 synthesis_study.py --replay 7` reproduces all five studies. From the release checkout, `sh study/neuromod2-v13/check.sh` checks cumulative releases. To retrain and freeze this edition, use `python study/neuromod2-v13/bench.py --states states.jsonl`, then `python study/neuromod2-v13/freeze.py states.jsonl`. A separate lightweight Colab kit provides an optional rebuild.

The original ZIP and all 117 files are preserved. The original’s 240 tests passed, all 76 benchmark scores reproduced and its executive weights and blueprint matched byte for byte. The fresh rung-29 export sealed and backed up 13 shards against the archived 12. The full release contains 450 SQLite state records. All 425 v12 records retain their original bytes. The additional 25 store fitted weights, calibration and validation data, held-out patch observations, verdicts and capstone results.
