# NeuroMod2 v14 · What the lantern remembers

This edition begins the Patterns and the Brain series. Its native solvers handle four different questions about what a representation preserves. The fifth rung combines them over 64 turns. The attached Gemini ZIP is preserved byte-for-byte along with all 122 source and distribution files.

## Common arena comparison

Both implementations used the original question generators and scoring rules with seeds 7, 19, 36, 42 and 99. Each stand-alone rung has nine 64-question episodes per seed. The combined rung has eight 64-question episodes per seed. The native solvers implement the rules independently. These seeded families repeat underlying scenarios.

| Rung | Question | Native correct | Selected upstream baseline correct |
| --- | --- | ---: | ---: |
| 77 | Which states have equivalent observable futures? | 2,880 / 2,880 | 2,138 (instantaneous task only) |
| 78 | Which packing or noisy-channel constraint sets the dimension? | 2,880 / 2,880 | 1,244 (logarithmic dimension heuristic) |
| 79 | What survives sparse coding, projection or uncertainty-gated updating? | 2,880 / 2,880 | 1,775 (dense coding and ordinary gradient steps) |
| 80 | Which relay history or steering choice changes the outcome? | 2,880 / 2,880 | 1,711 (instantaneous relay reading) |
| 81 | Can one participant answer all four kinds in sequence? | 2,560 / 2,560 | 1,961 (dimension and hysteresis disabled or simplified) |

Gemini's full solver also answered 2,560/2,560 in the combined exercise. The original Python suite passed 254 tests. All 81 archived benchmark scores reproduced. The original rung-29 replay sealed and backed up 13 shards where its saved receipt says 12. The exported executive weights and blueprint matched their archived bytes.

## A lantern with memory

A simulated lantern has nine bistable relays and a single dial. Passing a relay's upper threshold switches it on, and passing its lower threshold switches it off. Between the two thresholds it retains its state. Each seed draws its own hidden brightness contributions. A PyTorch linear readout learns these contributions from 512 noisy calibration paths, given the correct threshold family. A second readout fits a cubic function of the final dial value on the same readings. Neither sees the held-out brightness values when fitting. A separate backwards search for each relay's last crossing computes the simulator's ground truth.

Each seed contributes 128 held-out pairs. Both members end at exactly the same dial setting, reached via different excursions. Each path is also tested after a common reset to minimum and a return to the same setting. The unit of error is normalized brightness. Evaluation uses the noiseless simulator output. Errors below are pooled over five seeds and 1,280 outcomes per condition.

| Condition | History-aware root mean squared error | Dial-only root mean squared error | Pairs with different actual brightness |
| --- | ---: | ---: | ---: |
| As left | 0.00173 | 0.27774 | 640 / 640 |
| After reset | 0.00185 | 0.29655 | 0 / 640 |

Even an oracle choosing the best common prediction for each held-out pair has error at least 0.24580 before reset. This follows by predicting the mean of the two true brightnesses for each pair. The reset removes that ambiguity. The dial-only readout still carries its calibration across mixed histories and therefore stays biased on reset-only data. These results test a known relay family. They do not establish that a model discovered the relay mechanism without prior structure.

In seed 7, pair 0 ends at 0.018936 on both paths. Going via −0.335598 gives brightness 0.121515. Going via +0.928623 gives 0.841515. Both return to 0.121515 after reset. The history reader predicts 0.119672 and 0.841841 before reset. The dial-only reader predicts 0.443401 for both.

## Which data came from this run?

The original implements SQLite trust, scratchpad and other runtime memory stores. Its v14 ZIP has zero members with a SQLite file header. Its four distribution JSON files are copied verbatim into the native database's `documents` table. The five new original arenas keep bounded ledgers in Python memory. A direct comparison of two shipped SQLite files is therefore unavailable for this version.

In a separate controlled comparison, we supplied the same 640 native trial pairs to both versions’ actual SQLite scratchpad writers. After closing and reopening the two temporary databases, all 640 keys and serialized JSON payloads matched byte for byte. Run `python3 compare_scratchpads.py` with the native dependencies to repeat this storage check. The lantern observations originated in NeuroMod2; the original writer received a copy as input.

The native `states` table contains 475 rows. Matching on seed and role, the full v13 ZIP supplies 450, all byte-identical. The other 25 are generated during v14. They contain 884,822 bytes of canonical JSON, with 25 distinct SHA-256 hashes and zero matches among the inherited hashes. The `state_provenance` table records the originating edition and kind of evidence for each key. The `documents` table separately stores reference exports and packaged defaults, including the seed-7 native default.

| New role (five seeds each) | What's inside |
| --- | --- |
| `patterns.calibration` | Simulated instrument contributions and 512 noisy training paths per seed |
| `patterns.lantern` | Two fitted readouts and their known relay thresholds |
| `patterns.trials` | 128 held-out pairs per seed, both interventions, input paths, actual outputs and predictions |
| `patterns.ledgers` | Bounded decisions recorded during the four original arenas and capstone |
| `patterns.combined` | Native phase counts paired with original solver and baseline scores |

The new data is reproducible with the same seeds and pinned runtime. The shared arena questions and comparison scores have a different origin from the synthetic lantern measurements.

## Offline and reproduction

From the extracted full ZIP, standard Python can run these commands:

```sh
python3 sqlite_audit.py
python3 sqlite_audit.py --previous /path/to/NeuroMod2-v13.0.0-full.zip
python3 lantern_replay.py --seed 7 --pair 0
```

The first command verifies every state digest against its bytes, the inherited hash inventory, and the four original source documents. The optional second command also checks the prior ZIP's digest and directly compares all inherited bytes. To query one recorded observation in a SQLite client:

```sql
SELECT json_extract(CAST(data AS TEXT), '$[0].high.as_left.brightness')
FROM states WHERE seed=7 AND role='patterns.trials';
```

With the native dependencies installed, run `python3 patterns_study.py --replay 7` to regenerate the observations and reload the fitted reader. From a checkout, `python study/neuromod2-v14/bench.py --states states.jsonl` trains all five seeds, and `python study/neuromod2-v14/freeze.py states.jsonl` rebuilds the full edition. The release used Python 3.12, CPU PyTorch 2.8.0 and NumPy 2.3.5. Run `sh study/neuromod2-v14/check.sh` for the cumulative checks.
