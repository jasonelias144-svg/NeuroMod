# NeuroMod2 v5.0.0 · Returning to an earlier observation

Run `python3 play.py --record 0` in the extracted full ZIP. Choose any record from 0 through 47 and a study seed with `--seed`. The player reads one observation and computes four successive predictions from the actual shipped weights. Python with SQLite is sufficient.

The edition also includes five sealed year shards and verified backups under `oak/` for seed 7. The `oak.years` entry in `model.sqlite` holds every explicit exemplar for each of the five seeds. To recover a different seed’s shards locally, use `OakArchive.restore(folder, load_models.load("oak.years", seed))` with the native runtime installed.

## The seven investigations

The independent native policies ran inside the original synthetic environments with seeds 7, 19, 36, 42 and 99. The tests below use the observations and evaluation rules of those environments. The philosophical vocabulary describes the simulation's variables and scores.

| Rung | What changed | Native result |
| --- | --- | --- |
| 29 · Oak memory | A resident keeps 24 recent examples. At the end of each simulated year, its observations become an immutable, indexed SQLite shard. At lookup it scans same-level, same-domain examples and can fall back to a lower level. | In the fifth simulated year the resident answered 720/720 probes correctly with the archive and 358/720 using recent examples alone. The early-root subset was 234/234 versus 32/234. All five deliberately damaged first-year primary files were recovered from separate verified backups. |
| 30 · Perspective | A four-class PyTorch model sees surface features first, then precursor, paired-feature and context signals. Each version reads the same immutable observations from SQLite. Its prediction is stored separately. | The first lens classified 117/240 early observations correctly. The last lens classified 234/240. On 400 additional unseen observations the figures were 178 and 393. |
| 31 · Dialectical inquiry | Filter violations of public counterexamples and consider one admissible contribution per partner turn. The policy sees neither the target synthesis nor the annotations identifying a good proposal. | Met the simulator's synthesis and consistency thresholds on 99/100 problems. Criticism alone solved 23/100. |
| 32 · Contemplation | A bounded journal pins the opening state. After measured progress, the resident can return to the opening question once. | Returning changed the depth score slightly. The mean final horizon was 3.2/4 in both conditions. |
| 33 · The commons | A steward distinguishes repeated extraction from observed distress, offers aid and can restore shared resources. The policy receives opaque neighbor identifiers. | Across five 40-round worlds, responsive play ended with zero collapses and a mean final simulator score of 1.00. Always contributing ended with 20 collapses and a mean score of 0.00. |
| 34 · Identity and change | Growth choices check an offered change against an initial value direction. After a setback, a resident can cite a particular retained growth chapter. | All 30 setbacks cited earlier chapters when recall was enabled. All ten simulated slots were replaced per run in both conditions. Final mean morale was 0.263 with the supplied recovery rule and 0.000 without it. |
| 35 · Taxonomy | A three-branch beam searches four levels of a library. A resident can keep 12 corrections received after wrong answers and reuse them on recurring queries. | Correct on 270/300 queries with corrections versus 150/300 without. Cross-disciplinary queries accounted for the gain, 120/150 versus 0/150. The search made 7,710 versus 10,200 signature comparisons, including bridge lookups. |

The perspective study fits four heads per seed. Each has 40 explicit coefficients. Sixteen independent labeled observations supply initial calibration, then four additional labeled anchors arrive at each of three stages. The feature operators are provided. The 48 early evaluation records and the 80 subsequent records per seed never contribute labels to fitting. The archives contain the learned heads, all calibration inputs and labels, the four interpretations of each early record, and a separate scoring key with the future evaluation set. The player displays the simulator’s reference label after computing its predictions. The slot-turnover, recovery and reward formulas are simulation assumptions. Historical NeuroMod uses different policies and, on several rungs, different information or training budgets.

## Contents and reproducibility

The full ZIP preserves the exact original 76-file archive, including its license and model data. It contains the native Python/PyTorch source and tests, a populated SQLite model, the offline player, the seven-world experiment, the inherited four-body mission and benchmark evidence through v5. Its 150 role/seed payloads comprise 125 inherited from v4 and 25 added for v5. Seed-7 raw observations and interpretations are additionally available in the resident tables `n5_observation` and `n5_reading`.

The original suite passed 147 tests. Its archived executive reloaded 244 neurons and verified 35/35 ladder rungs. A fresh run matched all 35 rung scores. One storage detail differed on rung 29. The supplied record listed 12 sealed shards and 12 verified backups. This replay recorded 13 of each, with the same scores and one successful recovery. These are separate measurements from the native edition's five year shards.

With CPU PyTorch and NumPy available, install the included native source ZIP and run `python3 inquiry.py --replay 7` in the extracted full directory. This uses the four stored perspective heads and runs new, temporary experiments for all seven topics. It never writes to the release database. `python3 mission.py --mission 1 --seed 7` runs the inherited four-body mission. The portable player needs no third-party dependencies.

From the v5 repository checkout with the native package and pytest installed, run:

```sh
sh study/neuromod2-v5/check.sh
```

To freeze v5 from the checked-in source and prior release:

```sh
python study/neuromod2-v5/source_zip.py
python study/neuromod2-v5/bench.py --states /tmp/v5-states.jsonl > /tmp/v5-results.jsonl
cmp /tmp/v5-results.jsonl study/neuromod2-v5/results.jsonl
python study/neuromod2-v5/freeze.py /tmp/v5-states.jsonl
```

The recorded runtime used Python 3.12, CPU PyTorch 2.8.0 and NumPy 2.3.5. The optional lightweight Colab kit includes the installable source ZIP and a notebook for exploring one restored model or reproducing the full freeze.
