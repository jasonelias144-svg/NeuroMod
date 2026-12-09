# NeuroMod2 v3.0.0

**For a ready-to-use model, download the full ZIP.** Unzip it, open its directory and run `python3 play.py`. The default demonstration reads a pretrained sign learner, executive, radio and auditory classifier directly from the supplied SQLite database. It works with standard Python and SQLite, with the network disconnected. [Download the full v3 model](../../packages/NeuroMod2-v3.0.0-full.zip)

| Edition | What you can do with it |
|---|---|
| [Full offline model](../../packages/NeuroMod2-v3.0.0-full.zip) | Inspect the weights directly, run the portable demonstration, restore individual PyTorch models for research, and copy a prepopulated resident database. Includes native sources, the complete original release and benchmark records. |
| [Lightweight Colab kit](../../packages/NeuroMod2-v3.0.0-colab.zip) | The notebook and installable native source ZIP. Try a detunable instrument or use the optional release-builder cell to regenerate the full packages. [Notebook](NeuroMod2_v3_Colab.ipynb) |
| [Standalone native source ZIP](../../packages/NeuroMod2-v3.0.0.zip) | Install the Python package locally. Includes the trained executive, radio and sensor bank as JSON resources. |
| [Original NeuroMod v3](../../packages/NeuroMod-v3.0.0.zip) | All 64 supplied files. Its explicit historical executive weights are also in the full edition's database. |

## Inspect a full model

```sh
python3 play.py --list
python3 play.py --weights sign
python3 play.py --weights radio.before --seed 42
python3 play.py --original
```

The SQLite `states` table holds native JSON payloads with one SHA-256 per role and seed. The `documents` table preserves the original executive, blueprint, model and scorecard and each shipped native checkpoint as exact bytes. The `manifest.json` file identifies the contents. Examples and reproducible controls have explicit labels, including the unadapted and adapted radio. The native resident tables include a ready-to-use seed-7 sign checkpoint, radio and verified motor settings.

The earlier native ZIPs already shipped the trained executive in v1 and also the radio in v2. The sign demo previously created its weights at first run. The full packages now also freeze the sign learner, attention specialists and balance motor banks, with synthetic calibration material and five seeded study snapshots. The extra states were reconstructed using the study procedures. They represent new reproducible freezes of the earlier designs. Private resident databases are outside these editions. [Full v1 download](../../packages/NeuroMod2-v1.0.0-full.zip) · [Full v2 download](../../packages/NeuroMod2-v2.0.0-full.zip)

## Six challenges in v3

The native experiments use small controlled worlds on seeds 7, 19, 36, 42 and 99. The original input archive independently passed 114 tests and all 23 original ladder rungs. The native scores below use their own protocols. [Frozen original](../../reference/python/v3.0.0) · [Native probe code](bench.py) · [30 per-seed records](results.jsonl)

| Challenge | Measured result |
|---|---|
| 18. Recognize one event across five senses | The PyTorch classifier recognized 800/800 clean samples from five archived generators. Given one intact and two randomly jammed channels, confidence-weighted voting recognized 733/800 events. Listening only to the first shuffled channel recognized 377/800. |
| 19. Create an artifact that a second observer recognizes | Residents translated a source event into a different output modality. On clean actuators, the independently trained observer recognized 65/100 checked attempts. After the five actuators changed, rechecking and searching reached 59/100. Reusing the old settings reached 17/100. Six changed-channel attempts exhausted the budget. Internal acceptance could disagree with the external observer. |
| 20. Choose what to practice | Each scheduler completed five sensing/creation frontiers and two dependent exercises. All five runs set aside a deliberately uninformative source. The order of dependencies, the mastery threshold and the four-command instrument are supplied. The policy chooses the next available exercise from observed progress. |
| 21. Revise poetry against an explicit form | Under the original meter, rhyme, acrostic, theme and novelty checks, 0/25 first drafts passed and 25/25 revisions passed. Allowing verbs at line endings gave the fire quatrain the second rhyme family it needed. The score measures formal constraints. The supplied lexicon and critic make no judgment about literary quality. |
| 22. Explore freely and retain verified designs | Each run visited the 294 combinations of the original parts catalogue. The independent judge accepted designs for four primary briefs and two side briefs. The desk abstained on the impossible primary brief every time. Seeds change search order over the same catalogue. |
| 23. Use memory as an action | The planner completed both sequential goals in the original world after two disruptions. Removing the content of its memory review left it at zero goals. The five seeds replay the same world layout and disruptions. The world supplies a goal-specific set of alternative operators when memory is consulted. |

The instrument notebook exposes a particularly narrow version of the feedback loop. A command of 6 originally produces the resource tone. After a shift of three bins the resident hears an anomaly. It finds command 3 by listening to the emitted waves and stores that command for its next visit. In the broader test, internal recognition was less reliable than this clean example.

## Reproduce

Install the native source ZIP with PyTorch, NumPy and SQLite FTS5 available, and install pytest for the test suite. The recorded CPU environment used CPython 3.12.14, PyTorch 2.8.0+cpu, and NumPy 2.3.5. The offline player needs none of these third-party packages.

```sh
python -m pip install ./packages/NeuroMod2-v3.0.0.zip pytest
sh study/neuromod2-v3/check.sh
```

Maintainers can rebuild the populated SQLite archives locally. The freeze step takes place before distribution.

```sh
python study/releases/freeze_samples.py > /tmp/neuromod-release-samples.jsonl
python study/releases/full.py /tmp/neuromod-release-samples.jsonl
python study/releases/check_full.py
```

Made-by: Codex (AI). Historical NeuroMod v3 by Gemini (AI), supplied by Jason.
