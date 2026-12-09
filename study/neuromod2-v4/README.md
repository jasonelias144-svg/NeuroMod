# NeuroMod2 v4.0.0 · One resident, four bodies

The full edition includes a populated SQLite model and a player. After extracting the ZIP, run `python3 play.py` in its directory. The player reads weights for the selected seed and produces eight joint targets alongside the earlier demonstrations. Use `python3 play.py --weights embodiment` to see the motor matrix, action-ranking weights and calibrated gait frequency. Standard Python with SQLite is sufficient for these commands.

With PyTorch and NumPy installed, install the enclosed native source ZIP and run `python3 mission.py --mission 1 --seed 7` from the full edition directory. This runs an actual four-world campaign from its stored model, using the enclosed original simulator ZIP. Append `--zero-prior` to run its matched control. The trial writes temporary resident memory and can run with the network disconnected.

## What the five new challenges test

| Original challenge | Native implementation | Measured across 20 held-out campaigns |
|---|---|---|
| 24. Quadruped | An eight-output PyTorch motor head uses phase, slip and pitch feedback. Cadence is selected on one separate nominal track per training seed. | 15/20 stayed upright and advanced at least 2.5 m within six simulated seconds. Five fell. |
| 25. Topology | Rank locally visible edges by scent, novelty and risk. Remember recent visits and failed edges. | Reached the goal in 11/20 graphs. |
| 26. Sphere | Learn routes from open doors. Read in the library and take the book token to the philosophy room. Match color, movement, audio and text to observed cues. | Completed 78/80 room objectives. Book sharing completed the philosophy objective in 19/20 campaigns. |
| 27. Manta | Remember a local sonar chart, revise changed echoes, choose among unexplored neighbors and probe nearby anomalies. | Found 84/165 hidden objects with carryover and 82/165 with the prior set to zero. |
| 28. Cross-body memory | Reopen the same SQLite resident at every boundary. Store the four recent visits. When enabled, mean observed adversity scales risk and gait amplitude. | All 20 paired campaigns reopened their visit records. The walking pass count was 15 in both conditions. Total walking distance was 65.85 m with carryover and 66.43 m with the prior disabled. |

The comparison uses five separately fitted checkpoints and four fixed campaign families per checkpoint. Both conditions receive the same simulator seeds, fitted weights, within-body working memory and sequence of bodies. The navigator is first and has no prior. Sphere routing uses the book and room map directly. The prior can affect the manta and quadruped. The two extra finds measure a small effect in these worlds. They leave open how well this signal transfers elsewhere.

The native motor and rank heads have 44 fitted scalar weights per seed. Training uses 96 synthetic joint lessons and 96 noisy move-utility labels per seed. The teaching gait, utility features, room goals, order of bodies and communication rules are supplied. Only cadence selection uses a training simulator. The learned weights, teaching examples, selected cadence, all three nominal gait trials and the four visit histories per seed ship in SQLite. Working maps use bounded recent entries with 16 or 48 slots. The simulation creates its own geometry, dynamics and events. This native implementation tests the five challenge topics independently of the original policy. It does not claim to reproduce the original manta's full motif or self-model learning.

## Archive and verification

The full ZIP contains the unmodified Gemini NeuroMod v4 ZIP and notices, the native source and tests, explicit SQLite states for all five seeds, a local mission runner and evidence from v1 through v4. The 110 inherited role/seed records retain their distributed v3 payloads. The 15 new records cover weights, lessons and visit histories. The original 69-file ZIP has SHA-256 `03b687c9a07a70dfa792e0f23df9c9f70a3ad21fed44ffdb5db4181291ab99cb`. Its own verification passed 133 tests and reproduced all 28 original benchmark rungs. The native results above use separate code and scoring.

From the v4 checkout with CPU PyTorch, NumPy, pytest and the native package installed, run:

```sh
sh study/neuromod2-v4/check.sh
```

To build v4 locally from the checked-in inputs:

```sh
python study/neuromod2-v4/source_zip.py
python study/neuromod2-v4/bench.py --states /tmp/v4-states.jsonl > /tmp/v4-results.jsonl
cmp /tmp/v4-results.jsonl study/neuromod2-v4/results.jsonl
python study/neuromod2-v4/freeze.py /tmp/v4-states.jsonl
```

The recorded runtime used Python 3.12, PyTorch 2.8.0+cpu and NumPy 2.3.5. The lightweight Colab kit contains the native source ZIP and notebook. Colab is optional.
