# NeuroMod2 v8.0.0 — Peace and the Strategist

What would count as a successful handoff if the outgoing steward had to leave? V8 tests whether the successor can do the work. In one seed-7 scenario, the steward handed over on turn 11 with stability 72.17, capability 87 and resources 90. The successor then completed ten autonomous turns and weathered three shocks. On the paired run the outgoing steward made the same decisions on the same turns. Returning the successor's resources to 18 at handover led to collapse on its first shock.

[Full offline edition](../../packages/NeuroMod2-v8.0.0-full.zip) · [Original v8](../../packages/NeuroMod-v8.0.0.zip) · [Native source](../../packages/NeuroMod2-v8.0.0.zip) · [Optional Colab kit](../../packages/NeuroMod2-v8.0.0-colab.zip)

## Five experiments

The native policies use the original simulator and scoring rules. Seeds 7, 19, 36, 42 and 99 select matched episodes. The following counts sum over all five. Each comparison starts from the same game conditions. Full numerical results and episode-level records ship in the ZIP. [Five-seed results](results.jsonl)

| Original rung | What the native study tests | What happened |
| --- | --- | --- |
| 47 · Peace | An action table learned from one-step observations versus continually holding position | Both policies survived 60/60 encounters. The adaptive policy reached the simulator’s peace condition 60 times in 5.5 turns on average. Holding position reached it zero times within 40 turns. |
| 48 · Rhythm | A 1, 2, 3, 5 phrase on the four pads, with scheduled partner cues taking priority | The variable and fixed policies honored all 600 cues. The variable policy escaped the game’s predictor on 1,149/1,800 open beats versus 109/1,800 for the fixed policy. Removing the cue rule left 171/600 commitments fulfilled. |
| 49 · Shared functions | Inspect an abstract nine-component field before choosing which part to change | The inspection policy restored 50/50 fields in 237 inspections with zero shared-component hits. Waiting restored 0/50. |
| 50 · Handoff | Vary resources at the exact release turn while preserving the preparation and handoff decisions | With their equipment, 60/60 successors completed the ten turns, surviving 180/180 shocks. With resources reset to 18, 0/60 completed and each collapsed at its first shock. A capability-only release policy also completed 0/60. |
| 51 · Combined exercise | Run both implementations and four single-policy substitutions on the same 80 episodes per condition | Gemini’s original scored 0.9549, the native suite 0.8933. Replacing only the native rhythm with fixed moves scored 0.8049, holding position 0.7927, waiting in the field 0.7919 and transferring only the title 0.7120. |

Rhythm accounted for the largest difference on the combined exercise (original 0.9772, native 0.7484). Their handoff phase scores were close (0.9960 and 0.9967). The simulator explicitly makes resources matter during a shock. The matched experiment isolates that rule and measures how the policies respond to it. It establishes a result for these games.

## What learns

For each seed the peace policy observes 1,000 one-step transitions and estimates the effect of the five allowed moves for the observed state. A seven-coefficient PyTorch logistic model learns release readiness from 640 labeled, independently initialized simulations per seed. The inputs are stability, capability and resources. The label records whether an immediate release survived all three shocks over ten autonomous turns. The handoff policy uses a probability threshold of 0.8 and requires a shadow trial. The rhythm and inspection policies follow explicit rules. The bounded phase memories retain selected observations from each simulation.

On five separate sets of 128 held-out starting states (640 total), 137 immediate releases actually succeeded. The release model classified 618 correctly. It recommended release too early once and delayed it unnecessarily 21 times. This measures classification of randomly initialized states separately from the 60 cases in which the steward prepared the team first.

## Use the downloaded edition

Unpack the entire full ZIP, enter its folder, and run these with standard Python and SQLite.

```sh
python3 play.py --seed 7 --handoff 0
python3 play.py --readiness 72 87 90
python3 play.py --readiness 72 87 18
python3 play.py --weights release --seed 19
```

Handoff indices 0 through 11 and all five seeds are available. The first command computes the two readiness estimates from the stored model and displays the observed outcomes. The next two estimate readiness for the numbers supplied. The populated database contains 230 inherited (seed, role) records and 50 new ones. Those include all five sets of weights, the peace action tables, calibration observations, held-out probes, logs, and phase memories. The manifest lists the contents with hashes. The original package is included intact.

For a full simulation replay, install the bundled source ZIP in a Python environment with CPU PyTorch, NumPy and SQLite FTS5, then run `python3 strategy_study.py --replay 7` from the unpacked directory. The replay starts from stored weights and uses temporary working memory. The notebook provides an optional rebuild.

## Reproduce from the repository

Recorded CPU environment was Python 3.12.14, PyTorch 2.8.0 and NumPy 2.3.5. From the repository root with the local project installed in that environment, run the following.

```sh
python study/neuromod2-v8/check_original.py
python study/neuromod2-v8/bench.py --states /tmp/neuromod-v8-states.jsonl
python study/neuromod2-v8/source_zip.py --check
python study/neuromod2-v8/freeze.py /tmp/neuromod-v8-states.jsonl
python study/neuromod2-v8/verify_states.py /tmp/neuromod-v8-states.jsonl
sh study/neuromod2-v8/check.sh
```

The original ZIP contains 92 files and has SHA-256 `bd839977f15ac57033b08943dbe4d68c4633fbacfabfebcfc551e2002064bea3`. All 179 original tests passed. A fresh original run reproduced all 51 ladder scores. On rung 29 the new run sealed and verified 13 shards and backups, compared with 12 in the archived run. The original executive weights and blueprint matched byte for byte. Pass the freshly exported directory to `check_original.py` to repeat the comparison.

Gemini (AI) authored the original. Codex (AI) authored the native policies, experiments and packaging.
