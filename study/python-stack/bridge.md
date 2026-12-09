# What a resident could see from the Cedar Bridge detour

A resident learned a cue that predicts whether a shortcut is passable. Cedar normally followed the rule, then closed and later reopened while the cue stayed the same. We ran the trial inside the local [Open Worlds grid kernel](https://github.com/jasonelias144-svg/open-worlds/blob/604add8678f38c50e8351646e0bc9235e1c271fc/world/core.py). Each trip used its standard resident observation and movement interface. The synthetic test world and its residents ran locally.

## One walk that explains the result

Here is the short trial with trained weights and SQLite, seed 7. All five seeds produced this Cedar sequence. A tick is one turn in the movement simulation.

| Visit | Remembered at the fork | First choice | What the resident observed on the way | Ticks home |
| --- | --- | --- | --- | ---: |
| First visit | No episode | Shortcut | Crossed the open bridge | 4 |
| Unexpected closure | Open | Shortcut | Crossing blocked, then took the detour | 7 |
| Return after process restart | Closed | Detour | Saw the closed bridge from the detour | 6 |
| First visit after reopening | Closed | Detour | Saw the empty crossing from the detour | 6 |
| Following visit | Open | Shortcut | Crossed successfully | 4 |
| Return after another restart | Open | Shortcut | Crossed successfully | 4 |

The fork is at (0,1), the bridge is at (2,1), and the house is at (4,1). From the fork, the gate falls outside the kernel's one-cell view radius. At (2,0) on the detour the resident can see it directly. The comparison resident who recorded only their own crossing attempts still chose the detour on the last visit in all five seeds. Both residents had the same view and a persisted record of the original closure. The difference was which observations they wrote into memory. [Cedar turn receipts](bridge-results/short/cedar.tsv)

## Two closure durations

Each seed included 32 new junctions in addition to repeated Cedar visits. The short world had two Cedar visits during the closure, including the first discovery. The long world had five. Three additional visits while closed were the only change. Counts below sum across the same five seeds in each trial. Crossing delays and detours are included.

| Resident configuration | Best first route at new junctions per trial | Short trial ticks / blocked attempts | Long trial ticks / blocked attempts |
| --- | ---: | ---: | ---: |
| Fresh neuron, empty memory each visit | 80/160 | 1,030 / 90 | 1,135 / 105 |
| Trained neuron only | 160/160 | 950 / 10 | 1,055 / 25 |
| SQLite only | 80/160 | 1,035 / 85 | 1,125 / 85 |
| Trained neuron + SQLite | 160/160 | 955 / 5 | 1,045 / 5 |
| Trained neuron + SQLite, record attempted crossings only | 160/160 | 975 / 5 | 1,065 / 5 |

All 950 short-trial walks and 1,025 long-trial walks reached home. Each arm made 190 and 205 trips respectively. With the short closure the combined resident saved five collisions relative to the trained neuron alone but spent five extra ticks traveling. With the longer closure the combined resident saved twenty collisions and ten ticks. Each known closure saved one tick on a later trip. Trusting the old closure once after reopening cost two ticks. This tradeoff follows from the distances and visibility of this particular map. [Short-trial totals](bridge-results/short/summary.json) · [Long-trial totals](bridge-results/long/summary.json)

## What was learned, and what we supplied

- The four-parameter PyTorch neuron learned from 64 labeled numerical examples per seed using the [earlier study's update and seed protocol](README.md). Held-out cues and the Cedar cue came from separate NumPy random streams. The weights stayed fixed during walks. The fresh neuron’s zero logit sends them toward the shortcut. The ordinary test set is balanced.
- At each fork the resident used their latest verified SQLite episode for that exact site when one existed, otherwise the neuron's output. The archived specialist's episode writer stores each new observation. The study reads by exact site and latest row ID because a passage's relevance to a specific bridge depends on **where and when** it was observed. Each arm and seed has its own database.
- We supplied the wayfinding, the priority given to local experience, the observation point, and the ability to recognize an occupied crossing. The resident learned the sign rule and acquired each local bridge fact through the participant interface. The bridge state and the closure schedule were absent from the sign. The experiment measures how these two forms of information influence an action. It leaves open how a resident might learn when to investigate or how much to trust an older observation.
- The world restarts from the fork on each walk. The training/first-closure phase, the return/reopening phase, and the final return run in three separate processes. We retain full kernel logs plus the signs, prior facts, observations and chosen routes. Replay checks the kernel chains, arrival/cost against moves, the previous episode across processes, and the observer's recorded position and bridge occupancy. Re-running a trial also executes the model and the kernel again.

## Reproduce or inspect

Use the Python/NumPy/PyTorch/SQLite environment described in the [framework study](README.md). Clone the public Open Worlds repository alongside NeuroMod and check out commit `604add8678f38c50e8351646e0bc9235e1c271fc`. The runner verifies the kernel file digest. From the NeuroMod root:

```sh
python study/python-stack/bridge.py --open-worlds ../open-worlds --out /tmp/bridge-short
python study/python-stack/bridge.py --open-worlds ../open-worlds --out /tmp/bridge-long --extra-closed 3
python study/python-stack/bridge.py --open-worlds ../open-worlds --replay study/python-stack/bridge-results/short
python study/python-stack/bridge.py --open-worlds ../open-worlds --replay study/python-stack/bridge-results/long --extra-closed 3
```

Choose fresh output directories for new runs. Each contains a compressed JSONL row per walk, a readable Cedar trace and a summary. A next experiment could vary the cost of inspecting the bridge and let the resident choose whether to look. That would measure a new ability beyond remembering what happened.
