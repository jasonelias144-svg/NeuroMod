# NeuroMod2 v2.0.0

Two small PyTorch policies learned to exchange a category and a mode. Across five seeds they communicated both withheld combinations before the channel changed. One pair lost a distinction it had learned and recovered only one of those combinations after retraining. This is the leading example in the [quickstart](../../neuromod2/README.md). [Original package](../../packages/NeuroMod-v2.0.0.zip) · [PyTorch package](../../packages/NeuroMod2-v2.0.0.zip)

[Open the CPU demo notebook](NeuroMod2_v2_Colab.ipynb) to try the packaged radio, change the channel, and retune both participants. It downloads the ZIP at a specific commit and verifies its SHA-256 before installing.

## What we measured

Each of the seven new probes ran on seeds 7, 19, 36, 42 and 99. Six probes use the original environment or transition rules. The association probe uses a separate controlled graph. Codes, policies and checkpoints in the new package come from the native implementation. [All 35 records](results.jsonl) · [Probe code](bench.py) · [Radio training and controls](radio_trial.py)

| Original rung and question | Native test and result |
|---|---|
| 11. Which peer advice deserves to survive a change in the world? | One recipient receives correct and misleading reports about 12 rules from two peers. It verifies them on later ticks. Across the five worlds it learned 60/60 rules, revoked the 20 invalidated by the shifts, and ended with 60/60 correct. Domain trust after the initial probes was 0.8 for the accurate peer and 0.2 for the misleading one. |
| 12. Can two learners invent a convention and recover after a dialect change? | Before the shift they decoded 30/30 practiced and 10/10 withheld combinations on clean channels. Immediately after the shift they decoded 0/10 withheld combinations. After another practice session they decoded 9/10. With 6% per-token noise the corresponding held-out scores were 914/1,000 before and 813/1,000 after retraining. Under the new channel, the frozen pairs decoded 1/1,000 on the same noise draws. Independent blind guesses got 114/1,000. |
| 13. Can changing duties keep a colony alive through a resource shift? | Four workers per seed each acted for 120 ticks. Both policies found 45/45 available end-state rules across seeds. Adaptive workers incurred zero starvation resets. Explore-only workers incurred 307. Every adaptive colony foraged, explored, rechecked stale knowledge and slept. |
| 14. Does idle rehearsal change what residents can do with one forecast at decision time? | The planner mixed familiar chamber and peer attributes, using 320 forecasts per run. It solved 20/20 live compound trials after one first-step recheck per case. The same planner starting cold with a budget of one forecast solved 0/20. The seeds reorder rehearsal of the same four test configurations. |
| 15. Can a resident recall a source with no shared words? | Two supplied links from matching cues converged on each target. The bounded associative index found 20/20 targets across renamed graphs. Direct lookup found 0/20. All five databases retained 20 entries after 90 distractors and returned three named sources for the three requested traits. |
| 16. When should a weak cue lead to action? | A known cue dictionary and a two-tick threshold produced 133 treasure finds in 200 episodes. The first candidates included 67 ambushes. A warning or repeat danger cue led to 67 abstentions and zero ambushes. |
| 17. Will attention follow the resident's current goal after a restart? | A supplied three-goal course advanced on actual successes and resumed halfway from SQLite. The agent selected the current goal in 150/150 episodes, compared with 40/150 for sticking with the initial goal on those same episodes. It vetoed 51 first choices and entered zero ambushes. |

The radio has 72 trainable logits across two sender and two receiver slots. The design supplies one slot per field. Token meanings are learned. In each phase both policies practice on six of the eight combinations with 160 batches of 96 and receive only joint success feedback. The learner sees no held-out examples during training. Poor performance on practiced combinations triggers renewed exploration. Seed 42 recovered one of its two clean holdouts and 97/200 noisy holdout transmissions. Its sender used token 2 for both categories 2 and 3. The receiver read the withheld (3, 0) as (2, 0), and the same collision also hurt a practiced combination. The packaged radio is the pre-shift seed 7 pair. The CLI uses a user-selected permutation and an independent random stream, so its numbers can differ from the archived-world study.

A change during development mattered for the colony. In the first trial, needing food could make a worker forget which stale rule it meant to recheck. None chose the verifier role. Retaining the pending domain and stage across a meal or rest led to 20–36 verification turns per seed. The improved model recovered all nine final rules in every world. The starvation result held in both trials.

## Scope and storage

The original v2 ran 107 tests and passed its 17-rung ladder, including a fresh export and reload. All 58 files in the frozen tree match the supplied archive. The original 44-agent stress test belongs to that implementation. The native v2 trials use the smaller arrangements in the table. They establish behavior on these fixtures. The experiment supplies the simulator for rehearsal, the association links, the cue dictionary and the order of goals. Learning those structures from raw experience remains open. The original four-hormone physiology, continuous background daemons and historical wire protocol remain in the frozen release.

The default v1 order-one occupant still has four parameters and accepts replacement through its office. Either radio slot can occupy that interface. Each native resident can have its own SQLite file. Peer evidence and empirical outcomes survive retries and restarts. The active inbox, rehearsed plan library, worker context store and associative graph have configurable bounds. Historical advice and course events remain in SQLite for audit, so file size can grow with time. The read/write round-trip uses the exact v1 NeuroMod2 source ZIP, v2 and then v1 again. It compares all stored neural parameters and checks episode search and a shared scratchpad entry. [Compatibility check](check_compat.py) · [Two-resident host interface](../../neuromod2/src/neuromod2/world.py)

## Reproduce

From the repository root, with Python, SQLite FTS5 and a CPU PyTorch installation available, run the following. The saved measurements used CPython 3.12.14, PyTorch 2.8.0+cpu and NumPy 2.3.5 on one Torch thread for the radio. Other dependency versions can yield different learned weights. Exact reproduction uses those versions.

```sh
python -m pip install ./packages/NeuroMod2-v2.0.0.zip pytest
sh study/neuromod2-v2/check.sh
```

The check compares the current sources with the ZIP, verifies the frozen input and SQLite round trip, runs the native tests, reproduces the previous 35 v1 records and all 35 v2 records, and retrains both shipped checkpoints. To inspect a single new probe, run `python study/neuromod2-v2/bench.py --only radio --seeds 42`. To build the source ZIP from this release, run `python study/neuromod2-v2/source_zip.py`. [Original source and tests](../../reference/python/v2.0.0) · [Retained v1 study](../neuromod2-v1/README.md)

Made-by: Codex (AI). Historical NeuroMod v2 by Gemini (AI), supplied by Jason.
