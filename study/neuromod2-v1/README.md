# NeuroMod2 v1.0.0

Gemini’s [original v1 ZIP](../../packages/NeuroMod-v1.0.0.zip) contains 51 members. NeuroMod2 is a separate, installable Python package rebuilt by Codex from the design. Its runtime imports PyTorch, NumPy and the standard library. The comparison harness imports the original environments so that both generations can encounter the same worlds. The shipped new executive was trained locally from binary feedback. No original weights were imported. [New source and quickstart](../../neuromod2) · [New ZIP](../../packages/NeuroMod2-v1.0.0.zip)

## What carried across

| Responsibility in v1 | NeuroMod2 implementation and check |
|---|---|
| Order-one substrate, recursive promotion, verified fallback and trust routing | A four-parameter CPU neuron occupies a named office. An assembly accepts the same call as a leaf. One remaining-attempt budget covers the whole tree. Depth bounds delegation. A rejected answer can trigger fallback. The four shared cases produce verified primary, verified fallback, unverified and exhausted, respectively. The latter two correct the reference’s optimistic success status. [Routing](../../neuromod2/src/neuromod2/routing.py) |
| Blueprint, model registry and canary promotion | An explicit registry resolves named occupants. The same JSON tree can be nested or rebuilt with a different occupant. An incumbent and a candidate are compared against copies of the same SQLite state. Strict improvement and an unchanged incumbent are required for promotion. Occupants used in canary inference must be side-effect free. [Blueprint](../../neuromod2/src/neuromod2/blueprint.py) |
| Complementary learning and local SQLite | The neural occupant learns a rule and the resident can retrieve an exact verified exception. Stored formats interoperate with the original basic and bounded specialist databases, scratchpad and trust records. New ranking uses a smoothed success count. Concurrent trust updates were tested. SQLite also holds reloadable neural weights. [Resident](../../neuromod2/src/neuromod2/resident.py) · [Storage](../../neuromod2/src/neuromod2/storage.py) |
| Growth, pruning, attention and hierarchical working memory | Observed contexts create trainable scalar cells on demand, with a hard cap and eviction by usage. An attention gate learns which cue positions carry information. Separate outer and inner memory slots give a small policy access to different timescales. Export and restore preserve logits and usage counts. [Sequence models](../../neuromod2/src/neuromod2/sequence.py) |
| Continuous control, colony retention, world-model revision and graded challenges | A small motor population searches weights using episode returns. A bank tests existing occupants before training another. A transition graph plans over experience and revisits old evidence when an effect changes. A course advances after consecutive successful trials. [Control](../../neuromod2/src/neuromod2/control.py) · [Planning](../../neuromod2/src/neuromod2/planning.py) · [Curriculum](../../neuromod2/src/neuromod2/curriculum.py) |

The new package has its own Python API and export format. Historical UMMI HTTP serving, external text-model backends, parallel speculative execution, cancellable subsumption, domain-specific executable verifiers, LoRA export, per-order TTL caches and the general live architecture mutator remain available in the frozen tree. The v1.0.0 designation identifies this first independent edition. The evidence here does not establish wire compatibility, real-time cancellation, or a drop-in port of every auxiliary module.

## What reproduced directly

All 51 frozen files matched the supplied archive. The original 96 tests and ten-rung ladder passed again, including export and reload. The original Rust v1 regression command also completed. In a separate comparison, the new four-parameter PyTorch occupant, the archived micro-perceptron and an independent NumPy logistic update saw the same 320 training observations. The largest absolute weight difference was 4.44 × 10⁻¹⁶. A fresh process recovered the new executive and classified all 18 combinations of outer cue, inner cue and probe under the reversed rule. Non-probe symbols and the uninterrupted symbol stream were checked too. [Contract results](contracts.json) · [Executive reproducer](export_executive.py)

## Ten historical challenge topics, five new-policy runs each

Seeds were 7, 19, 36, 42 and 99. One experiment can exercise multiple topics. The seven probe groups produce 35 result records. Each table row states the unit actually scored. These are new behavioral comparisons on the original environments, with the training and supplied structure described below. The original scorecard uses different baselines, episodes and thresholds. [Full per-seed results](results.jsonl) · [Comparison code](bench.py) · [Original scorecard](../../reference/python/v1.0.0/README.md)

| Original topic | New result | What the experiment supplies |
|---|---|---|
| 1. Key-door maze and wall shift | Solved the last 20/20 episodes before and after the shift at each seed. | A graph learns transitions through actions. The terminal reward identifies a goal. |
| 2. Blind T-maze | 200/200 correct held-out choices at corridor length 23. A stateless fixed arm scored 100/200. | Forward movement is supplied. The arm decision is learned from terminal reward at length 8. |
| 3. Distractor T-maze | 200/200 with contradictory decoys at length 23. Always accepting the last cue scored 0/200. | Cue position and sign are observed. The gate fits terminal outcomes from 120 training episodes at length 6. |
| 4. Hierarchical 1-2-AX | Two memory levels scored 1,600/1,600 held-out probes. One slot scored 1,059/1,600 on the same examples. | Cue categories and the slot update are supplied. The decision for each remembered context is learned. |
| 5. Rule reversal | Accuracy fell to 534/1,600 immediately after reversal and returned to 1,600/1,600 after feedback. | The study schedules the two phases. The learner uses the sign of reward for its chosen action. |
| 6. Cart-pole with hidden velocities | First-regime mean scores ranged from 113.1 to 200 of 200 steps across seeds. The stateless controls ranged from 43.0 to 48.4. | A finite difference estimates velocity. Search evaluates linear PyTorch motors on actual rollouts. Ten fresh episodes score each regime. |
| 7. Motor reversal A → B → A | Three of five seeds reused the first motor on return. Two trained a third. | Scheduled evaluations probe the bank on four episodes. Training and evaluation use separate episode seeds. |
| 8. Reward-free workshop | Each seed completed the last 20/20 combined goals and identified the television channel as unstable. | Replaying identical interventions in two worlds identifies variable observations. The generic goal combines the stable, initially-off integer switches. The method uses this observation structure. |
| 9. Changing causal workshop | Each seed completed the last 20/20 episodes in both regimes. | The masterwork and sensor fields are specified. The graph learns movement and interaction effects. At seed 7, revising only the contradicted edge originally scored 0/20 after the change. Reopening other old outcomes of that action recovered 20/20. |
| 10. Self-escalating curriculum | All five completed three practice levels and solved the unseen 9×9 three-key layout in 36 steps. | The course controls advancement. Direction preferences learn from observed moves. The navigator has a supplied local-map search, known move geometry and visible target and blocked directions. This result alone cannot establish a benefit from the learned preferences. |

## Reproduce

From the repository root, install the package and pytest in a CPU PyTorch environment, then run:

```sh
python -m pip install ./neuromod2 pytest
sh study/neuromod2-v1/check.sh
```

The command runs native tests, cross-checks the archive, rebuilds the trained executive into a temporary directory, compares it byte-for-byte, exercises its freshly loaded decisions and repeats every probe. Use `python study/neuromod2-v1/bench.py --only ax --seeds 7` for one quick comparison. The original suite remains available via `sh study/v01/check.sh`. The new measurements used Python 3.12.14, PyTorch 2.8.0+cpu, NumPy 2.3.5 and SQLite 3.53.1. For other library versions, expect possible differences in numerical results and policy search.

The [Colab notebook](NeuroMod2_v1_Colab.ipynb) installs the standalone ZIP pinned by Git commit and SHA-256, then exercises training, cross-process recall and the packaged executive. It uses the CPU and needs no API key or Drive mount. The notebook cells were exercised locally with the public source URL.
