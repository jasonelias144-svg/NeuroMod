# NeuroMod v4.0.0

The v4 question is what a resident can carry from one kind of body into another. Its four simulated worlds require different actions. A quadruped issues joint commands, a navigator chooses edges, a sphere rolls between rooms and communicates, and a manta explores an ocean grid. V4 introduces all four and then connects them in a campaign.

## Preserved release

[Original ZIP](../../packages/NeuroMod-v4.0.0.zip) · [Frozen historical Python](../../reference/python/v4.0.0) · [Archived benchmark](../../reference/python/v4.0.0/dist/NeuroMod-O3-v4.0.0/benchmarks.json)

The ZIP contains 69 files and is 354,793 bytes. SHA-256 is `03b687c9a07a70dfa792e0f23df9c9f70a3ad21fed44ffdb5db4181291ab99cb`. Every member matches its expanded file. On December 7, 2026 the Python suite passed 133 tests. The artifact verifier checked four files and loaded the 244-neuron executive. A fresh 28-rung run reproduced every rung record, the blueprint and the executive weights. The five-seed measurements in the release notes and the default single-seed ladder are distinct.

## What did the original memory signal contribute?

We ran the original four-stage campaign twice for each of four itineraries and five training seeds. Each pair used the same trained specialists, the same evaluation seed and a separate memory instance. In one arm controllers saw the ordinary hostility estimate from preceding stages. In the other arm they saw the fresh-mission value, 0.35. Both arms continued to record outcomes, tokens, clarity and adversity normally. In the release only the sphere and manta consult the carried hostility estimate when selecting their controller settings.

The live prior crossed its adjustment threshold at 14 of the 40 eligible stage entries. Both arms averaged **82.76%**, with **the same score on each of the 80 paired stages**. This isolates that one input under these conditions. Intermediate trajectories and signals may still differ. The release's comparison against the amnesic baseline also changes the controllers, so its overall advantage cannot be attributed to memory alone. [Paired results](paired-prior.tsv) · [Controlled experiment](compare_prior.py)

## Independent Rust reconstruction

The dependency-free crate advances to 0.4.0. One order-1 office takes four types of observation. Its native occupant has a small, fixed-capacity memory and uses no external model weights. The observation type selects the body. A completed stage supplies an adversity measurement, which the occupant can use to reduce its stride or place greater weight on avoiding recent revisits. Body-local coordinates expire across a portal. The last four episode summaries stay available across portals in the same process. Exiting the worker clears them.

The compiled Rust worker took the decisions in the four original Python simulators. The adapter converted local observations and commands, including the room's visual pattern, musical key and text payload. The Python worlds determined movement, discoveries, objective completion, falls and distances. We started a fresh worker per campaign and kept it running through its four bodies. Five seeds and four itineraries yielded the results below. [Per-campaign receipts](native.tsv) · [Replay](replay.py) · [Rust implementation](../../rust/src/v4.rs)

| Rung | Rust behavior | Measured scope |
| --- | --- | --- |
| 24. Quadruped | Coordinates eight simulated joints with a diagonal gait. Slip alters stride and pitch feedback adjusts front and rear knee targets. Calibrating cadence and hip center on the nominal simulator selected 3 Hz and 0.5 radians from 16 pairs. | Walked at least 2.5 m without falling on 15/20 campaign tracks. All five failures were on the heavy uphill track. The calibration trial covered 7.60 m in six simulated seconds. All measurements are in simulation. [Calibration](calibration.tsv) |
| 25. Graph navigator | Chooses from visible exits, remembers recent locations and discourages recent edges after a distress signal. | Reached the goal in 8/20 graphs. The release's trained navigation policy, retreat strategy and larger benchmark are more extensive. |
| 26. Stained-glass sphere | Uses public room and lane observations, mirrors received visual cues, and selects reading, discussion, sharing or composition responses. | Completed 79/80 room objectives. In 20/20 campaigns the original philosophy room credited an action sharing the designated library token. This is a programmed task with observable item transfer. |
| 27. Manta worldview | Revises a 48-entry local sonar chart, probes nearby anomalies and explores accessible neighboring cells. A strong new reading can reopen a previously inspected site. | Found 106/165 hidden items. The archived Python manta additionally infers relational motifs, merges clusters and estimates its own drift. |
| 28. Portal continuity | The same resident acts in all four bodies. A Rust regression compares the next body's first stride after an adverse episode with its stride from a fresh start. | The carryover can change a motor command. Its effect on Rust campaign success is open. The paired 82.76% finding above concerns the original Python system. |

The crate passed 30 Rust tests, including six v4 cases. The first Rust replay had two conspicuous failures worth retaining in the history. With only cue and revisit scoring the graph navigator reached 4/20 goals. Adding recent-edge feedback took it to 8/20 on the same development cases. The first gait stayed upright but missed the walking criterion on all 20 tracks. Searching the separate nominal track improved the campaign walking result to 15/20. These campaign seeds were used during development, so they are useful regression fixtures. A fresh evaluation would be needed to estimate generalization.

## SQLite and restart behavior

The archived Python releases v1 through v4 contain the same SQLite memory schema definitions. The [reference CLI](../../reference/python/v4.0.0/fractal_cli.py) opens a shared scratchpad with a full-text episode index, a routing-trust database, and a bounded episode database per specialist. The bounded stores in the CLI retain up to 200 episodes per specialist. The [module memory](../../reference/python/v4.0.0/cls_module_memory.py) and [bounded module memory](../../reference/python/v4.0.0/bounded_memory.py) use different layouts for their episode tables. The reference also defines a [telemetry ledger](../../reference/python/v4.0.0/fractal_registry.py) and a [per-order cache](../../reference/python/v4.0.0/order_promotion.py).

In a two-process check, the Python writer committed and closed its files. A fresh Python reader recovered a scratchpad value, found a verified episode by full-text search and reloaded the routing update. The original four-body campaign keeps its [worldview in memory](../../reference/python/v4.0.0/cross_substrate_switcher.py). The native Rust reconstruction through v4 likewise keeps the explorer's recent lessons in memory and has no SQLite reader or writer. In a Rust restart check, adversity changed the quadruped's next stride within a worker. A fresh worker given the same leg observation produced the original stride. Cross-language database compatibility remains open.

## Reproduce

From the repo root with Python 3 and Cargo available, run:

```sh
sh study/v04/check.sh
```

The command verifies the four original archives, runs the v4 reference tests and ladder, builds and tests Rust offline, and compares fresh calibration, Rust campaign and paired-prior tables with the stored ones. The model-switching study from earlier versions is optional.
