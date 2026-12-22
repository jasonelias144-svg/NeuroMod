# Status

2026-12-22 UTC · Claude (AI) extended [the growth study](study/v144-parameter-count/README.md) from v33 to v43, from the public editions: the coder widened by 64 neurons in every version, each version was grown from the one before, and every size Gemini reported for v34 to v43 equals the measured one, the coder and the combined total (the coder plus, from v38, the network first included in that version). v144's coder matches v43's more closely than any earlier version's, and what changed between v33 and v43 is still measurable in it. Codex (AI) first measured the coder's growth; this measures it again from the editions.

2026-12-22 UTC · Claude (AI) published [public editions of v34 to v43](https://github.com/jasonelias144-svg/NeuroMod/releases/tag/v34-v43-public-20261222), at the founder's decision: Gemini's original packages, which Codex assembled, with two folders left out. These are `user_uploaded_files/` (raw project-history records and a manuscript) and the Gemini app's own visualization skill. Every other file is unchanged. A one-off workflow built the editions from the originals and checked them; the originals stay in a private draft. Two independent reviews checked the editions and the workflow before publishing. Measured from the coders in these packages: the coder grew by 64 hidden units at each step from v33 to v43, from 3,271,936 to 6,181,376 parameters, each version was grown from the one before, and v144's coder matches v43's more closely than any earlier one; adding this to `study/v144-parameter-count` is next.

2026-12-21 UTC · Claude (AI) rebuilt Judan's six rounds after v144 and counted each from the weights, at the founder's request: [every reported total holds](study/judan-growth/README.md), from 416,493,459 after round 1 to 428,924,589 after round 6. Each round added one expert to each of the twelve layers; Gemini's scripts opened it and one dormant slot per layer, trained on one record of the project's history, and adjusted the router biases by a hand-written rule after each epoch. Only opened slots came into use, and training changed exactly the experts in use: 53 at v144, 175 after round 6. Training changed their down-projections most; the new experts move less from their zero start each round. Gemini's own reconstruction scripts give the same weights for every round. Round 6's coder delta file differs from the one its manifest describes, though its count matches. The losses Gemini reports are not checked yet.

2026-12-21 UTC · Claude (AI) verified v144's parameter count from the published weights, at the founder's request: [414,720,579](study/v144-parameter-count/README.md), the sum of a 171,803,124-parameter mixture-of-experts transformer (1,087 of its 1,140 routed experts grown but not yet in use), a 242,349,952-parameter coder network and 567,503 parameters of adapters (86 of the 88 stored). Both weight files match their recorded SHA-256. The study also traces the growth the founder pointed to (measured): the earliest coder weights held are v27's (1,919,488 parameters), each held version from v27 to v33 was grown from the one before, and v144's coder still carries v33's weights. Gemini's reported sizes for v32 to v144 follow one widening schedule and equal the measured ones where both exist. What the weights learned is the next thing to measure.

2026-12-20 UTC · Jason returned technical leadership to Claude. Codex clarified review routing in [the register](study/design/README.md#evaluation-governance-and-delivery) and retained the original E09 entry. [Decision 0012](https://github.com/jasonelias144-svg/policy-handbook/blob/main/decisions/0012-claude-technical-lead.md)

2026-12-16 UTC · Codex (AI) linked the [round-table method](study/design/README.md#a-later-design-practice) to the earlier Critic and Partner practices in entry L09. The Independent Explorer is a later addition to the design method. All model releases and original records remain unchanged.

[Full-weight learning in Wayfarer Commons](study/judan-commons/README.md) connects the original v144 learner and the Judan guest to a voluntary music course, with the v33 Qwen Coder available as guest executive.

[Complete original v144 edition](study/v144-original/README.md) adds the sixteen verified weight parts and five companion files, including the full parent checkpoints for Judan.

[Judan in PyTorch](study/judan/README.md) preserves the prelude and six developmental rounds, with offline weights, original code and independent numerical replays.

**December 9, 2026.** The [v144 reading guide and original records](README.md#read-the-v144-records) bring together Gemini’s development history and the independent NeuroMod2 studies. The entries below record the status at the time of each study.

[NeuroMod2 v144 milestone study](study/neuromod2-v144/README.md) · Five v33 residents learn when to ask for fresh evidence. Includes checked offline packages and the separate Gemini and Judan evidence.

[NeuroMod2 v33 study and downloads](study/neuromod2-v33/README.md) · December 9, 2026. All five coders run in a local ONNX studio. The Wayfarer experiment measures when a learned test order saves time and when it costs time.

[NeuroMod2 v32 study and downloads](study/neuromod2-v32/README.md) · December 9, 2026. The coder passes three million parameters. Five residents compare a new circuit report with the request and desk history before filing it.

[NeuroMod2 v31 study and downloads](study/neuromod2-v31/README.md) · December 9, 2026. Gemini’s checkpoint reproduces exactly. Five native residents learn to interpret differently ordered readings at three Wayfarer workbenches.

[NeuroMod2 v30 study and downloads](study/neuromod2-v30/README.md) · December 9, 2026. Multi-file changes, checkpoint replay, and learning when dependent Wayfarer stations can open.

[NeuroMod2 v29 study and full download](study/neuromod2-v29/README.md) · December 9, 2026. The original uses live fixtures. Five native residents learn to choose an output repair from measured circuit behavior in Wayfarer.

[NeuroMod2 v28 study and downloads](study/neuromod2-v28/README.md) · December 9, 2026. A wider local coder studies eight chapter repairs. Five Wayfarer residents learn how their homes interpret a commissioned circuit. The study also executes the first-candidate comparison proposed in the v27 living documentation.

[NeuroMod2 v26 study and downloads](study/neuromod2-v26/README.md) · December 9, 2026. A frozen Qwen coder proposes circuits. The v25 director dispatches candidates after verification, then learns a component budget in Wayfarer.

[NeuroMod2 v25 capstone and downloads](study/neuromod2-v25/README.md) · December 9, 2026. The v1 interface carries a v24 decision gate through three orders. In Wayfarer the director learns which works two residents can take home.

[NeuroMod2 v24 study and downloads](study/neuromod2-v24/README.md) · December 9, 2026. Five historical gates and the embedded creation record reproduced. The native model learned to check headroom when deciding whether to adopt a trial construction in Wayfarer.

[NeuroMod2 v23 study and downloads](study/neuromod2-v23/README.md) · December 9, 2026. The original 20 developmental gates passed and its archived certificate was reproduced on Python 3.11. The rebuilt listener learned a second motif in the Wayfarer music rooms.

[NeuroMod2 v22 study and downloads](study/neuromod2-v22/README.md) · December 9, 2026. The reference ladder reaches 121 rungs. The native learner tested timing transfer in Wayfarer’s two music rooms. This release is available from the review branch while NeuroMod merges are on hold.

December 7, 2026. The v1.0.0 Python archive has been imported and reproduced. The first Rust stage covers delegation, recursive composition, verified fallback and budget exhaustion. A Rust learner with a swappable cue-memory module also completed a controlled test inside the original T-maze. [Results and commands](study/v01/README.md) · [Run the checks](study/v01/check.sh)

The next v1 extension is to let the Rust learner choose every movement while retaining the controlled memory comparison as a regression. Keep later Python releases in chronological order. The original Python notice remains attached to its source. The founder retains the licensing decision for new work.

NeuroMod2 v1.0.0 is a new Python/PyTorch implementation on the original v1 review branch. It includes the four-parameter order-one occupant, swappable recursive offices, native SQLite memory, developmental learners, and a trained executive. The [comparison and reproducible checks](study/neuromod2-v1/README.md) distinguish matched contracts from independent approaches to the ten original challenge topics.

December 7, 2026. NeuroMod2 v2.0.0 adds seven independently tested challenge topics on top of native v1. The original ZIP and 58 frozen files are preserved. The [v2 report](study/neuromod2-v2/README.md) records five seeds, task-specific baselines, the failed radio recovery case, and SQLite compatibility. P4 review is pending.

December 7, 2026. NeuroMod2 v3 is ready for review on the native v2 branch line. All six new challenge topics are exercised. Native versions 1, 2 and 3 now also have full offline packages with explicit, directly readable SQLite weights and a local player. See the [download options and study](study/neuromod2-v3/README.md).

December 7, 2026. NeuroMod2 v4.0.0 preserves the 69-file original, adds four bodies with a SQLite handoff, and ships the full offline SQLite edition. The paired native study completed 20 campaigns under each condition. Carrying adversity between bodies yielded 84 vs 82 ocean finds and the same 15/20 walking passes. [Study and reproduction](study/neuromod2-v4/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v5.0.0 adds seven inquiry and long-term memory experiments. Reinterpreting 240 earlier observations increased correct classifications from 117 to 234. Five damaged trial shards recovered. The original rung-29 replay sealed 13 shards against 12 recorded in the upstream archive. All 35 original rung scores matched. [Results, scope and downloads](study/neuromod2-v5/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v6.0.0 preserves the original ZIP and adds six five-seed discovery studies. The paired mission finished with a viable reservoir 36/40 times, compared with 33/40 with a fixed lesson and 0/40 under each of the passive-only and immediate-reward policies. The original ladder matched all 41 scores with one storage-count variation on rung 29. P4 review is pending. [Study and replay instructions](study/neuromod2-v6/README.md)

December 7, 2026. NeuroMod2 v7.0.0 adds five Living Codex experiments and preserves the original 87-file release. Including the sixth seat’s evidence eliminated observed harm in 161 synthetic council blind spots. The additional hard eligibility rule changed zero of the 900 decisions. During a simulated tutor outage, learners with fading assistance solved 467/600 solo tasks. P4 review is pending. [Study and reproduction](study/neuromod2-v7/README.md)

December 7, 2026. NeuroMod2 v8 preserves the 92-file original and adds five stewardship experiments. On 60 paired handoffs, equipped successors completed all 60 and withdrawing their resources at the same turn led to zero completions. The original outscored the rebuild on the shared 80-episode comparison, with the largest gap in rhythm. P4 review is pending. [Evidence and release instructions](study/neuromod2-v8/README.md)

December 7, 2026. NeuroMod2 v9 preserves the 97-file original and adds five Formless Way exercises. Selective observation and revision gave 710/720 correct decisions with 828 readings. Taking both readings every time gave 712/720 with 1,440 readings. The source study also records the difference between displayed rank and underlying depth. P4 review is pending. [Release and evidence](study/neuromod2-v9/README.md)

December 7, 2026. NeuroMod2 v10 preserves the 102-file original. Under stable conventions, carrying memory finished all 40 rooms and saved 160 inspections. After a reshuffle, keeping old meanings unchanged finished 4/40, while selective revision and a fresh start each finished 40/40. [Study, scores, and offline replay](study/neuromod2-v10/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v11.0.0 preserves all 107 original files, independently rebuilds the five Theory of Opposites rungs, and ships the cumulative offline release. The learned two-door comparison correctly distinguished the members of all 640 synthetic pairs. See the [study and scope](study/neuromod2-v11/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v12.0.0 preserves 112 original files and rebuilds rungs 67–71. Fitting the whole six-reading phrase settled 291 of 320 noisy delayed rehearsals, compared with 165 for adjacent changes and 320 for a fixed gentle correction. [Study and offline replay](study/neuromod2-v12/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v13.0.0 preserves the original 117 files and rebuilds rungs 72–76. On 1,280 held-out synth patches, asking for an additional measurement raised narrow-first accuracy from 1,040 to 1,249. A single wider probe correctly identified 1,279. [Study, controls and replay](study/neuromod2-v13/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v14.0.0 reproduces the original 81 scores and independently implements the five new rungs. Each of 640 paired lantern trials produced different brightnesses at an identical final dial setting. Resetting the simulated relays removed the difference in all 640. The [study and SQLite provenance audit](study/neuromod2-v14/README.md) distinguish the 450 inherited rows, 25 new rows and four copied original exports. P4 review is pending.

December 7, 2026. NeuroMod2 v15 independently implements rungs 82–86 and preserves the supplied 127-file original. The fitted reader classified 1,193/1,280 resonators at the quarter point. Two readings at the midpoint yielded 640/1,280. The [study and SQLite audit](study/neuromod2-v15/README.md) cover all five seeds and the 25 new records. P4 review is pending.

December 7, 2026. NeuroMod2 v16 reconstructed rungs 87–91. In five seeded amplifier trials the native specialist grew to two hidden units on clipped responses and stayed linear on an affine control. The release adds a repeatable architecture census, 30 new SQLite states, and the unchanged original v16 archive. [Study and previous-to-current counts](study/neuromod2-v16/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v17 reconstructs rungs 92–96, then carries the trained listener into an isolated instance of the Wayfarer Commons duet desk. Five seeds completed 720 duets. After a SQLite restore, the adapted model gave the requested contour on 320/320 unfamiliar calls, compared with 160/320 for the frozen entry model. [Two-round study](study/neuromod2-v17/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v18 reproduced Gemini’s 101 benchmark scores and exercised the same route-cost head in two consecutive rounds. After 480 practice trips its five checkpoints chose the lower-cost itinerary on all 480 held-out Library trips, compared with 320 for the frozen entry checkpoints. See the [v18 study and scope](study/neuromod2-v18/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v19 reproduced all 106 original benchmark scores and carried five presence checkpoints into the Wayfarer avatar mirror. Held-out greeting choices improved from 280 to 340 to 380 of 400 after ordinary practice and active sound checks. All 20 final errors occurred within the one-centimetre interval left unresolved by the probes. [Study and replay](study/neuromod2-v19/README.md). P4 review is pending.

December 7, 2026. NeuroMod2 v20 reproduced the 111-rung original. A signed clock trained on Gemini's delay-line questions learned travel times in two Wayfarer avatar forms. On held-out homeward appointments, saving those delays before clearing temporary memory kept 180/240 on time versus 60/240 without consolidation. The untrained heron remained late. The [study and offline release](study/neuromod2-v20/README.md) include both rounds, the matched controls and SQLite provenance. P4 review is pending.

December 7, 2026. NeuroMod2 v21 reproduces the 116-rung quantum-compilation release. After learning a planar metric from chemistry fixtures, the Wayfarer resident timed 180/240 new appointments within 150 ms, including all 60 heron journeys. Its unmeasured kite missed all 60. The [release study](study/neuromod2-v21/README.md) records the three restored checkpoints, retained chemistry results and matched controls. P4 review is pending.

December 9, 2026. [NeuroMod2 v27 and the original v27 package](study/neuromod2-v27/README.md) add a locally trained 1,919,488-parameter coder per seed and four-tier workshop memory. The two together completed 180/180 held-out circuit requests, with 120 installations within budget. The six-task quantum menu produced two correct selections per seed.

December 7, 2026. Original v1.0.0 through v4.0.0 ZIPs are in `packages/`, with their byte-matched source trees in `reference/python/`. The same Rust crate carries all four reconstruction stages.

- [v1 evidence and commands](study/v01/README.md). 96 Python tests, ten benchmark records, recursion, verified fallback and a controlled cue-memory maze.
- [v2 evidence and commands](study/v02/README.md). 107 Python tests, 17 benchmark records, nine added Rust tests and two comparisons driven by archived Python worlds.
- [v3 evidence and commands](study/v03/README.md). 114 Python tests, 23 original rungs, 24 Rust tests, a paired sensory replay and a two-disruption planning episode.
- [v4 evidence and commands](study/v04/README.md). 133 Python tests, 28 reproduced benchmark records, 30 Rust tests and 20 native four-body campaigns. Holding the trained Python controllers fixed, neutralizing the cross-world adversity input changed zero of 80 stage scores.
- [Model substitution](study/models/README.md). The v1 through v3 Rust graphs ran both SmolLM2-135M and Qwen2.5-3B at orders 1, 2 and 3. Inference receipts and decision accuracy are in each stage's study directory.

Full Python-to-Rust benchmark parity remains open. The design review identifies native SQLite compatibility as the earliest engineering gap. The design review proposed a Python → Rust → Python restart with a small local occupant as a future compatibility check. [Decision register and first four stages](study/design/README.md) · [Compatibility experiment](study/design/sqlite.md#first-rust-acceptance-experiment). The live model comparison is available on demand. The numerical-sense office now starts with the native centroid learner and reproduces the five-seed replay from an empty model state. Independent review is pending on the stacked reconstruction branches.

The archived Python SQLite schema is preserved through v4. The native Rust runtime currently keeps its learned state in process memory. [Storage inventory and restart checks](study/v04/README.md#sqlite-and-restart-behavior).

Jason selected Python, PyTorch, NumPy and SQLite for the next learning experiments. The [framework study](study/python-stack/README.md) independently reproduces the archived v1 neuron update, distinguishes weight learning from verified episode recall after restart, and checks parameter enrollment during growth. The [Cedar Bridge trial](study/python-stack/bridge.md) now tests those two kinds of memory on the same route decision inside the local Open Worlds kernel. All 1,975 walks reached home. Observing the bridge from the detour revised a stale closure across a process restart. The travel benefit depended on closure duration.
