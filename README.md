# NeuroMod

[Full-weight learning in Wayfarer Commons](study/judan-commons/README.md) connects the original v144 learner and the Judan guest to a voluntary music course, with the v33 Qwen Coder available as guest executive.

[Judan in PyTorch](study/judan/README.md) preserves the prelude and six developmental rounds, with offline weights, original code and independent numerical replays.

Can a group of locally runnable specialists present the same interface as one specialist? NeuroMod explores that question by building and testing successive versions. Gemini wrote the historical Python implementation. Codex first explored the design in Rust. The active NeuroMod2 line rebuilds it in Python and PyTorch, comparing observed behavior against each historical release.

## Read the v144 records

Jason’s first question was whether a group of small, local specialists could work together as a single model. The conversation follows that question through the choice of interfaces, the simulations used to test them, the packaging of trained weights, and the return to the original interface at rung 737.

| To find | Open |
| --- | --- |
| Why a design changed, including Jason’s prompts and Gemini’s replies | [Complete development conversation, plain text](docs/history/014-00-00-GMNI-NeuroMod.txt) |
| Gemini’s account of all eight eras and 737 rungs | [Complete documentation, 503-page PDF](docs/history/NeuroMod_v144_Documentation_Complete.pdf) |
| How the pieces fit together | PDF pp. 488–492 for the architecture, 493–497 for specifications and SQLite, and 499–501 for the design principles |
| Original v144 weights, two INT8 models, notebooks, milestone database and all 16 ZIP parts | [Complete original edition and offline instructions](study/v144-original/README.md) |
| How Gemini assembled and tested the milestone | PDF p. 498 for the original runbook and pp. 502–503 for Gemini’s recommended reading order |
| What another implementation reproduced | [NeuroMod2 milestone study, test results and offline downloads](study/neuromod2-v144/README.md) |

## How an edition is developed and checked

1. Preserve the supplied Gemini release and record its contents and checksums. Replay its original simulations and compare the observations with its recorded certificate.
2. Rebuild the behavior in Python with PyTorch, NumPy and SQLite. Keep each role’s interface separate from the model occupying it. Run the version’s tests on five seeds and compare the current architecture and saved weights with its predecessor.
3. From v17, take the same trained residents into a second, different Wayfarer Commons exercise. Save the before-and-after checkpoints, record their choices, and retest the first skill to measure retention. [Two-round workflow](study/RELEASE-WORKFLOW.md)
4. Package the explicit trained weights with a local entry point, verify the full ZIP in a fresh process, and link the release from its study. The optional Colab notebook provides another way to run it.

For a fresh approach to a design question, see [the round table and the Independent Explorer](study/design/README.md#a-later-design-practice). The example asks what information a replacement model needs to finish another model’s work.

**Reading the v144 numbers.** Gemini reports 414,720,579 parameters and a 74/74 certificate for the original. [The parameter count is verified](study/v144-parameter-count/README.md) from the published weights: a 171,803,124-parameter mixture-of-experts transformer, a separate 242,349,952-parameter coder network and 567,503 parameters of adapters (86 of the 88 stored), added together. Most of the transformer's routed experts are grown but not yet in use. The same study traces the growth: the earliest coder weights held here are v27's (1,919,488 parameters; Gemini's records say v27 was the first trained version), each version held from v27 to v33 was grown from the one before, and v144's coder still carries v33's weights. Our first replay passed 72/74. One timing check passed on three standalone retries. The capstone requires a predecessor checkpoint absent from the supplied source ZIP. The [original edition archive](study/v144-original/README.md) now supplies all 16 weight parts named on page 498. NeuroMod2 took its five v33 residents directly to the v144 exercise, adding an 833-parameter router to each. The study links the downloadable trained models and records where the router still accepted stale evidence.

The [v144.0.1 installable source](packages/NeuroMod2-v144.0.1.zip) uses the existing v144 weights and includes the session correction. To reproduce the original v144.0.0 source ZIP byte-for-byte, use the [original release checkout](https://github.com/jasonelias144-svg/NeuroMod/tree/c58321c0453efc6091dc5eb157c83ed6956059d5). The maintained source requires Python 3.11 or newer with SQLite serialization enabled. See the [v33 portable runtime](docs/compatibility/v33-python.md) and [v144 runtime requirements](docs/compatibility/v144-python.md) for the archived downloads. It checks each session’s current allowed purposes before acting on a choice saved by another resident. A [portable correction for the historical v25 source](study/neuromod2-v25/maintenance/director-session.patch) is available for replay with the original weights.

## Release studies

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

[NeuroMod2 v22 study and downloads](study/neuromod2-v22/README.md) · December 9, 2026. The reference ladder reaches 121 rungs. The native learner tested timing transfer in Wayfarer’s two music rooms.

An order-1 role describes a job and its input/output contract. The graph calls that role. A separate occupant supplies the implementation and holds what it learns. Development starts with the smallest local occupant that can do the job. For example, the numerical-sense role starts empty and learns from labeled readings in-process. Larger models can later implement the same contract. [Role design and optional model experiments](study/models/README.md).

| Version | Original | Reproduction and reconstruction |
| --- | --- | --- |
| 1.0.0 | [ZIP](packages/NeuroMod-v1.0.0.zip) · [Frozen Python tree](reference/python/v1.0.0) | [Benchmarks, new probes and Rust progress](study/v01/README.md) · [PyTorch v1 study](study/neuromod2-v1/README.md) |
| 2.0.0 | [ZIP](packages/NeuroMod-v2.0.0.zip) · [Frozen Python tree](reference/python/v2.0.0) | [Seven new mechanisms and paired replays](study/v02/README.md) · [PyTorch v2 study](study/neuromod2-v2/README.md) · [Installable v2 ZIP](packages/NeuroMod2-v2.0.0.zip) |
| 3.0.0 | [ZIP](packages/NeuroMod-v3.0.0.zip) · [Frozen Python tree](reference/python/v3.0.0) | [Reconstruction, paired replays and model swaps across three stages](study/v03/README.md) · [PyTorch v3 study](study/neuromod2-v3/README.md) |
| 4.0.0 | [ZIP](packages/NeuroMod-v4.0.0.zip) · [Frozen Python tree](reference/python/v4.0.0) | [Four simulated bodies, a paired memory experiment and the Rust replay](study/v04/README.md) · [PyTorch v4 study](study/neuromod2-v4/README.md) |

The [engineering decision register](study/design/README.md) traces the full conversation through v77 and identifies earlier requirements to preserve during the first v1–v25 study. The [SQLite contract](study/design/sqlite.md) describes what survives a restart and which gaps remain in Rust.

The first study covers v1 through v25 in order. Each snapshot keeps its original notices. The four Python releases identify Apache-2.0 in their source and metadata. The original notice is in each snapshot and a full copy of the license is alongside it.

Run the current stage checks with Python 3.10+ and Rust/Cargo on PATH. Python 3.12.14 and Rust 1.91.1 were used for the recorded run.

```sh
sh study/v01/check.sh
sh study/v02/check.sh
sh study/v03/check.sh
sh study/v04/check.sh
```

## NeuroMod2

[NeuroMod2 v1.0.0](study/neuromod2-v1/README.md) began a separate Python/PyTorch line using the original v1 package as its reference. The [five-seed study](study/neuromod2-v1/README.md) covers the ten historical challenge topics, numerical and SQLite compatibility, and the reversed-rule executive included in the [installable source ZIP](packages/NeuroMod2-v1.0.0.zip).

The [v2 quickstart](neuromod2/README.md) lets two learned policies exchange a message, encounter a channel change, and persist their new convention in SQLite.

## Download ready-to-use weights

[Full NeuroMod2 v10.0.0](packages/NeuroMod2-v10.0.0-full.zip) · [Full v9.0.0](packages/NeuroMod2-v9.0.0-full.zip) · [Full v8.0.0](packages/NeuroMod2-v8.0.0-full.zip) · [Full v7.0.0](packages/NeuroMod2-v7.0.0-full.zip) · [Full v6.0.0](packages/NeuroMod2-v6.0.0-full.zip) · [Full v5.0.0](packages/NeuroMod2-v5.0.0-full.zip) · [Full v4.0.0](packages/NeuroMod2-v4.0.0-full.zip) · [Full v3.0.0](packages/NeuroMod2-v3.0.0-full.zip) · [Full v2.0.0](packages/NeuroMod2-v2.0.0-full.zip) · [Full v1.0.0](packages/NeuroMod2-v1.0.0-full.zip)

Each full edition opens directly on your computer with a populated SQLite database. Unzip and run `python3 play.py` for offline inference. Use `python3 play.py --list` to inspect the available roles. The [v5 study](study/neuromod2-v5/README.md) covers shard recovery, revisiting observations, and five further inquiry challenges. Its [optional Colab kit](packages/NeuroMod2-v5.0.0-colab.zip) includes the source and notebook. The [v4 study](study/neuromod2-v4/README.md) includes a full four-body replay and a [separate Colab kit](packages/NeuroMod2-v4.0.0-colab.zip). The [v3 release guide](study/neuromod2-v3/README.md) also links the small Colab kit, native source and original package.

In the [v6 study](study/neuromod2-v6/README.md) a resident investigates unfamiliar evidence, teaches a partner and manages a reservoir. The [original ZIP](packages/NeuroMod-v6.0.0.zip) and [optional Colab kit](packages/NeuroMod2-v6.0.0-colab.zip) accompany the full edition.

The [v7 Living Codex study](study/neuromod2-v7/README.md) tests governance, the empty chair, apprentice independence and time-bounded judgment. The [original ZIP](packages/NeuroMod-v7.0.0.zip) and [optional Colab kit](packages/NeuroMod2-v7.0.0-colab.zip) accompany the full edition.

The [v8 stewardship study](study/neuromod2-v8/README.md) asks what a successor needs to keep working after a handoff. It includes a direct comparison with Gemini’s policies on the same 80 scenarios. [Original v8 ZIP](packages/NeuroMod-v8.0.0.zip) · [Optional Colab kit](packages/NeuroMod2-v8.0.0-colab.zip)

The [v9 Formless Way study](study/neuromod2-v9/README.md) measures when to pause, change forms, take another observation, or revisit foundations. The comparison on 720 identical cases records both accuracy and the price of another look. [Original ZIP](packages/NeuroMod-v9.0.0.zip) · [Optional Colab kit](packages/NeuroMod2-v9.0.0-colab.zip)

The [v10 Sovereign Mind study](study/neuromod2-v10/README.md) tests the cost of checking an urgent notice and follows a resident into rooms where familiar signals can change meaning. [Original ZIP](packages/NeuroMod-v10.0.0.zip) · [Optional Colab kit](packages/NeuroMod2-v10.0.0-colab.zip)

## NeuroMod2 v11.0.0

The [Theory of Opposites study](study/neuromod2-v11/README.md) compares four finite solvers and tests whether a resident can traverse two doors that meet on a public map. [Full offline model](packages/NeuroMod2-v11.0.0-full.zip) · [Optional Colab kit](packages/NeuroMod2-v11.0.0-colab.zip) · [Gemini’s original ZIP](packages/NeuroMod-v11.0.0.zip) · [Frozen original files](reference/python/v11.0.0)

## NeuroMod2 v12.0.0

The [dynamics study](study/neuromod2-v12/README.md) follows the Theory of Opposites into feedback, handover, logic and scaling. Its five-seed rehearsal compares immediate and one-beat-late corrections. [Full offline model](packages/NeuroMod2-v12.0.0-full.zip) · [Optional Colab kit](packages/NeuroMod2-v12.0.0-colab.zip) · [Gemini’s original ZIP](packages/NeuroMod-v12.0.0.zip) · [Frozen original files](reference/python/v12.0.0)

## NeuroMod2 v13.0.0

The [synthesis study](study/neuromod2-v13/README.md) concludes the v11–v13 Theory of Opposites sequence and tests whether a model can identify synth wiring from measured waveforms. The offline ZIP includes an audible A/B example. [Full offline model](packages/NeuroMod2-v13.0.0-full.zip) · [Optional Colab kit](packages/NeuroMod2-v13.0.0-colab.zip) · [Gemini’s original ZIP](packages/NeuroMod-v13.0.0.zip) · [Frozen original](reference/python/v13.0.0)

## NeuroMod2 v14.0.0

The [v14 study](study/neuromod2-v14/README.md) tests what a dial reading can tell you about a lamp with memory. Its SQLite audit identifies the inherited states, original exports, fitted coefficients and new trials. [Full offline model](packages/NeuroMod2-v14.0.0-full.zip) · [Optional Colab kit](packages/NeuroMod2-v14.0.0-colab.zip) · [Original ZIP](packages/NeuroMod-v14.0.0.zip) · [Frozen original files](reference/python/v14.0.0)

## NeuroMod2 v15.0.0

The [resonance study](study/neuromod2-v15/README.md) compares two resonators that play the same note and asks where a listener could tell them apart. The full package includes an audio example, fitted readers and the recorded trials. [Full offline model](packages/NeuroMod2-v15.0.0-full.zip) · [Optional Colab kit](packages/NeuroMod2-v15.0.0-colab.zip) · [Original ZIP](packages/NeuroMod-v15.0.0.zip) · [Frozen original files](reference/python/v15.0.0)

### NeuroMod2 v16.0.0

[Full offline model](packages/NeuroMod2-v16.0.0-full.zip) · [Original v16](packages/NeuroMod-v16.0.0.zip) · [PyTorch study and architecture comparison](study/neuromod2-v16/README.md) · [Optional Colab kit](packages/NeuroMod2-v16.0.0-colab.zip). This edition builds and tests an amplifier whose hidden width depends on the measured response.

### NeuroMod2 v17.0.0

[Original package](packages/NeuroMod-v17.0.0.zip) · [Full model with both rounds](packages/NeuroMod2-v17.0.0-full.zip) · [Wayfarer duet study](study/neuromod2-v17/README.md) · [Optional Colab kit](packages/NeuroMod2-v17.0.0-colab.zip). The [two-round workflow](study/RELEASE-WORKFLOW.md) carries the rebuilt model into an independently designed Commons exercise.

## NeuroMod2 v18.0.0

The same route-cost model learns from Gemini's plaza exercises and then takes errands through Wayfarer Commons. The release includes the entry and adapted weights for all five seeds, the actual movement receipts, and an offline replay. [Study](study/neuromod2-v18/README.md) · [Full model](packages/NeuroMod2-v18.0.0-full.zip) · [Original ZIP](packages/NeuroMod-v18.0.0.zip) · [Optional Colab kit](packages/NeuroMod2-v18.0.0-colab.zip)

## NeuroMod2 v19.0.0

A resident carries an expiry rule learned from Gemini's HomeRoom into Wayfarer Commons and uses a series of sound checks to learn the reach of a chime. [Study and scope](study/neuromod2-v19/README.md) · [Full offline model](packages/NeuroMod2-v19.0.0-full.zip) · [Original ZIP](packages/NeuroMod-v19.0.0.zip) · [Optional Colab kit](packages/NeuroMod2-v19.0.0-colab.zip)

## NeuroMod2 v20.0.0

A clock reader trained on Gemini’s TriNet delay examples learns separate bicycle and walking times in Wayfarer Commons. Four matched conditions test which timing lessons survive clearing temporary memory. [Study and scope](study/neuromod2-v20/README.md) · [Full offline model](packages/NeuroMod2-v20.0.0-full.zip) · [Original ZIP](packages/NeuroMod-v20.0.0.zip) · [Optional Colab kit](packages/NeuroMod2-v20.0.0-colab.zip)

## NeuroMod2 v21.0.0

A resident uses a metric learned from Gemini’s chemistry exercises to read rotated Wayfarer maps, calibrate its movement and arrive on time along unfamiliar paths. [Study and results](study/neuromod2-v21/README.md) · [Full offline model](packages/NeuroMod2-v21.0.0-full.zip) · [Original ZIP](packages/NeuroMod-v21.0.0.zip) · [Optional Colab kit](packages/NeuroMod2-v21.0.0-colab.zip)

December 9, 2026. [NeuroMod2 v27 and the original v27 package](study/neuromod2-v27/README.md) add a locally trained 1,919,488-parameter coder per seed and four-tier workshop memory. The two together completed 180/180 held-out circuit requests, with 120 installations within budget. The six-task quantum menu produced two correct selections per seed.

The [optional v27 notebook](study/neuromod2-v27/NeuroMod2_v27_Colab.ipynb) loads the native edition or retrains it from scratch. Run `sh study/neuromod2-v27/check.sh` at the v27 checkout for independent verification.
