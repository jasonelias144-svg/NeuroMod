# NeuroMod2 v144.0.1 (source maintenance)

Use Python 3.11 or newer with SQLite serialization enabled. The v33 portable ONNX extra also requires Python 3.11 or newer. From a current checkout, `python -m pip install ./neuromod2` installs the maintained session correction. The recorded edition ZIPs preserve the source and weights used for the original experiments.

Use `python -m neuromod2.origin` in the trained edition to load a v33 resident with its new confidence-routing head. [Download and offline instructions](https://github.com/jasonelias144-svg/NeuroMod/tree/codex/neuromod2-v144/study/neuromod2-v144)

# NeuroMod2 v33.0.0

Install the portable extra, then run `neuromod2-web-studio --exports /path/to/exports` to use any of the five already-trained coders in a local browser. The full edition supplies the graphs, vocabulary and SQLite checkpoints. [Study and instructions](https://github.com/jasonelias144-svg/NeuroMod/tree/codex/neuromod2-v33/study/neuromod2-v33)

## NeuroMod2 v32.0.0

The v32 coding studio continues the five v31 residents, runs local token completions, inspects Python syntax, and records confirmed circuit commissions in private SQLite notes. Run `neuromod2-studio --directory PATH` for the interactive prompt. See the v32 study for the measured coding and Wayfarer results.

Run `python use_coder.py decode garden/0101` in the complete trained edition to ask how its garden desk translates four wire readings. [Study and offline instructions](https://github.com/jasonelias144-svg/NeuroMod/blob/codex/neuromod2-v31/study/neuromod2-v31/README.md)

## NeuroMod2 v28.0.0

The local coder studies eight worked examples, then learns two house conventions in Wayfarer. To inspect a saved seed, run `python use_coder.py convention dawn --seed 7` from the extracted full download. [Study and offline instructions](https://github.com/jasonelias144-svg/NeuroMod/blob/codex/neuromod2-v28/study/neuromod2-v28/README.md)

## NeuroMod2 v27.0.0

The v27 release trains a growing PyTorch coder alongside a four-tier SQLite memory network. From the full download run `python -I -S audit.py` to verify the archive, then use `python use_coder.py next "def add(a, b): return "` after installing the included Python package. The full weight package includes the optional frozen Qwen coder. [Complete study and reproduction instructions](https://github.com/jasonelias144-svg/NeuroMod/blob/codex/neuromod2-v27/study/neuromod2-v27/README.md)

Version 26 tests the Qwen coding office on reversible circuits and transfers the director into Wayfarer’s home circuit workshop. Run `python3 workbench_replay.py` in the full edition.

Version 25 routes eligible actions from a director to the first-edition office and learns from the shelves in Wayfarer’s Makers’ Exchange. Run `python3 exchange_replay.py` in the full edition.

Version 24 carries a learned proposal gate into two Wayfarer construction rooms. Run `python3 yard_replay.py` in the full edition to replay its decisions.

Version 23 learns a second four-note contour through the Wayfarer music rooms. Run `python3 ensemble_replay.py` to verify all recorded responses offline.

Version 22 carries a learned buffer budget into two music rooms. Run `python3 window_replay.py` in the full edition to replay the choices and compare the saved checkpoints.

Version 21 uses a learned quadratic metric, calibrated paces and a shared bend coefficient to time journeys on new paths. Try `python3 survey_replay.py` offline.

Version 20 adds a signed clock and two context-specific memory banks for timing arrivals. Try `python3 rendezvous_replay.py` in the full edition.

Version 19 includes a learned presence and earshot head. In the full edition run `python3 greeting_replay.py` to compare its actual greeting and the world response.

Version 18 ships the route cost head before and after practice on the Wayfarer footpaths. Try `python3 walk_replay.py` in the full edition.

Version 17 ships both the first-round listener and its adapted Commons weights. Try `python3 duet_replay.py --seed 7 --trial 143` from the full edition.

Version 16 selects the width of a piecewise-linear amplifier using validation observations. The full edition includes per-seed architecture counts and an offline prediction tool.

Version 15 fits a resonator reader to noisy standing-wave recordings. Play `resonators-demo.wav` or use `python3 resonator_replay.py --seed 7 --pair 1` to compare the two sensor positions with the explicit SQLite weights.

Version 14 includes a fitted lantern reader, paired dial histories and a verifiable record of which SQLite states were generated or inherited. Run `python3 lantern_replay.py --seed 7 --pair 0` and `python3 sqlite_audit.py` from the full package.

Version 5 ships sharded SQLite memory, the trained perspective models, and agents for five inquiry worlds. Run `python3 play.py --record 12` from the full ZIP to see how four successive models interpret one observation. With the native runtime installed, use `python3 inquiry.py --replay 7` for the seven-world study.

Version 4 adds a quadruped, graph navigator, multimodal sphere and sonar-guided manta. The full ZIP ships the trained heads and lets you replay a complete expedition locally using `python3 mission.py --mission 1 --seed 7`.

Version 3 adds five sensor channels, checked creative actions, a progress-driven course, a verse editor, a design search and a planner that can consult memory. Use the packaged sensor weights to hear the same instrument before and after its tuning changes.

```sh
neuromod2 instrument studio.sqlite RESOURCE_SIGNAL
neuromod2 instrument studio.sqlite RESOURCE_SIGNAL --shift 3 --wav retuned.wav
```

A CPU-first Python and PyTorch implementation of the NeuroMod design. Version 2 adds learned two-party communication, verified peer advice, worker roles, rehearsal, associative recall and purpose-directed attention. The installable package contains the learners, recursive offices, local memory and planners. Python's SQLite must include FTS5. Install a CPU PyTorch wheel for your platform if needed, then install this directory with `python -m pip install ./neuromod2` from the repository root.

```sh
neuromod2 train resident.sqlite --seed 7
neuromod2 predict resident.sqlite 1 0 0
neuromod2 recall resident.sqlite training
```

## Try the learned radio

The sender has a category and a mode. It sends two tokens through a six-symbol channel. The receiver sees only the arriving tokens. Both learned from the same one-bit success feedback on six combinations. The two commands below try an unpracticed combination before and after a rotation of the channel alphabet.

```sh
neuromod2 signal 2 1
neuromod2 signal 2 1 --dialect 123450
neuromod2 tune resident.sqlite --dialect 123450 --seed 7
neuromod2 signal 2 1 --dialect 123450 --database resident.sqlite
```

The first two calls use the packaged convention. Tuning practices only the six training combinations and saves the updated weights to the named SQLite file. Open a new process with the same database to use that convention again. [v2 comparison and five-seed results](https://github.com/jasonelias144-svg/NeuroMod/blob/codex/neuromod2-v2/study/neuromod2-v2/README.md)

For a world simulation, give each resident a separate `Memory` and connect it through `neuromod2.world.WorldPort`. A host can send signals between residents or deliver a peer’s claim. On a later tick it can test that claim in its world and record the outcome with `port.advice.record_probe`. A resident can then query the verified action.

## Earlier resident and executive

Each command runs in its own process. The four-parameter binary classifier learns a sign rule in PyTorch. SQLite retains its parameters and one verified observation after held-out evaluation. See the [source comparison, benchmark protocol and coverage](https://github.com/jasonelias144-svg/NeuroMod/blob/codex/neuromod2-v1/study/neuromod2-v1/README.md) for the larger modules and tests.

To use the packaged executive immediately, play a sequence of outer cues (1 or 2), inner cues (A, B or C), and probes (X, Y or Z).

```sh
neuromod2 sequence 1 B Y 2 A X 2 B Y
# [0, 0, 1, 0, 0, 1, 0, 0, 0]
```

The command loads locally trained weights. A 1 marks a predicted target. The original v1 reversal task changes which pairing is rewarded in each outer context. The shipped executive learned the final, reversed condition.

For another model to occupy a role, supply an object with a `predict(features)` method to `Office(name, occupant)`. An `Assembly` can sit in another assembly. Both support `invoke(features, verify, domain=..., limits=...)`. The verifier belongs to the caller. The `Resident` interface composes verified episodic answers with the local classifier on the same decision. For example, with a trained database from the CLI:

```python
from neuromod2 import Memory, Resident

with Memory("resident.sqlite") as memory:
    resident = Resident("sign", memory)
    reply = resident.decide("calibration", [1, 0, 0], verify=lambda label: label == 1)
    print(reply.status, reply.value, reply.path)
```

When installing from the ZIP, unzip it and run `python -m pip install .` inside its top-level directory. It also contains the unit tests (`python -m pytest -q tests`). A checkout adds the original worlds and the five-seed comparison harness.

## Discovery in v6

`from neuromod2.triage import Triage` loads the specialist class. Call `Triage.shipped().decide(observation)` with a feature vector. A missing measurement prompts a request for more information. A structural anomaly can trigger a flag, while a recognized pattern produces a label and confidence. The full edition contains 120 examples for each of five seeds. From its extracted directory run `python3 play.py --case 0` for a working example and `python3 discovery.py --replay 7` for the linked investigation, teaching and planning experiments.

## The Living Codex in v7

The `neuromod2.governance` module supplies a learned constellation of values, a PyTorch council with an optional empty-chair audit, a tutor that adjusts assistance, and a decision-time budget. The full edition includes a recorded meeting you can replay with `python3 play.py --seed 7 --council-turn 11`. With the native runtime installed, run `python3 codex_study.py --replay 7` to reproduce all five Living Codex experiments from the shipped weights.

## Stewardship in v8

From the unpacked full edition, run `python3 play.py --seed 7 --handoff 0` to inspect two teams that reached the same handoff. The output includes the release turn, a prediction computed from the stored weights, and the recorded outcome after the steward left. Try `python3 play.py --readiness 72 87 90`, then change the final number to 18 to see how resources change the estimate. Both commands use standard Python and SQLite. With the native dependencies installed, run `python3 strategy_study.py --replay 7` to rerun all five experiments in the original game environments.

## The Formless Way in v9

Run `python3 play.py --seed 7 --camera-case 7` inside the full download. The standard-library player recomputes the model’s estimates from the stored weights and readings. It shows the initial narrative, the branch selected after observation and the later outcome. Use `python3 way_study.py --replay 7` with the native dependencies installed to rerun the threshold, geometry, revision, mastery and combined studies.

## The Sovereign Mind in v10

Unzip the full release and run `python3 play.py --seed 19 --alert-case 195` to recompute how a resident judged a legitimate urgent notice. Use `python3 play.py --seed 7 --room-pair 0` to compare recorded visits under stable and reshuffled conventions. The portable player reads the shipped SQLite database with standard Python. With the native dependencies installed, `python3 mind_study.py --replay 7` reruns all five studies locally.

## The Theory of Opposites in v11

Compare `python3 play.py --bridge-case 0` with `python3 play.py --bridge-case 1` in the extracted full edition. Both room maps show A → B → C. Check the arrival and departure ports to see who can finish. The package contains five fitted PyTorch decision tables and 1,280 recorded trials, along with the finite predicate, transformation, joint constraint and trajectory solvers. With native dependencies installed, `python3 opposites_study.py --replay 7` uses the archived weights to reproduce that seed’s results.

## Delayed feedback in v12

From the full download run `python3 play.py --seed 7 --rehearsal 1 --noise noisy`. It replays a simulated rehearsal where two uses of the same measurements lead to different corrections. Switch the noise setting to `quiet` to read the same timing sensors with less jitter. The offline player uses standard Python and SQLite. With PyTorch and NumPy installed, `python3 dynamics_study.py --replay 7` also reruns the feedback, support transfer, lattice, scaling and combined arenas.

## Music, repair and inquiry in v13

Open `synth-demo.wav` in the full ZIP to hear a filter and ring modulator swap places. From the extracted folder run `python3 play.py --seed 7 --patch-case 4` to replay a model’s decision using the stored measurements. Add `--wide-first` to try a different first observation. With the native dependencies installed, `python3 synthesis_study.py --replay 7` also reproduces the four finite arenas and their combined exercise.
