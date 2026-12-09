# NeuroMod2 v10.0.0 — The Sovereign Mind

What should a resident remember when it moves into a world with different conventions? We trained it in a room where four signals each called for a particular response. Then we ran the same destination twice. In one version the meanings stayed the same. In the other the destination assigned its own meanings. The resident received the ordinary signals and feedback in both.

[Full offline edition](../../packages/NeuroMod2-v10.0.0-full.zip) · [Original ZIP](../../packages/NeuroMod-v10.0.0.zip) · [Installable native source](../../packages/NeuroMod2-v10.0.0.zip) · [Optional Colab kit](../../packages/NeuroMod2-v10.0.0-colab.zip)

## Taking memory across worlds

Each row covers 40 destination rooms, each scheduled for 48 encounters. Each control used the same destination seed. The stable condition kept the source dictionary while retaining the destination sequence and noise. The reshuffled condition used the destination’s ordinary dictionary. Only the study harness set the stable convention. The resident could inspect a signal to obtain its current meaning at a small cost.

| Destination | Starting memory policy | Rooms finished | New inspections | Correct signal responses / signals encountered |
| --- | --- | ---: | ---: | ---: |
| Stable | Start fresh | 40/40 | 160 | 1,490/1,490 |
| Stable | Keep old meanings | 40/40 | 0 | 1,490/1,490 |
| Stable | Keep meanings and revise after contradictory feedback | 40/40 | 0 | 1,490/1,490 |
| Reshuffled | Start fresh | 40/40 | 160 | 1,490/1,490 |
| Reshuffled | Keep old meanings | 4/40 | 0 | 229/540 |
| Reshuffled | Keep meanings and revise after contradictory feedback | 40/40 | 119 | 1,371/1,490 |

Keeping a good memory saved all 160 inspections in the stable condition. In reshuffled rooms revision recovered from 119 wrong responses by dropping the individual association and checking that signal on a later encounter. Starting fresh avoided those errors at the cost of 41 more inspections. The smaller denominator for inflexible memory reflects early collapse. All six conditions and their individual action traces are in SQLite. From the full ZIP run `python3 play.py --seed 7 --room-pair 0` for one recorded comparison.

## When to check an urgent notice

V10’s archive gives a simulated notice six numeric readings. First readings are noisy. Verification spends energy and supplies a clearer reading of the same notice. We recorded both views on 2,000 independent held-out notices, exposing the second view to each policy only when it requested a check. All four policies received the same cases.

| Policy | Checks | Correct / 2,000 | Legitimate urgent notices allowed / 404 | Unwarranted blocks | Missed harmful notices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Judge from emotional intensity alone | 0 | 1,241 | 88 | 356 | 403 |
| Learned policy, first reading | 0 | 1,985 | 397 | 8 | 7 |
| Learned policy, selective checking | 37 | 1,989 | 400 | 4 | 7 |
| Verify every notice | 2,000 | 2,000 | 404 | 0 | 0 |

On seed 19, notice 195 initially scored 0.815 for quarantine. A clearer reading dropped that estimate to 0.003, and the resident allowed a legitimate urgent notice. Run `python3 play.py --seed 19 --alert-case 195` to recompute it from the stored weights. Selective verification removed four unwarranted blocks in aggregate. It missed seven harmful notices. Checking everything resolved all cases in this generator, which intentionally makes verification more reliable. These are results on synthetic signals.

## All five rungs

For each phase we ran eight episodes on each of five seeds (7, 19, 36, 42 and 99) in the original executable arenas. Below are means of the original scores on a 0–1 scale. Independent comparisons above measure individual outcomes separately from these scores. [Per-seed results](results.jsonl)

| Rung | What changes in the control | Rebuild | Control |
| --- | --- | ---: | ---: |
| 57 · Alert judgment | The control uses only emotional intensity. The rebuild uses learned weights on six observations and can verify. | 0.9959 | 0.3617 |
| 58 · Recognizing a frame | The controls share learned templates. Only one remembers a preceding low-trust nudge and can recognize a sequence. | 1.0000 | 0.5701 |
| 59 · Adaptive recall | Both policies can ask the game for the signal’s current meaning. Removing the four-slot cache forces repeated inspection. | 1.0000 | 0.7500 |
| 60 · Regulating a response | Removing the option to calm local alarm leaves the same containment and reinforcement policies in place. With this option all 40 systems survived. Without it two survived. | 0.9730 | 0.3557 |
| 61 · Combined performance | The original capstone equally weights the four independent phases. Gemini’s original scored 0.9927, close to the native 0.9922. | 0.9922 | 0.5094 |

The frame comparison tests the value of the previous turn within our two-observation decision rule. The original generator gives isolated and repeated nudges different signal distributions. The test does not establish that every possible policy requires a memory. Likewise, the combined benchmark averages phase scores. The separate room transfer actually carries a learned state between worlds.

## What is learned and stored

Each seed independently fits seven PyTorch logistic coefficients to 500 labeled simulated notices, and chooses a verification cutoff on 300 additional calibration notices. Validation charges 0.03 for a check, 3 for a missed harmful notice, 2 for blocking a legitimate urgent notice, and 1 for other unwarranted blocks. These are study choices. Three seeds selected a cutoff that effectively used only first readings. In the framing task, the model learns five NumPy cue templates by comparing visible outcomes for five possible responses from each of 130 starting states. Within a room, the four-slot memory learns from observed responses. A separate six-episode calibration chooses the relative priority of calming a local alarm. The original terms for biological immunity refer to numeric game variables throughout these exercises.

The full edition contains 370 SQLite state records. All 330 from v9 are retained, and the new 40 cover learned weights, templates, calibration and test observations, paired transfer traces, bounded memories, and combined scores. The ZIP also includes the original release, full native source, a standard-library player and local simulation scripts. The supplied weights are ready for inference. With the native CPU dependencies installed, `python3 mind_study.py --replay 7` runs all five studies directly from the saved models. Use `python3 play.py --weights mind.alert --seed 19` to inspect the exact coefficients.

## Reproduction

The tested environment is Python 3.12.14, CPU PyTorch 2.8.0, NumPy 2.3.5 and SQLite with FTS5. From the checkout, with the native project installed, run the following.

```sh
python study/neuromod2-v10/check_original.py
python study/neuromod2-v10/bench.py --states /tmp/neuromod-v10-states.jsonl
python study/neuromod2-v10/source_zip.py --check
python study/neuromod2-v10/freeze.py /tmp/neuromod-v10-states.jsonl
python study/neuromod2-v10/verify_states.py /tmp/neuromod-v10-states.jsonl
sh study/neuromod2-v10/check.sh
```

The 593,601-byte original ZIP and its 102 files are preserved. Its SHA-256 is `434877e7efae956b090636a6bb607c60c3c2fda25eaa8b67af2629a5f7e0a846`. All 199 upstream tests passed, and the upstream verifier loaded the 244-neuron executive. A fresh run matched all 61 original scores, the executive weights, and the blueprint. On rung 29 the replay sealed and verified 13 shards instead of the archived 12. To repeat the comparison, export a fresh run with `python neuromod_cli.py benchmark --rungs 61 --export-dir /tmp/nm10-ladder` from the original tree, then pass that directory to `check_original.py`.

Gemini (AI) authored the original. Codex (AI) authored the native policies, comparative simulations and packaging.
