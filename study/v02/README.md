# NeuroMod v2.0.0

Gemini's v2 freeze added seven experiments about learning from peers, maintaining a division of labor, and choosing which internally generated suggestions to follow. Jason's prompts moved from a heterogeneous resident society to rehearsing possible actions, recalling memories from partial cues, and letting a changing purpose guide attention. Those are the prompts behind this reconstruction.

## Original release

[Original ZIP](../../packages/NeuroMod-v2.0.0.zip) · [Frozen source](../../reference/python/v2.0.0) · [Original benchmark record](../../reference/python/v2.0.0/dist/NeuroMod-O3-v2.0.0/benchmarks.json)

The v2 ZIP is 245,399 bytes. Its SHA-256 is `376232dc691a033f93d10de9cf4c1742266470dc1c64abad45f15acb43b778b7`. All 58 members are preserved. The v1 ZIP and its 51 members are checked by the same command. The archive notice and accompanying Apache-2.0 license apply to the historical source.

On December 7, 2026, the Python 3.12.14 source test entry point passed 107 tests. The v2 verifier checked four files and reloaded the stored 244-neuron executive. A fresh 17-rung run reproduced every rung record, including its details, and regenerated the original blueprint and executive weights byte for byte. Reloading the executive and rerunning the full benchmark suite are separate checks.

## Rust reconstruction

The study crate advances from 0.1.0 to 0.2.0. It uses the existing `Module` and `Budget` interfaces. Frozen Python is only a reference and a source of test environments. The Rust library has no Python or third-party runtime dependencies.

| Rung | Rust behavior exercised | Scope of the comparison |
| --- | --- | --- |
| 11. Social learning | Messages reach peers on the next turn. Advice enters a bounded inbox, a world probe checks it, and observed outcomes update trust by peer and domain. An invalidated rule is withdrawn. | Five replays against the Python world as its rules change. The 44-agent, 11-architecture endurance result belongs to the original Python simulation. |
| 12. Communication | A listener infers a two-slot lexicon using only correct/incorrect feedback. It decodes two withheld combinations and relearns after a permutation changes. | Deterministic fixed-sender experiment. A jointly trained pair on the noisy Python channel remains a separate test. |
| 13. Division of labor | Residents with different energy and fatigue levels can forage, explore, verify or rest. Work resumes after rest. | Controlled role transitions. The Python cohort also has four neuromodulators and sleep consolidation. |
| 14. Rehearsal | A bounded search projects candidate actions on a read-only world model and returns a safe plan within its lookahead. | Tests a tempting unsafe shortcut, a cycle, and limits on planning depth. The original idle-time schema generation remains Python-only. |
| 15. Associative recall | Partial cues activate memories across hops, combine features from separate memories and allow eviction at capacity. | A two-hop feature-blending test with a distractor. The Rust policy evicts the oldest entry. |
| 16. Optional intuition | Evidence across distinct ticks can suggest a sector. A warning or danger cues can veto it. With insufficient safe evidence the resident can abstain. | Test covers repeated noise, explicit veto and abstention. The Python and Rust policies can differ beyond the shared episodes. |
| 17. Changing purpose | Successful outcomes advance the active purpose after eight energy acquisitions and eight discoveries. The same scene is reevaluated as priorities change. | Shared episodes from the archived Python world, scored externally, plus a fixed-scene regression. Both designs prescribe the sequence of purposes. |

### Paired replays

**Social advice.** At each of five seeds, the Rust module initially verified 12 peer claims by asking the original simulated world to try each action. The driver changed two domains. All four stale claims were revoked when rechecked, their replacements were accepted only after new probes, and all eight unaffected rules were retained. The test driver supplies examples and initiates the recheck. It measures how the agent handles evidence once a check takes place. [Per-seed results](social-results.tsv) · [Experiment](social_replay.py)

**Purpose-directed choice.** We scored 30 shared episodes at each of five seeds. The Rust module and Python executive received the same ambient cues and warnings. Rust saw freshly randomized opaque labels at each seed and an initial dictionary of cue associations, as the original executive receives. The scorer held the sector outcomes separately and gave Rust feedback only after its choice. Both selected the active goal on 150/150 episodes and made the same choices. Rust vetoed 36 of its initial suggestions and chose zero hazard sectors. A Python agent without goal weighting found the shared active goal in 50/150 episodes. These scores concern a controlled four-sector task with supplied associations. The frozen Python ladder uses its own baseline sampling schedule. [Per-seed results](purpose-results.tsv) · [Experiment](replay.py)

## Reproduce

With Python and Cargo on PATH, run these from the checkout. We used Python 3.12.14 and rustc 1.91.1.

```sh
sh study/v01/check.sh
sh study/v02/check.sh
```

The v2 command checks both ZIPs and expanded trees, runs the v2 Python and Rust suites, regenerates the 17-rung export in a temporary folder, and compares fresh five-seed results with both saved tables. All runs are local. The reconstruction has nine new Rust tests alongside seven earlier tests.

### Two model occupants

The same specialist, reviewer and coordinator took turns running SmolLM2-135M and Qwen2.5-3B, with a final return to the default. The two v2 decisions used one fixed scene and the Rust resident's actual change of purpose after eight energy outcomes. All 30 calls returned the selected model. Of six answers per configuration, 3, 4, 4, 4 and 3 matched the resident's intended sector in order. Qwen as specialist picked correctly on both cases. On the energy case its reviewer changed that correct answer. See the [individual inference receipts](model-switch.tsv) and [runner](../models/README.md).
