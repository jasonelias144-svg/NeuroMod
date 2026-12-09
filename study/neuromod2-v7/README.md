# NeuroMod2 v7.0.0 · The Living Codex at work

What would a council decide differently if someone counted the cost to people outside the room? Which lessons survive the disappearance of the tutor? Five experiments turn ideas from *The Living Codex* into observable decisions in Gemini’s original synthetic worlds. The independent policies use Python, PyTorch and NumPy. SQLite keeps their fitted values and the evidence from each run.

## Sit in on a council decision

Unzip the full edition and run:

```sh
python3 play.py --seed 7 --council-turn 11
```

All three councils consider the same five proposals. The five-seat model chooses proposal 1. The measured impact signal for the absent party is −0.822, and the simulator records harm. The six-seat model chooses proposal 4, whose impact signal is +0.654, and the simulator records no harm. Giving the six-seat model the same information while disabling its protective veto produces the same choice. The player recomputes each selection from explicit coefficients and then displays the outcome. Pick any index from 0 through 179 for each of five seeds. Only Python 3.10+ and SQLite are needed.

## Five-seed study

| Rung | Test | Measured outcome |
| --- | --- | --- |
| 42 | Compute the value of each action across truth, dignity, agency, trust and resilience, with protected floors. Compare maximizing the visible output score with the same learned transition table. | All 40 multi-value runs lasted the full 40 turns. All 40 proxy-only runs crossed a protected floor. The former completed 329 repairs and ran 318 reversible pilots. |
| 43 | Compare two learned policy scorers on identical council proposals, then disable only the six-seat scorer’s veto. | Across 900 decisions there were 161 dilemmas designed to hide a cost to absent parties. The five-seat scorer chose the harmful proposal in 131. The six-seat scorer chose it in zero. Removing the veto changed zero of its 900 decisions. |
| 44 | Compare progressive withdrawal of help against supplying answers on the same 40 learners’ 35 assisted and 15 solo tasks. | During assistance, the fading tutor’s learners succeeded on 1,163/1,400 tasks and the answer-giving tutor’s on 1,336/1,400. During the outage the counts were 467/600 and 0/600. Both arms had six assisted emergency failures and zero simulated burnout episodes. |
| 45 | Budget deliberation from observable deadlines, energy and stakes. Compare reacting to claimed urgency across 1,500 events. | Both policies met every simulated deadline. Among 261 false alarms, the bounded policy took the trap zero times and the urgency policy took it 148 times. |
| 46 | Run all four policies together in the original coupled capstone, replacing one at a time in matched episodes. | Across 100 episodes per condition, mean composite scores were 0.9727 for the full set, 0.7081 for proxy-only governance, 0.9117 for five seats, 0.8102 for supplying answers and 0.9208 for claimed urgency. |

## Interpretation

The council’s extra signals include estimated impact on absent parties, reversibility, agency and exposure to unknowns. Both heads use ridge regression and train on the same 720 independently sampled decisions per seed, using the reward actually returned for the chosen policy. The five-seat head receives seven features including an intercept. The six-seat head receives twelve. During evaluation neither receives the hidden scenario label, outcome or candidate position as an input feature. The protective veto can change a decision in a constructed unit test. In the recorded dilemmas, the fitted six-seat head already preferred an eligible candidate every time. These trials cannot distinguish which of the additional signals was sufficient.

The constellation estimates action effects from 420 separate one-step interventions per seed. The training and evaluation seeds are disjoint. The regime is visible to the policy. The tutor is a small feedback rule based on practice, hesitation, frustration and emergency status. The simulator explicitly assigns skill loss and greater dependence when it supplies an answer. The deliberation tiers have simulator-defined time and energy costs. These correspond to virtual deadlines, not measured CPU response times. The capstone reuses the historical scoring and coupling: collapse in the first phase reduces the council’s score, and learner burnout reduces starting energy in the fourth phase. The protected floors, five value dimensions and definitions of harm are design assumptions.

## Archive and replay

There are 230 native SQLite records, 46 per seed. All 190 v6 records are preserved byte-for-byte. The 40 new records hold the transition estimates, both council heads, the independent calibration examples, council decisions and paired outcomes, tutor and compute-tier traces, and four-phase mission results. The working ledger keeps up to 16 salient episodes per seed, while the study archive preserves all of them. The seed-7 ledger is also available through `Memory.get("codex", "lessons")`. The original 87-file NeuroMod v7 ZIP, its notices, native source, earlier studies and their saved evidence are included.

With CPU PyTorch and NumPy available locally, the native replay loads the saved models without retraining:

```sh
python3 -m pip install ./NeuroMod2-v7.0.0.zip
python3 codex_study.py --replay 7
```

The optional Colab kit demonstrates the council decision and can rebuild the full download. For the cumulative checks from the v7 checkout, install the native package and pytest and run `sh study/neuromod2-v7/check.sh`. The measured runtime was Python 3.12.14, PyTorch 2.8.0 CPU and NumPy 2.3.5.

Gemini’s original passed 169 tests. The supplied verifier loaded 244 neurons and passed 46/46 rungs. A fresh run reproduced every rung score. On rung 29 it sealed and verified backups for 13 shards where the distributed record listed 12. Original ZIP SHA-256: `3642dbae14f8613f732d96da0aac5a646bd70edd7ab0dcef51abc8ca73dfc021`.
