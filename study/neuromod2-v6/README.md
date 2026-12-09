# NeuroMod2 v6.0.0 · When should a resident run an experiment?

A resident receives ambiguous readings, decides whether to investigate, chooses a lever to test, and helps a partner act on the result. The last test is whether their reservoir survives the delayed effects of their choices. The results below come from the independent NeuroMod2 policies running in Gemini's original synthetic environments.

## Try a saved observation

Extract the full edition and run `python3 play.py --case 0`. Each seed has 120 recorded observations. Choose a seed using `--seed 7`, 19, 36, 42 or 99. The player reads actual numbers from SQLite, requests the additional measurements when needed, and computes the decision. It uses only Python 3.10+ with SQLite.

## Five-seed results

| Rung | Question and comparison | Result across all five seeds |
| --- | --- | --- |
| 36 | Does checking relationships between features detect an unfamiliar situation with a familiar appearance? | The structural check flagged 125/125 shifted cases and 125/125 distant cases. The surface-only check flagged 0/125 and 125/125, respectively. On 350 answerable cases the structural model got 329 correct, including one answerable case it flagged. The surface-only model got 330 correct. Both requested the missing measurements 150 times. |
| 37 | Can controlled interventions recover the effect of a lever when observational data is confounded? | With 40 interventions per world, the resident chose the best lever and setting in 42/60 worlds. Passive observation alone chose it in 0/60. Across 240 lever signs the counts were 183 and 95 correct. |
| 38 | Does tracking what a peer actually witnessed help predict their choice? | Tracking witnessed events gave 49/50 correct choices under false beliefs and 50/50 optimal advice messages. Giving the peer the observer’s information gave 2/50 and 4/50. On choices driven by preferences, both scored 43/50. |
| 39 | Can a simulated student use the lesson on unseen examples? | With the four-rule simulator, 50 students answered 1,200/1,200 held-out questions after rule-guided teaching and 633/1,200 after answer-only teaching. The guided arm explicitly supplies the correct rule along with a chosen example. The experiment measures transfer under those teaching conditions. |
| 40 | Can a resident anticipate a delayed reservoir collapse? | Replanning up to eight turns ahead kept 30/30 reservoirs viable for 50 turns. Taking the highest immediate reward kept 0/30 viable. Total yield was 14,743.8 versus 5,320.0. |
| 41 | Which capabilities affect a shared mission? | The complete design finished 36/40 missions with a viable reservoir. The fixed-lesson version finished 33, the passive-only version finished 0, and the immediate-reward version finished 0. |

Each comparison uses the same seeds and world settings within its experiment. At rung 41 the complete and fixed-lesson residents discovered the stabilizing lever in 36/40 cases. The simulated partner accepted the law in 32/40 missions with a tailored lesson and 9/40 with a fixed one. The model opened its investigation in all 40 of these anomaly-bearing missions. This design leaves open whether it could appropriately refrain from opening an investigation in a field mission with no anomaly.

## What the resident brings into the world

Two CPU PyTorch models learn from labeled, generated examples. Each fits a regularized binary head, a domain envelope, and the expected relationship between visible and deeper features. Every fifth example in each domain calibrates thresholds and temperature. The independent field head uses known-class training probes from separate seeds. The specialist's thresholds, means, coefficients and scales are stored explicitly. Regime labels score the decisions after the fact.

The NumPy intervention specialist tests each lever at both settings and adjusts for other observed features. The peer specialist infers preferences from prior choices with public scoring rules. The teacher targets disagreements among a finite set of rules. The planner has a supplied transition function and a short weather forecast. In the integrated mission the resident reads a partner's diagnostic answers and selects from the simulator's known lesson types. The simulator scores each lesson with its built-in response rule. The mission includes all four phases, with a separate field instrument and a simpler partner interface than the standalone studies. Outcomes describe these engineered tasks.

The full database includes the 150 inherited v5 checkpoint and evidence records, preserved byte-for-byte, plus 40 v6 records. Its 190 records cover 38 roles across five seeds. Per seed the new records hold the two fitted models, calibration and evaluation cases, controlled experiments, peer perspectives, held-out teaching examples, planning trajectories and integrated mission traces. The integrated resident keeps up to 16 lessons, prioritizing a missed causal law or a failed mission. Historical traces remain available to audit separately. Seed 7's working memory also opens through the native SQLite API.

## Reproduction and original

The edition includes the installable native source and tests, Gemini’s original 82-file ZIP with its notices, earlier mission replays, and all six editions' measurements. The separate Colab kit can demonstrate one classification or reproduce the full release. Saving the full ZIP is sufficient for offline access to the weights.

Local native replay with CPU PyTorch and NumPy installed:

```sh
python3 -m pip install ./NeuroMod2-v6.0.0.zip
python3 discovery.py --replay 7
```

From the v6 checkout, with the native package and pytest installed:

```sh
sh study/neuromod2-v6/check.sh
```

Gemini's original passed 159 tests, its stored verifier reloaded 244 neurons and validated all 41 rungs, and a fresh ladder run matched all 41 scores. One storage detail varied on rung 29. A fresh run sealed and verified backups for 13 shards where the distributed record counted 12. The original ZIP is unchanged and has SHA-256 `2fe545138ecd8ada14343874e2a13eef91fd3e75d654643c5bd85e33e39852c5`.

The measurements used Python 3.12.14, PyTorch 2.8.0 CPU and NumPy 2.3.5. The full SQLite archive allows replay without training either classifier or contacting a cloud service.
