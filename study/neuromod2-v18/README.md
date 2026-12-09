# NeuroMod2 v18 · A stop along the way

Gemini's sovereign-world course asks how to recognize a permitted route and count its crossings. We chose a complementary question for Wayfarer. When both itineraries are permitted, when should a resident go out of their way for somebody else's errand? The two rounds train the same two-weight PyTorch route head in sequence. Each of the five seeds keeps its own entry and return weights. The separate symbolic solvers grade the finite-rule exercises. The cumulative database also retains v17's music specialist.

## Gemini course and native reconstruction

The original ZIP contains 142 files. The original 311 tests passed and all 101 rung scores reproduced. The rebuilt historical executive and blueprint matched the archive byte for byte. Rung 29 recorded 13 sealed and backed-up storage shards here and 12 in Gemini's export.

For each seed, the four native solvers answered eight 64-question episodes each for canvas governance, hosting a room on a plot, mutual door agreements, and plaza routing. Each then answered 512 questions in the combined arena. The independent finite-rule reconstruction answered all 12,800 questions across five seeds. Its combined score was 2,560/2,560. The selected historical FullyCollapsedMultiverseBaseline answered 674/2,560 in the same combined arenas.

A separate calibration set used 474 reachable route queries from Gemini's generator. The native graph search measured each shortest permitted route and Gemini's resolver supplied the target crossing count. The head began with zero weights for crossings and missing an optional stop. Each observation trained the cost of one crossing to approximately one. The first round had no optional stops and supplied no evidence about their value.

## Walking in Wayfarer Commons

We ran the path engine from the same Wayfarer revision as the 36-hour Commons edition, `b52df02f87ffb42d9ca84b15e22090d98b1ad819`. A fresh simulated avatar joined at the starting place for each trip. The engine supplied the map and movement options, executed each chosen crossing, advanced the study clock through the walk, and returned the arrival at each place. A separate SQLite log recorded every new walk. The study checked the logs against the model's actual choices and the map. All seats and errands were synthetic. The rehearsal used local movement code and an accelerated clock.

We supplied a two-itinerary menu and an optional requested stop. The inputs to the head were the number of crossings and whether the itinerary would miss the stop. During rehearsal it received feedback only for the itinerary it actually walked. Feedback charged one unit per completed crossing and 2.5 units for omitting a requested stop. This exercise supplied that value to the simulator. The learner inferred costs from its feedback. The itinerary generator handled route legality. All choices and optimality comparisons are between the two offered routes.

In each seed the model practiced on 96 trips. We saved and restored its two weights in SQLite and disabled updates for 96 more trips. Every return trip began or ended at the Library. None of the seven return endpoint pairs appeared during training in either direction. Each offered menu was evaluated with and without its requested stop. Across seeds there were 17 distinct practice endpoint pairs. The five seeds visited the same small map and some menus recur.

| Held-out Library trips | Frozen after Gemini | After Commons |
| --- | ---: | ---: |
| Direct delivery, no requested stop | 240/240 | 240/240 |
| Requested stop adds one crossing | 0/80 | 80/80 |
| Requested stop adds two crossings | 0/80 | 80/80 |
| Requested stop adds three crossings | 80/80 | 80/80 |
| All return trips | 320/480 | 480/480 |

Early practice was harder. The learner took the worthwhile two-crossing detour on 7 of 80 rehearsal occasions. At return, it took all 80. The learned missed-stop coefficient ranged from 2.019 to 2.184 across seeds, still below the configured 2.5. Each head placed the decision threshold between two and three crossings. Correct decisions at these integer prices leave the exact price uncertain.

One seed-7 trip began at the listening room. The entry model preferred the three-crossing path through the Drum Circle and the Community Center to the Library. With a stop requested at Blockfields, the returning model took four crossings through the Community Center, Blockfields, and Home Green to the Library. Direct delivery, free navigation, generating itineraries, and social negotiation are different skills. This exercise measured the choice between two itineraries under one convention.

## Architecture and release

| Measure | v17 | v18 |
| --- | ---: | ---: |
| Restorable PyTorch checkpoints per seed | 27 | 29 |
| Trainable scalars across saved checkpoints per seed | 352–353 | 356–357 |
| Frozen scalars / registered buffer values per seed | 16–20 / 1,918 | 16–20 / 1,918 |
| Route-cost head | absent | two inputs, one output, two connections, no bias or hidden layer |
| Historical executive orders / order-one neurons | 3 / 244 | 3 / 244 |
| Historical order-one Q values / gate Q values | 976 / 32 | 976 / 32 |
| Historical benchmark rungs | 96 | 101 |
| SQLite role families per seed / states across all seeds | 113 / 565 | 119 / 595 |

The two saved states of the new head each have two parameters. Each deployed head uses two. The 565 inherited SQLite rows were compared byte for byte with v17. The full package includes all weights, source, recorded walks, and per-seed architecture counts.

## Reproduction

From the extracted full ZIP use `python3 walk_replay.py --seed 7 --trial 0`, then add `--entry` to compare against the first round. Standard Python and SQLite suffice. The package opens offline. Install the bundled native source ZIP into a Python environment with CPU PyTorch and NumPy to retrain. Run `python3 plaza_study.py --states first.jsonl`, then `python3 errand_study.py --first first.jsonl --states second.jsonl`. This reproduces the measured decisions from the captured world receipts. Use `python3 sqlite_audit.py` for a database audit.

To stage new walks from a checkout of the pinned private world revision, run the same errand command with `--world CHECKOUT --store NEW.sqlite --receipts NEW.jsonl`. Use `python3 check_walks.py NEW.sqlite NEW.jsonl second.jsonl` for an independent readback of the resulting 960 walks. The original rehearsal produced 2,513 completed crossings.

From the NeuroMod checkout, run `python study/neuromod2-v18/rebuild.py --check` in the native runtime to verify both rounds and the stored states. The optional Colab ZIP includes a CPU example and an optional full rebuild. [Two-round workflow](../RELEASE-WORKFLOW.md)
