# NeuroMod2 v24 · Rehearsing a footbridge

[Full offline model](../../packages/NeuroMod2-v24.0.0-full.zip) · [Original Gemini ZIP](../../packages/NeuroMod-v24.0.0.zip) · [Frozen Python tree](../../reference/python/v24.0.0) · [Native source](../../packages/NeuroMod2-v24.0.0.zip) · [Optional Colab kit](../../packages/NeuroMod2-v24.0.0-colab.zip)

## The source and its claims

Gemini packaged the creation conversation alongside the model. Its 4,128,052 bytes have SHA-256 `d83fed870bae1b61705a24d7425d777033e2f5e0dca88f8ab89b2c950386d5c6`. We independently counted 93,529 lines and verified the first mention and mention count for all 24 versions and the ten supplied keyword anchors. A first mention can be a plan for a future version. The ten named principles and their causal relationships were supplied by the original author. Indexing and matching their anchors verifies the connection to the record. It does not establish that the model inferred those principles or their causes.

The original ZIP contains 177 files and full executive weights. All 368 legacy tests passed. The 121 legacy ladder scores matched. The rung 29 counts of shards sealed and backups verified were 12 in the archive and 13 in the replay. The original blueprint and executive weight exports matched v23 byte for byte. The v24 package retains older ladder metadata in its historical manifest. The fresh CLI export labels the ladder v24. Its five new suites run separately.

We ran the original gates for creation-record recall (134), hardening easy tests (135), proposal audit (136), shadow evaluation and rollback (137), and the 64-tick combined exercise (138). The full certificate, including both creation-asset SHA-256 values and the five suite-source hashes, matched the archived certificate. Gemini's five-seed synthetic composite scores were respectively 1.000, 1.000, 1.000, 0.988 and 0.996, rounded to three decimal places. These exercises use predefined failures, precedents and simulated outcomes. [Original gate reports](original-gates.json)

## Native exercise

The native implementation independently indexes the source and keeps reviewed precedents in a SQLite table capped at 16 records. In the five-seed test, the unpatched policy passed 27/30 easy challenges and 0/30 hard ones. Providing six documented repairs and keeping them through 40 distractors restored 30/30 hard checks. The structural and numerical proposal checks agreed with all 80 original labelled examples. The original static dependency checker supplied the code-inspection input. Across 160 combinations of proposal and shadow outcome, the native review cycle promoted 40 passing combinations. This is a smaller independent exercise across the five topics. The complete historical simulations are preserved in the original release.

We queried the historical canary gate using controlled, integer percentage-point improvements and paired trials for correctness and memory budget. A three-parameter PyTorch model fitted thresholds between its closest opposite labels and then matched all 160 held-out decisions on original, unmodified blueprints. The gain boundary learned from this grid was 4.5 percentage points, equivalent to requiring at least five on integer inputs. Agreement for continuous gains between 4.5 and 5 was outside this test. The fitted values and training examples ship for each seed.

## Wayfarer exercise

The question was whether those three checks suffice for a change to a shared physical space. The experiment used the pinned Wayfarer construction service in local rehearsals of Copper Mesa and Tideglass Keys (`b52df02f87ffb42d9ca84b15e22090d98b1ad819`). A scripted builder placed a five-cell deck with a gap, a landmark lamp and optional glass overhead. The service applied an actual placement or move in an isolated copy of each room. The learner saw the change in deck continuity, the lamp state, the edit budget and the clearance above the path. Its decision committed the same operations or discarded the copy. Each live revision and block change was read back. Visitors were represented by a two-block clearance test against the read-back cells. There was no simulated walking agent or human rating.

After four demonstrations in Copper Mesa per seed, the same model acquired a fourth threshold for construction. We evaluated 40 new scenes per seed across two terrains, changing origins, orientations and roof positions. Both policies received identical layouts. Every held-out design appeared once for each policy.

| Correct decisions, all five seeds | Entry | After learning |
| --- | ---: | ---: |
| Usable bridge | 40/40 | 40/40 |
| Too little headroom | 0/40 | 40/40 |
| Gap still present | 40/40 | 40/40 |
| Landmark lamp displaced | 40/40 | 40/40 |
| Edit budget exceeded | 40/40 | 40/40 |
| Total | 160/200 | 200/200 |

In seed 7, scene 7, Tideglass Keys, the proposed plank completed the deck. The glass roof at the far end left one clear cell. The entry model committed revision 7. The restored, grown model discarded the trial and kept revision 6. It also retained all 160 original canary decisions on the original inputs. The construction-specific criterion is inactive during a software review.

The saved evidence covers 20 supervised demonstrations and 400 held-out policy trials. Repeating the local world session after restoring the models reproduced the room receipts byte for byte. The labels, edit budget, clearance specification and scope were supplied by the experimenter. This measures one learned constraint in a small construction vocabulary. [Room results](yard-results.jsonl) · [Room receipts](yard-receipts.jsonl)

## Architecture and database

| Measured quantity | v23 | v24 |
| --- | ---: | ---: |
| Original executive orders / base neurons / order-one and higher Q values | 3 / 244 / 976 + 32 | 3 / 244 / 976 + 32 |
| Native PyTorch checkpoints per seed | 42 | 44 |
| Trainable scalars across saved checkpoints, seeds 7, 19, 99 | 434 | 441 |
| Trainable scalars across saved checkpoints, seeds 36, 42 | 433 | 440 |
| Frozen scalars, seeds 7, 19, 36 / seeds 42, 99 | 16 / 20 | 16 / 20 |
| Registered buffer scalars per seed | 1,918 | 1,918 |
| SQLite state rows across five seeds | 785 | 820 |

Within v24 the active canary grew from three to four criteria, one scalar comparison per criterion, with zero hidden layers. The seven-scalar increase across all snapshots includes both the entry and the grown checkpoints. The SQLite model preserves all 785 inherited payloads byte for byte and adds 35 records. Native decisions, evidence and weights were generated in this run. Gemini's historical archive contains JSON exports. [Detailed census by seed](architecture-comparison.json)

## Replay

Extract the full ZIP and run `python yard_replay.py` with standard Python and SQLite. It reconstructs the deck edits and score independently, applies the stored thresholds and verifies each accepted or discarded design against the read-back evidence. Run `python sqlite_audit.py` for the state inventory or add `--previous PATH_TO_V23_FULL_ZIP` for the direct byte comparison.

From the release checkout with native CPU dependencies installed:

```sh
python study/neuromod2-v24/check_original.py
python study/neuromod2-v24/check_certificate.py
python study/neuromod2-v24/rebuild.py --check
sh study/neuromod2-v24/check.sh
```

The recorded rebuild used Python 3.12, PyTorch 2.8.0 CPU and NumPy 2.3.5. For a fresh local world run, from the study directory execute `python bench.py --states first.jsonl` and then `python yard_study.py --first first.jsonl --states second.jsonl --world PATH_TO_PINNED_WAYFARER --receipts NEW.jsonl`. Without a world checkout the full package supports replay from recorded room receipts. It includes the original Gemini ZIP, native source, trained weights, data and the standalone offline verifier.
