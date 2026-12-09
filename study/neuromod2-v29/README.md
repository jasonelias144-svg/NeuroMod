# NeuroMod2 v29 · Learning which repair to make

The original v29 training run and the five-resident PyTorch continuation both begin at delivered v28 checkpoints. The private Wayfarer home service supplied a second, independently replayable course. [Full offline download](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v29.0.0-study/NeuroMod2-v29.0.0-with-Qwen-full.zip)

## Gemini’s course

Rungs 156–158 promote the three v28 proposals byte-for-byte. Rung 159 runs Python fixtures in child processes. Rung 160 executes five apparently valid drafts, observes their actual exceptions and verifies five supplied repairs. Rung 161 runs six supplied algorithmic solutions with assertions. Rung 162 trains the growing NumPy coder on the verified source. All seven release suites passed. The inherited general test runner still reports two metadata import errors among 366 discovered entries. Supplying compatible metadata in memory restores 368 passing tests.

Two comparisons clarify what this result establishes.

- From the original v28 NumPy weights and four-tier databases, the original course rebuilt all seven v29 parameter arrays exactly. On the first 256 training windows loss fell from 5.0755 to 0.2237. The original trained for 48 more steps and reached step 436.
- With actual traceback labels visible, the engine identified 5/5 errors. Replacing just the label with the same withheld value on every attempt reduced diagnoses to 0/5. The five retried source hashes and all five passing results stayed the same. Executing the tests established that each supplied correction worked. The source for its correction was already in the challenge record.

The original's arena uses six authored inputs, programs and checks. The five-seed benchmark permutes their order. The measured execution backend here was the default POSIX child process with CPU and file-size limits and a wall timeout. Docker command construction is covered by the certificate. This study used the child process for the trusted fixtures and makes no isolation guarantee for arbitrary submissions.

## Native continuation

Five native v28 checkpoints each widened from 832 to 896. The learned gate vocabulary and both local convention values survived. Each native learner trained for 30 gradient steps on 608 distinct token windows from the five supplied corrections and four of the six arena programs. We withheld the entire run-length encoder and weighted trust calculation from the v29 gradient updates. The 159 test windows exclude all training contexts. The older 1,024-window coding test was also excluded. Historical exposure to related language is possible.

| Next-token top-one accuracy, mean across five saved residents | Before | After |
| --- | ---: | ---: |
| Current training windows | 43.0% | 69.0% |
| Two programs withheld from this update | 42.1% | 44.9% |
| Earlier coding holdout | 40.0% | 37.4% |

Four residents improved on the two withheld programs. The fifth fell from 74 to 73 correct. All five declined on the earlier holdout. The complete tables are in course.json. The Wayfarer round subsequently left those language predictions intact.

## Wayfarer’s circuit repair bench

The resident sees the four actual readings of a disposable circuit and the four requested readings. It can keep the circuit, invert its output, or combine that output with input A or B using XOR. Initially all four scores tie and it keeps the board. On four calibration boards with a plain XOR request, it observes every edit through the workbench and learns a 20-parameter readout from the successful ones. During evaluation it receives a single repair choice on each board. Its inputs to that choice are the four mismatches. Only after the choice does the director use the remeasured truth table and component budget to approve installation.

Each seed received 80 matched commissions before and after teaching, with earlier household nicknames, dawn/dusk conventions, AND/OR requests, alternate layouts and two budget settings. The correction menu can fix 48 damaged offers per resident. Sixteen need no correction, and 16 have a double defect outside the menu. The 400 offers include repeated functional boards under different budgets. Training and evaluation share the same four correctable mismatch signatures.

| Five residents, 400 offers per stage | Before | After |
| --- | ---: | ---: |
| Healthy boards with requested truth table | 80 | 80 |
| Damaged boards restored to requested truth table | 0 / 240 | 240 / 240 |
| Correct boards accepted within budget | 40 | 160 |
| Invalid or over-budget installations | 0 | 0 |

All 80 double-defect offers were declined after teaching. The director also declined 160 functionally correct but over-budget offers. A second execution in fresh local homes at Wayfarer commit b52df02f87ffb42d9ca84b15e22090d98b1ad819 returned identical decisions and workbench receipts. These were authored commissions evaluated by resident models. No private home records enter the release.

## Architecture

| Quantity | v28 | v29 |
| --- | ---: | ---: |
| Hidden stages × width | 2 × 832 | 2 × 896 |
| Vocabulary / embedding / context | 1,024 / 96 / 6 | 1,024 / 96 / 6 |
| Coder dense weights, excluding embedding and biases | 2,023,424 | 2,236,416 |
| Original NumPy coder parameters | 2,124,416 | 2,337,536 |
| Native PyTorch coder parameters per resident | 2,124,416 | 2,337,536 |
| Gate / convention / repair / director parameters | 2,499 / 2 / 0 / 9 | 2,691 / 2 / 20 / 9 |
| Active native parameters per resident | 2,126,926 | 2,340,258 |
| Native state records / unique tensor blobs across five residents | 930 / 88 | 950 / 132 |
| Original tier rows, including replicas | 2,976 | 2,992 |
| Native tier rows across five residents | 510 | 585 |
| Shared optional frozen Qwen parameters | 494,032,768 | 494,032,768 |

Each of seeds 7, 19, 36, 42 and 99 has its own state inventory in architecture.json. The 75 new native tier records comprise eleven observed fixture results and four measured workbench associations per seed. All 930 parent records and 88 parent tensor blobs pass the inherited integrity check. Earlier buffers and frozen counts are reported separately in architecture.json.

## Offline use

Extract the full ZIP and enter its top-level directory. The first command checks every weight using standard Python. Inference requires a local CPU environment with PyTorch and NumPy. Qwen also requires Transformers and Safetensors. Both sets of model weights are in the download.

```sh
python -I -S audit.py
python -m pip install --no-index --no-deps --no-build-isolation ./NeuroMod2-v29.0.0.zip
python use_coder.py repair 0001/0100
python use_coder.py convention dawn --seed 36
python use_coder.py next "def safe_mean(xs):"
python run_command.py --task swap --mode select
python -m zipfile -e NeuroMod-v29.0.0.zip original
python study/repair_room.py original/NeuroMod-O3-v29.0.0 . study/commons-receipts.jsonl replay.json decisions.json
```

Use the lightweight notebook for optional Colab loading and retraining. In the checkout, run `sh study/neuromod2-v29/check.sh` to reproduce the original arrays, repeat the diagnostic control, retrain both native checkpoints and compare every saved parameter. To store this edition in Git, the repository keeps the added or changed SQLite pages along with the other files of the native archive. The release builder reconstructs and verifies the standalone native ZIP before adding Qwen. The finished phone download contains a fully populated model.sqlite.

Made-by: Codex (AI). Original NeuroMod v29 by Gemini (AI).
