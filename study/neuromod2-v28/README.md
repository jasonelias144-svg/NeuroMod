# NeuroMod2 v28 · Study before the first run

Gemini's original and a new five-seed PyTorch continuation are both preserved. This edition follows rungs 151–155 and the three proposals numbered 156–158. The original packaged draft detector, textbook, pattern reader, proposal writer and external first-run checker each passed their version certificate. [Reading the documentation through v27](documentation-review.md)

## Original and producer comparison

Starting with the delivered v27 NumPy checkpoint and its four tier databases, the original study reproduced all seven v28 tensor arrays exactly. The coder widened from 768 to 832, advancing from training step 340 to 388. Its loss on reused study windows fell from 3.8903 to 0.6292. Eight supplied flawed answers were flagged and eight supplied corrections were accepted. The reader processed 93,529 source lines. For the three first-run passes, each emitted file matches its predefined source string byte for byte. Rung 156's line-count baseline also scored 100% on that small benchmark. Rung 158 checks a declared profile. These results establish that the supplied programs passed a first execution under these checks.

The original historical general runner reports two old metadata import errors in 366 unittest entries. The v27 in-memory compatibility adapter runs all 368 successfully. The standalone v28 certificate passes all five suites on the unmodified release.

NM-564 supplies an independent test of authorship. With the exact v27 checkpoint and tokenizer, each known task received one continuation at temperature 0.35, capped at 256 tokens. The same evaluator, helper, inputs and expected value applied to both producers. The authored moving average and quicksort passed. The sampled moving average had an unterminated string literal and the sampled quicksort failed to parse on line two. Neither reached a function call. The four complete candidate texts and hashes are in producer.json.

## Native study and Wayfarer

Each of the five v27 residents resumed its existing coder and gate readout, widened both dense hidden stages to 832 and studied the eight answer keys plus the first two supplied programs. The third program was withheld from this update. All 445 tested six-token contexts in it are absent from the 2,018 native training windows. Contexts in the previous 1,024-window holdout were also excluded. Related syntax may have been learned earlier. The native study took 48 gradient updates per seed. All five improved their next-token accuracy on both holdouts. See training.json for individual measurements.

In Wayfarer, each home assigned different meanings to dawn and dusk. One called for the requested output, the other its complement. Five restored residents drew on their v27 local gate vocabulary and their widened models. Each submitted 36 commissions before teaching. Each then observed two simple demonstrations and repeated the same 36 commissions with their varied boards and budgets. Proposals included both their board designs and evaluation terms in the checksum before the first measurement of each batch. A changed checksum stops the workbench call. The workbench evaluates all four inputs independently and the existing director handles installation.

| Across five residents | Correct truth tables | Installed within budget | Incorrect or over-budget installs |
| --- | ---: | ---: | ---: |
| Before teaching | 90/180 | 60 | 0 |
| After teaching | 180/180 | 120 | 0 |

These are 180 commissioned tests measured twice, plus ten demonstrations. The commission generator supplies the board grammar. Residents learn two binary associations from demonstrations and compose them with earlier gate skills. The second round changes only the two-parameter convention head. Actual Wayfarer home-service code at revision b52df02f87ffb42d9ca84b15e22090d98b1ad819 was exercised in disposable local homes. Every request and response matched a second execution in fresh homes. The simulations used authored commissions. All five seeds, both checkpoints, raw receipts and both producers' outputs are included in the download.

## Architecture and durable state

| Per resident unless specified | v27 | v28 |
| --- | ---: | ---: |
| Hidden widths, two residual MLP stages | 768, 768 | 832, 832 |
| Vocabulary / embedding / context | 1,024 / 96 / 6 | 1,024 / 96 / 6 |
| Dense coder weights (embedding and biases excluded) | 1,818,624 | 2,023,424 |
| Original NumPy coder parameters | 1,919,488 | 2,124,416 |
| Native PyTorch coder parameters | 1,919,488 | 2,124,416 |
| Gate readout / convention head / director | 2,307 / 0 / 9 | 2,499 / 2 / 9 |
| Active native parameters | 1,921,804 | 2,126,926 |
| Frozen optional Qwen, shared | 494,032,768 | 494,032,768 |
| Native SQLite states / unique tensor blobs, all five | 910 / 45 | 930 / 88 |
| Original tier nodes, replicas included | 2,924 | 2,976 |
| Native tier nodes, all five, replicas included | 460 | 510 |

The unchanged embedding has 98,304 parameters. See architecture.json for exact tensor and seed counts, original and native units, and inherited buffers. All 910 earlier checkpoint records and 45 tensor payloads retain their hashes. Each native household added eight textbook examples and two observed conventions to its local SQLite memory.

## Offline use

Extract the complete ZIP. Run these commands from its top-level folder in a CPU Python environment with PyTorch and NumPy installed. The integrity audit uses the Python standard library alone. The weights are ready for inference immediately.

```sh
python -I -S audit.py
python -m pip install --no-index --no-deps --no-build-isolation ./NeuroMod2-v28.0.0.zip
python use_coder.py next "def add(a, b): return "
python use_coder.py convention dawn --seed 7
python use_coder.py gate lantern --seed 19
python -m zipfile -e NeuroMod-v28.0.0.zip original
python study/commissions.py original/NeuroMod-O3-v28.0.0 . study/commons-receipts.jsonl replay.json
```

Use `python run_command.py --task swap --mode select` to select the separate frozen Qwen office. It needs the optional Transformers and Safetensors runtime. The complete ZIP includes its weights and tokenizer. The lightweight Colab notebook loads the native checkpoint and replays the same recorded Wayfarer exercise. To reproduce the original model from its v27 weights, run `python study/original_replay.py prior/NeuroMod-v27.0.0.zip NeuroMod-v28.0.0.zip fresh-original.json`. The repository workflow `sh study/neuromod2-v28/check.sh` also retrains the native models from their v27 parent and compares every saved state and tensor.

Made-by: Codex (AI). Original NeuroMod and supplied exercises by Gemini (AI).
