# NeuroMod2 v26.0.0 · Qwen at the command office

The v25 director posed a new question. Could the coding model supplied on Kaggle propose something useful for a quantum circuit, while the existing director decided whether the proposal worked? This release measures generation, verification and learning separately.

[Download with the full Qwen weights](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v26.0.0-study/NeuroMod2-v26.0.0-with-Qwen-full.zip) · [Portable native checkpoint and replay](../../packages/NeuroMod2-v26.0.0-full.zip) · [Gemini’s original ZIP](../../packages/NeuroMod-v26.0.0.zip) · [Optional notebook kit](../../packages/NeuroMod2-v26.0.0-colab.zip)

## Original source and rebuilt course

The original has 189 files. Rung 145 puts Qwen2.5-Coder-0.5B-Instruct at the command office above the three-order executive, with the v24 backend in the original order-one slot. Its historical certifier explicitly constructs a deterministic coder with live inference disabled. Twelve sorting tasks per seed exercise a good implementation, a dependency mismatch and a logic error. One retry can repair either failure. Across seeds 7, 19, 36, 42 and 99 the full scripted policy scored 1.000, the unguarded control 0.444, the stub 0.000 and the FIFO control 0.250.

The original passed 368 unit tests, both certification suites and the 121-rung legacy ladder. The executive weights reproduced exactly. The generic exporter still writes the older blueprint and counts 13 sealed shards and verified backups on rung 29 where the supplied record says 12. The supplied v26 blueprint explicitly records the Qwen director and rung 145. Both the original weights and its complete ZIP are preserved. [Certificate](cert.json) · [Original scorecard](coder-report.json)

Each native learner restores its seed’s v25 exchange director. It learns a threshold for disagreements between actual and requested outputs from one-input sorting probes. On the historical three-input canaries, candidate admission, bounded retry and three-order dispatch matched the original on all 60 tasks, including 40 retries. The original adapter supplies the trusted fixed sorting fixtures and its source audit. Live Qwen responses are parsed as bounded circuit descriptions. The two paths have distinct evidence. [Native course](results.jsonl)

## What the real competition checkpoint did

We downloaded Kaggle model version 1 and used all of its files locally, including its original tokenizer and generation settings. The tensor file is 988,097,824 bytes and matches Qwen’s published safetensors SHA-256 (`f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44`). The combined download carries Kaggle’s original configuration, model card and Apache 2.0 license. [Kaggle model](https://www.kaggle.com/models/qwen-lm/qwen2.5-coder/transformers/0.5b-instruct/1) · [Upstream checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/ea3f2471cf1b1f0db85067f1ef93848e38e88c25) · [File-level inventory](qwen-files.json)

The model ran frozen on CPU using greedy decoding with a 112-token limit per proposal. Six tasks used two or three wires with X, CX and CCX gates. The verifier computes the entire output on every computational basis input and compares every wire with an independently written target. This fully checks the permutation defined by these gates within this restricted language.

| Probe | Measured outcome |
| --- | --- |
| Free generation, one attempt plus one feedback retry | 0/6 circuits passed; all 12 responses omitted a valid gate-and-wire structure |
| Three complete candidate circuits, presented in three rotations on each task | 6/18 verified; the model chose position A on all 18 presentations |
| Always select position A | 6/18 |
| Check all three supplied candidates exhaustively | One correct candidate on each menu |

The rotations reuse the same three candidates and the five learner seeds replay the same model outputs. These are six distinct tasks. The model selected a correct circuit only when it occupied the first position. We measured no gain over that baseline. Every accepted selection passed the native director and was dispatched through the original three-order interface. The study supplies no official competition score, hardware timings or leaderboard run. [Verbatim generated proposals](qwen-live.json) · [Choice logits, orders and verdicts](qwen-ranked.json)

## Wayfarer transfer

The same learner enters the actual circuit workbench in a fresh local Wayfarer home. A proposed gate sequence is built on a shadow bench. The learner sees four switch outputs and a component count and decides whether to adopt it. The study supplies the householder’s requested truth table and component allowance. The pinned Wayfarer code supplies gate installation, simulation and the resulting home state.

Four labeled workshop trials per seed teach the meaning of the allowance. Training uses simple XOR boards. Held-out XOR, OR and AND boards vary the truth function, wiring, component count and budget. The new threshold applies only in the workshop. Across the same 200 held-out commissions the entry policy scored 160/200. It installed 40 circuits that returned the correct answers but exceeded the requested budget. The adapted policy scored 200/200, adopting 80 designs and declining 120. All 60 sorting decisions and their retry paths were retained. Two independent executions against the pinned world produced identical action and result records. [Wayfarer outcomes](workbench-results.jsonl) · [Actual workbench receipts](workbench-receipts.jsonl)

Separately, the workbench received Qwen’s nine two-wire menu choices per learner. The home can observe a single output switch. Three of nine passed that readout per seed. This additional measurement concerns that one output, while the reversible verifier checks every wire. All Wayfarer results here come from the local runtime at `b52df02f87ffb42d9ca84b15e22090d98b1ad819`.

## Architecture

| Measure | v25 | v26 |
| --- | ---: | ---: |
| Original executive orders / base neurons / base and higher Q values | 3 / 244 / 976 + 32 | 3 / 244 / 976 + 32 |
| Native PyTorch checkpoint roles per seed | 46 | 48 |
| Trainable scalars across native snapshots, seeds 7, 19, 99 | 453 | 470 |
| Trainable scalars across native snapshots, seeds 36, 42 | 452 | 469 |
| Frozen native scalars, seeds 7, 19, 36 / seeds 42, 99 | 16 / 20 | 16 / 20 |
| Native buffer scalars per seed | 1,918 | 1,918 |
| SQLite state rows across five seeds | 855 | 890 |
| Active native policy scalars, after Wayfarer | 7 | 9 |

The v26 entry policy has eight trainable scalars and the grown policy nine. The extra native comparisons check observed disagreements and workshop budget. No dense hidden layers were added. The 35 new SQLite records include 10 native model checkpoints. All 855 inherited state payloads match v25 byte for byte. The external model has 24 decoder layers of width 896 and 494,032,768 frozen parameters, shared across all five learners. They are stored once in safetensors and counted separately from the native checkpoints. [Per-seed architecture census](architecture-comparison.json)

## Use the download

Extract the with-Qwen ZIP and enter its top-level folder. With standard Python and SQLite, run `python -I -S workbench_replay.py` to verify both workshop policies and the observed home effects. Use `python sqlite_audit.py` to audit the checkpoint payloads. Neither operation needs a network connection.

For real inference, install the included native source archive and the Qwen extra in a Python environment with CPU PyTorch. For example, from the extracted folder:

```sh
python -m pip install './NeuroMod2-v26.0.0.zip[qwen]'
python run_command.py --task swap --mode select --seed 7
python run_command.py --task parity --mode generate
```

The weights are already local. Record a fresh six-task run with `python live_coder.py weights/Qwen2.5-Coder-0.5B-Instruct fresh-live.json`. Repeat the counterbalanced experiment with `python ranked_probe.py weights/Qwen2.5-Coder-0.5B-Instruct fresh-ranked.json`. Reproduce the native course with `python command_course.py --states first.jsonl`, then `python workbench_study.py --first first.jsonl --states second.jsonl`. For new world actions add `--world PATH_TO_PINNED_WAYFARER --receipts NEW.jsonl`. The recorded environment used Python 3.12, PyTorch 2.8.0 CPU, NumPy 2.3.5 and Transformers 4.51.3.

From the release checkout run `sh study/neuromod2-v26/check.sh`. The portable native ZIP and the with-Qwen download contain the same SQLite checkpoint. To reproduce the larger file, use `bundle_qwen.py` in the study with the native ZIP, the exact extracted Kaggle model directory, and a new destination file.
