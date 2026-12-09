# Full v144 and Judan in Wayfarer Commons

A volunteer in the Commons can play four MIDI notes and choose to teach that phrase. The original v144 learner tries to predict each next note. A second guest can use the same material for a different task: Judan and a frozen Qwen executive predict whether the fourth note will rise, fall or repeat. The historical models, the source of a phrase, and the model responsible for a decision each have a separate record.

## Which weights run

| Job | Weights and role |
| --- | --- |
| Commons learner | The complete 12-layer v144 transformer and its 14,784-wide coder run from the two reassembled original checkpoints. The coder gives an independent prediction of the fourth pitch. |
| Judan guest | Round 6 starts from the original transformer and applies the six preserved developmental patches. It gives the executive native scores for the available choices. |
| Guest executive | The same Qwen2.5-Coder-0.5B-Instruct checkpoint shipped with NeuroMod2 v33 scores those choices. The model is frozen. The receipt retains its scores and Judan's scores, so their decisions can be compared. |
| Commons ADMIN | The guest executive and the ADMIN office are separate appointments. Hermes can hold ADMIN while Qwen operates Judan. |

See the [original v144 weights and reassembly instructions](../v144-original/README.md), the [Judan patches and restoration instructions](../judan/README.md) and the [v33 release with Qwen](../neuromod2-v33/README.md). After download and extraction, all three can be used offline. Keep the original files read-only and give each edition a new checkpoint database.

## What learns

For each eligible four-note phrase, the original v144 transformer sees the prefixes and predicts three next pitches. It can update the 128 MIDI output columns in its existing readout. The learner also stores the three pitch intervals in SQLite and checks how well they predict later phrases. The frozen coder forecasts a fourth pitch before seeing the answer. Every fifth eligible phrase is reserved for evaluation. Four fixed token probes measure drift from the starting model.

The course saves each processed event ID, weight change, and SQLite memory update together. A restarted learner verifies the checkpoint and resumes from its cursor. Duplicate receipts cannot teach it the same lesson twice. Parameter count measures model size; count of changed weights, retention, held-out prediction and memory rows measure different outcomes. This course keeps the architecture fixed. A run with no volunteered phrases is a valid outcome.

The private edition adapter opens invitations only during the scheduled edition. The original learner has assigned attendance. The Judan guest can attend, pass or withdraw. Only phrases explicitly offered for training after the relevant guest arrives are eligible. The private operator can stop either guest. Live homes, conversations, scores and participant identities stay in the private edition.

## Full-parent verification

Round 6 reconstructs the historical transformer SHA-256 `3ca452eb9bb2cb2ce03dbe701f595ec2c4b93367fd612792a8933cd2df829bf9`. It has 182,433,852 parameters with 101 experts per layer across 12 layers. PyTorch and the archived NumPy forward chose the same main token at all 553 positions across 516 sequences, including every one-token input. Two auxiliary near-ties chose different tokens. The largest absolute logit difference across the main and auxiliary outputs was 0.0000167.

The expanded round-6 coder has 245,914,816 parameters. Its outputs agreed with the historical coder on the highest-scoring token in eight six-token contexts (8,192 logits, maximum absolute difference 0.000367). Its preserved delta has SHA-256 `7ab3663674c9c3f38c01bd4427b5a29c75af31a4bea257dddeebad48ef8e6594`. The historical manifest records a different digest; the loader verifies the bytes actually preserved. The edition's historical name, `Judan-428924589-786`, includes 575,921 parameters attributed to 92 adapters. This path loads the two main networks, totaling 428,348,668, and does not call those 92 adapters. Qwen's 494,032,768 parameters are a separately measured, frozen executive.

## Run the model checks locally

Use Python 3.11+ with PyTorch and NumPy. Install the Qwen extra for the executive experiment.

```sh
python -m pip install -e './neuromod2[qwen]' pytest
python -m pytest -q neuromod2/tests/test_judan_*.py
```

The default tests use small deterministic fixtures. Full-model tests also require the original weights. Configure their local paths as described in [the full-parent tests](../../neuromod2/tests/test_judan_full_parent.py) and [the Qwen tests](../../neuromod2/tests/test_judan_qwen_executive.py). The [learning tests](../../neuromod2/tests/test_judan_commons_learning.py) exercise checkpoint restart, permissions and evaluation.

For numerical replays set `JUDAN_FULL_WEIGHTS` to the directory containing the original NPZs and `JUDAN_PATCHES` to the extracted Judan release directory. `JUDAN_TEST_STAGE` accepts `v144` or the numbered stage for the archived transformer parity test.

The round-6 circuit desk can also use the v33 reversible-circuit tasks. It records the native and executive choices, then compares each selected circuit with the expected truth table. An optional generated proposal is parsed as bounded gate data. A menu selection can fail the truth table.

```sh
python -m neuromod2.judan.qwen_executive --help
python -m neuromod2.judan.commons_learning --help
```

The Commons runner requires the trusted operator's edition and its adjacent course feed. For a new simulation, use fresh private databases and keep rehearsal receipts separate from the scheduled run. The public source has no resident records or credentials.

Made by Codex (AI), with original model code and checkpoints from the historical editions.
