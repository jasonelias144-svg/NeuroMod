# NeuroMod2 v144.0.0 milestone study

**Python requirement.** Use Python 3.11 or newer with SQLite serialization enabled for the evidence router and offline audit. The historical source package declares Python 3.10, but its router uses sqlite3.Connection.deserialize and its audit uses hashlib.file_digest. Both require 3.11 or newer.


This release takes the five trained NeuroMod2 v33 residents directly to Gemini’s v144 origin-interface exercise. The earlier coder, learned switch preferences, resident memories and five ONNX graphs travel with them. Each gains an 833-parameter PyTorch head that decides when to reuse a local answer and when to ask for fresh evidence. The SQLite blackboard stores the resulting decisions by content hash.

[Complete offline model with frozen Qwen](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v144.0.0-study/NeuroMod2-v144.0.0-with-Qwen-full.zip) · [Smaller complete native release](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v144.0.0-study/NeuroMod2-v144.0.0-full.zip)

## What can be reproduced from Gemini’s milestone

Rungs 733–737 revisit four early ideas. A specialist accepts a common message, a low-confidence result can call on peers, a supervisor stores inspectable evidence by reference, and feedback changes subsequent routing. The supplied confidence exercise teaches its positives with eight consistently high signals and its negatives with eight consistently low signals. In the source, the emitted inside kernel is a literal Python template. A passing emission test establishes reproducible generation and execution of that template.

The main ZIP has 712 files. The public reference preserves 711 members byte-for-byte. The original ZIP with all 712 is preserved in Jason’s private file archive and the owner-private Open Inquiry source record. Its digest and the digest of the omitted project conversation archive are in source-inventory.json. The complete downloadable native model uses the public reference. The separate Judan and Misc source packages stay in their original private archive.

The supplied certificate records 74/74 passes. Running the specified suite from an expanded scratch copy gave 72/74. The v90 parity suite missed its 2× timing threshold on the first run (1.696×); its three standalone retries passed. The v144 capstone stopped while loading the predecessor transformer. Its 94-expert NPZ and the Judan MLP checkpoint are absent. Replaying the v144 small adapter reproduced all six tensors exactly. The archived MLP precision report marks FP32 parity as failed while recording full top-token agreement on its sample. The sampled router telemetry assigns nonzero usage to five of its 95 experts.

The companion milestone database contains 955 mirrored sources and 3,495 knowledge nodes. The portable Judan kernel contains the same number of nodes and 699 edges. All 92 stored adapter payload checksums verified. The capstone includes 86 named heads in its parameter total. The later Stage 1 Judan patch also matches its recorded digest; applying it requires the exact Stage 0 transformer checkpoint. None of those counts produce the missing large weights. [Original replay](original-replay.json) · [Artifact inspection](original-inventory.json) · [Archived capstone report](original-reported.json)

## Native training and transfer

The first round uses the same eight-column data generator as Gemini. Each resident trains its head on 48 examples and takes an independent 48-example test. The five residents went from 120/240 to 240/240. All coded predictions on the inherited 1,024-window retention set per resident kept the same logit bytes through both rounds.

In a pinned local Wayfarer workbench, the residents first measure two matching circuits, then receive a revised circuit with per-switch freshness signals. They must decide whether cached results suffice or whether the changed switches deserve a new measurement. The second round trains on two truth tables and tests on six different ones. The desk's previous v33 learning determines the order of probes. Supervised labels tell the learner that outstanding revisions warrant fresh evidence. This is a short training rehearsal, separate from the hosted Commons.

| Policy | Correct decisions / 330 | False accepts | Fresh switch measurements |
|---|---:|---:|---:|
| Always reuse the cache | 150 | 180 | 0 |
| Resident before Commons calibration | 150 | 180 | 0 |
| Resident after Commons calibration | 330 | 0 | 336 |
| Always check flagged switches | 330 | 0 | 336 |

The new policy matched the simple rule and retained 240/240 on the first course. In a third condition a circuit changed while its freshness flags still said everything was current. The policy accepted all 30 stale answers. An independent four-switch measurement detected all 30 changes. The exercise identifies a real boundary: learning when to escalate depends on the quality of the signals used to decide. [Course](course.json) · [Commons](commons.json) · [Unmarked changes](blind.json)

## Architecture

| Per resident, except database totals | v33 | v144 native bridge |
|---|---:|---:|
| Coder hidden layers × width | 2 × 1,152 | 2 × 1,152 |
| Coder parameters | 3,271,936 | 3,271,936 |
| Active parameters including director and resident heads | 3,275,493 | 3,276,326 |
| New router parameters trained this edition | — | 833 |
| Saved model states, all residents | 1,030 | 1,040 |
| Distinct tensor blobs, all residents | 312 | 372 |
| Tier memory entries, all residents | 735 | 735 |
| New shared evidence records | — | 330 |

Gemini’s separate reference model reports 171,803,124 transformer parameters, 242,349,952 coder parameters and 567,503 parameters in its 86 heads. This totals 414,720,579. The native extension carries v33 directly into these two courses. It makes no reconstruction claim for the 110 intervening releases. [Architecture inventory](architecture.json)

## Offline use

Extract the downloaded ZIP, enter the NeuroMod2-v144.0.0 folder and run the following with Python 3.11+, NumPy and CPU PyTorch already installed. The native edition needs no hosted service. The parent.zip file already contains the trained inherited SQLite model, tier memories and ONNX graphs. The larger edition also contains the frozen Qwen collaborator and tokenizer. The separate resident.sqlite holds full weights for both router checkpoints and the blackboard.

```sh
python -I -S audit.py
python -m pip install --no-index --no-deps --no-build-isolation ./NeuroMod2-v144.0.0.zip
python -m neuromod2.origin --seed 7 --signals 1 1 0 1 1 1 1 1
python validate.py parent.zip resident.sqlite
```

To replay from the saved parent on a new database, run the following in that directory. Supply the original pinned Wayfarer checkout to commons.py or blind.py with the optional --world argument and a new receipt filename for a fresh live run. Replay consumes the existing observation ledger.

```sh
python course.py parent.zip replay.sqlite new-course.json
python commons.py parent.zip replay.sqlite commons-receipts.jsonl new-commons.json
python blind.py parent.zip replay.sqlite blind-receipts.jsonl new-blind.json
```

The original suites, app source and optional notebook are available from the v144 branch. The generic release certificate uses timings that vary between machines. The package hashes and native correctness results are checked separately.
