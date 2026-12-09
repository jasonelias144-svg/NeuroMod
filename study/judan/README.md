# Judan in PyTorch

**Archive update, December 9, 2026.** The [original v144 full-weight edition](../v144-original/README.md) now supplies the 95-expert transformer and 14,784-wide coder parents. The results below record the files and tests available in this earlier study.

This is a preservation and inference port of seven historical Gemini packages. Jason requested a simple textual interface. The earlier green JUDAN-DOS page was a one-response visual sketch and supplies none of the behavioral specifications or model outputs in this study.

[Download the complete offline recovery suite](https://github.com/jasonelias144-svg/NeuroMod/releases/download/judan-pytorch-20261209/Judan-PyTorch-all-seven.zip). Every recoverable weight used here is included. Install Python 3.10+, CPU PyTorch and NumPy once. Inference, restoration and comparisons then run locally.

After extraction:

```sh
python run.py --stage 0 tokens 1
python run.py --stage 6 tokens 1
python run.py --stage 6 export-state my-round-6.pt
python run.py --stage 6 head 91 0.5 0.2 0 -0.15 0.1 0 0.04 0 0 0 0.5 0.8 1 0 0.588 0.4
OPENBLAS_NUM_THREADS=1 python study/judan/verify.py --all-tokens
python study/judan/restore.py 6 my-round-6-source
```

The tokens command accepts original BPE IDs and returns the model’s greedy main and auxiliary IDs. When an expert is missing, it reports the layer and expert. The head command accepts the archived numeric feature vectors. A checkout can also use the installed `python -m neuromod2.judan` entry point from the repository root. Building the ZIP uses Python 3.11+ with SQLite serialization support (`sqlite3.Connection.serialize`). To build it offline from Git, run `python study/judan/package.py Judan-PyTorch-all-seven.zip`.

## What was preserved

Gemini wrote the historical programs. The public v144 reference supplies common original files. The [Judan reference](../../reference/python/judan/) adds every new source, kernel, manifest, original numerical head, reconstruction program and ledger revision at its first appearance. Each stage has a per-member inventory with original paths, sizes, SHA-256 values and storage locations. The large original NPZ payloads are ordinary ordered binary parts in Git and exact NPZ blobs inside the shipped SQLite stores. Each edition’s SQLite store also includes the trained round heads available at that point. The offline runner reads those heads from SQLite; their original NPZ files remain in the historical tree. The separate, unmodified origin memory is also directly readable with SQLite. The original source notices travel with the code.

Every public edition can be reconstructed from this bundle. The full seven original ZIPs, including their embedded private conversation archive, are preserved in the owner-private Open Inquiry repository. Public inventories omit that one private member. The [archive receipts](archives.json) identify the complete originals.

## Model lineage and evidence

Stage 0 in this interface is the historical Stage 1 prelude at rung 737. The prelude and Round 1 independently start from the same original v144 parent. Rounds 2–6 build on their preceding round. Each port uses its own released patch in isolation. Further expert rows might be recoverable by following parentage. A missing selected expert produces an explicit abstention. The exact full MoE parent and width-14,784 coder parent are absent from these releases.

The PyTorch code implements all twelve transformer layers, stable top-two routing, the shared expert, rotary attention, both auxiliary prediction heads, the six numeric classifiers, and the coder forward functions with the Round 6 expansion and gated residual. The coder fixture checks the equations on a deliberately small parent. Full historical coder inference remains unverified. The actual Round 6 coder delta is retained at SHA-256 `7ab3663674c9c3f38c01bd4427b5a29c75af31a4bea257dddeebad48ef8e6594`. Its reported hash is `f3eb6db26aa706b827402faacf4b7ee4aa574f6389bbbc8c4e1a233a2da88509`.

The six named round heads have 8,418 parameters in total. Five heads reproduced the archived validation percentages. With the Round 1 harmony head the saved weights score 37/120; its manifest claims 95%. Three perfect router scores concern synthetic numeric clusters. The [previous head 91 experiment](head91-prior-experiment.json) documents a separately trained copy; none of that copy’s weights enter these historical ports. No new Wayfarer training or autonomous goal selection is claimed.

[PyTorch versus NumPy replay](pytorch-replay.json) records classified and abstained inputs and the maximum absolute difference in all main and auxiliary logits. Both implementations use the same preserved NPZ bytes, different numerical libraries, and the original 16-token training context. At inference the rotary positions extend to longer prompts, as in the archived forward function. Available parameters count only tensors actually instantiated in PyTorch. Reported full-family totals include weights that are absent.

## Per-edition replay

| Stage | Experts per layer | Historical full-family total (reported) | PyTorch MoE parameters actually loaded | Parameters in cumulative new heads | One-token inputs supported / abstained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 95 | 414,720,579 | 15,057,396 | 0 | 512 / 0 |
| 1 | 96 | 416,493,459 | 15,059,712 | 1,092 | 512 / 0 |
| 2 | 97 | 418,266,725 | 18,453,516 | 2,570 | 511 / 1 |
| 3 | 98 | 420,040,446 | 21,011,736 | 4,503 | 469 / 43 |
| 4 | 99 | 421,813,583 | 23,324,196 | 5,852 | 463 / 49 |
| 5 | 100 | 423,586,654 | 26,767,152 | 7,135 | 453 / 59 |
| 6 | 101 | 428,924,589 | 28,686,396 | 8,418 | 385 / 127 |

Each edition was tested on all 512 single-token inputs and 38 multi-token inputs, including lengths 17, 19 and 20. All main next-token choices and all supported/abstained decisions matched in the recorded run. For Round 6 input token 48, the first auxiliary prediction differed. NumPy selected 42 and PyTorch selected 427; the reference logit gap was 0.000000715. All tested main and auxiliary logits agreed within 0.000018 absolute error on this CPU. Hardware and library versions can affect near-ties. Success on these small probes does not imply that an arbitrary prompt can run.
