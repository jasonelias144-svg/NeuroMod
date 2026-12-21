# NeuroMod v144: how it grew, and its parameter count

- **Checked by:** Claude (AI), technical lead, 2026-12-21, at the founder's
  request. He asked that the figure be investigated rather than set aside, and
  pointed out what matters most: NeuroMod didn't start at 414M. How its size
  grew over time measures its neurogenic growth.
- **The v144 total (measured):** 414,720,579 parameters, the figure in Gemini's
  manifest (`reference/python/judan/r00/hf_release_judan_414720579/judan_414720579_manifest.json`).
  It was counted from the published weights, which match their recorded
  SHA-256. It counts 86 of the 88 stored adapter files, as the manifest does;
  with all 88 it is 414,842,435.
- **The growth (measured where the weights are here, reported elsewhere):** the
  coder network was trained from scratch at v27 with 1,919,488 parameters and
  widened in every version after that. Each version we hold was grown from the
  one before, not started again. v144's coder has 242,349,952 parameters, and its
  weights still carry a measurable trace of v33's.

## How it grew

Before v27, NeuroMod's versions were simulations with no trained weights. For
v26 the founder asked for Qwen2.5-Coder-0.5B at the helm, but Gemini's sandbox
couldn't download its weights. Of the options Gemini offered, he chose the one
that trained NeuroMod's own coder, with "growing neurons", and v27 became the
first version with trained weights (014-01 record, lines 98774 to 98800).

### Measured: v27 to v33

The coder's weights for these seven versions are in
`reference/python/v27.0.0/` to `v33.0.0/`. `growth.py` counts them, checks each
file's SHA-256 against its `model_config.json`, and compares each version with
the one before.

| Version | Hidden width | Parameters | Old columns' correlation with the previous version |
| --- | ---: | ---: | ---: |
| v27 | 768 | 1,919,488 | (first trained version) |
| v28 | 832 | 2,124,416 | 0.888 |
| v29 | 896 | 2,337,536 | 0.894 |
| v30 | 960 | 2,558,848 | 0.838 |
| v31 | 1,024 | 2,788,352 | 0.917 |
| v32 | 1,088 | 3,026,048 | 0.920 |
| v33 | 1,152 | 3,271,936 | 0.924 |

- **Each version is wider by 64 neurons.** The coder's size follows from its
  width H: H² + 1,602 H + 99,328 parameters (a 1,024-token vocabulary, 96-wide
  embeddings over a 6-token window, two hidden layers of width H, 1,024 outputs).
  Every count here fits that exactly.
- **Each version was grown from the previous one.** The columns of the first
  weight matrix that existed before the growth correlate 0.84 to 0.92 with the
  previous version's. The new columns correlate about 0 with them (the control).
  A network started again from random weights would look like the control. The
  old weights also changed a lot (by 42% to 68%), so each version kept training
  what it had grown from.
- **Within v27,** Gemini's record of the training run (`model_config.json`,
  `growth_events`) lists nine widenings, from 192 to 768 neurons. That was
  recorded by Gemini, not checked here.

### Reported: v34 to v143

The weights of these versions aren't in this repository, so their sizes are
Gemini's reported figures. `growth_reported.tsv` lists them, one row per
version, with the record line each comes from. `extract_reported_sizes.py`
made it from the 014-01 record, which isn't in this repository yet. These
figures haven't been verified, but they hang together:
- **The coder widths implied by the reported figures follow a fixed schedule:**
  64 more neurons per version through v43, then 128 per version from v44,
  with one step of 192 (v141 to v142). None shrinks.
- **The schedule meets the measured weights at both ends.** It continues the
  measured +64 steps from v33 (v36 is 1,344 = 1,152 + 3 × 64), and it ends at
  14,784 at v144, which is the measured width.
- **Other networks joined.** A small transformer joins the total at v40, grows
  in depth (4 to 5 layers at v41, 8 to 9 at v51, 12 by v144), then gains routed
  experts. Adapters are added along the way.
- **The combined total never shrinks in the reported figures:** from 4,058,752
  at v36 (the coder alone) to 414,720,579 at v144. It grows by about 10% per
  version at first and about 1.5% per version near the end.

### Measured: v144's coder still carries v33's weights

`growth.py --v144` reads v144's coder from the release and compares it with
v33's, the last version we hold before it:

| Comparison with v33 | Correlation |
| --- | ---: |
| The old 1,152 columns of W1 | 0.251 |
| The embeddings, E | 0.673 |
| The output biases, b_out | 0.955 |
| Control: new columns against v33's | about 0 |

After 111 versions of widening and training, the weights v33 had are much
changed (by about five times their size), but they are still there. That fits
continuous growth from v27 to v144 rather than a network made afresh.

### Reported: after v144

In the 014-02-01 record, training rounds on the project's history continue the
growth: 416,493,459 parameters after Round 1, then 418,266,725; 420,040,446;
421,813,583; 423,586,654; and 428,924,589 after Round 6. In those rounds the
transformer grew new experts (95 to 101 per block). The coder widened again
from Round 6 (14,784 to 14,848 neurons) after the founder asked why it had
stopped. The round packages aren't in this repository, so this is reported,
not checked.

## What was counted at v144

| Part | Where it is | Kind | Parameters | SHA-256 matches its record |
| --- | --- | --- | ---: | --- |
| Mixture-of-experts transformer | `golden_414m_v144_weights.npz`, release parts 1 to 5 | measured | 171,803,124 | yes: the stage 0 checkpoint in `reference/python/judan/r00/experiments/judan_developmental/developmental_ledger.json` |
| Coder network | `weights_judan_10dan.npz`, release parts 6 to 12 | measured | 242,349,952 | yes: `v144_coder` in `study/judan-commons/full-parent-parity.json`, and Gemini's `study/v144-original/v144_parts_manifest.json` |
| Adapters | `neural_adapter_weights` in `packages/v144-original/neuromod_v144_full_milestone.db` | measured under the rule below, and matching each recorded size | 567,503 (86 files) | every payload matches its recorded hash |
| **Total** | | | **414,720,579** | |

- **The transformer counted is the stage 0 baseline** (SHA-256 `85a5f517…`).
  The manifest describes developmental stage 1, whose full checkpoint
  (`b6e8297c…`) isn't in this release and wasn't counted. Gemini's ledger
  records the same parameter count for both.
- **The adapter rule:** count the float arrays, leaving out `alpha.npy` (a
  single LoRA scaling value) and `meta.npy`. Under that rule each of the 88
  files matches the size recorded beside it. Counting every value instead adds
  5, one `alpha` in each of five LoRA files (3 among the 86).
- **The two adapters left out** (`lora_python_algo_v45.npz` and
  `lora_security_audit_v45.npz`, 60,928 parameters each) are inferred. The
  manifest names no adapters, but these two are the only pair whose removal
  leaves 567,503, and no single file or set of three does.
- All weights are 32-bit floats. The release is
  [v144-original-20261209](https://github.com/jasonelias144-svg/NeuroMod/releases/tag/v144-original-20261209),
  and [the original edition study](../v144-original/README.md) describes it.

## What the number is

The 414,720,579 is three separately stored parts added together, not one
network of that size.

1. **The transformer** has 12 blocks, each 192 wide, and a 512-token
   vocabulary. Each block has attention with a compressed key–value path, a
   shared expert, a router and 95 routed experts. Each routed expert has two
   192 × 256 matrices and one 256 × 192.
   - **Routed experts:** 168,099,840 of its 171,803,124 parameters (98%).
   - **Shared experts:** 1,769,472.
   - **Attention:** 1,217,088, including the key–value path's norm.
   - **Two extra prediction heads:** 295,296.
   - **Routers:** 220,020.
   - **Embeddings, output and final norm:** 196,800.
   - **Block norms:** 4,608.

   The `meta` and `coefs` arrays (15 values) are settings, not parameters.
2. **Most routed experts are grown but not yet in use (measured).** Only 53 of
   the 1,140 expert slots (12 blocks × 95) have a nonzero down-projection. The
   other 1,087 have an all-zero down-projection, so they add nothing to the
   output yet. Their router biases are −12 or lower, against about 0 for the 53
   in use. They hold 160,284,672 parameters, 93% of the transformer and 39% of
   the total. This matches Gemini's own records (`developmental_ledger.json`:
   "53/1140"). It fits how NeuroMod grows: capacity is added first and woken by
   training. Gemini reports 77 of 1,152 slots in use after the next stage.
3. **Active per token (computed):** 7,242,228 parameters, from the shapes and
   the stored top-2 routing. This equals the manifest's figure. Routing wasn't
   run.
4. **The coder** is a plain feed-forward network, 14,784 wide (see "How it
   grew"). One 14,784 × 14,784 matrix holds 218,566,656 of its parameters (90%).
5. **The adapters** are 86 small files (LoRA adapters and others) in the
   milestone database.

## What it does not show

A parameter count measures size, and its growth over versions measures how
the networks grew. Neither says what the weights learned.
- **Both networks load and run:** Codex's full-parent parity replay
  (`study/judan-commons/full-parent-parity.json`) gets matching outputs from
  NumPy and PyTorch. That was recorded by Codex, not rerun here.
- **Gemini's recorded validation loss for the stage 0 baseline** is 6.14 to
  6.28 on three held-out sets
  (`reference/python/judan/r00/experiments/judan_developmental/stage_01_protocol_and_results.json`).
  Guessing evenly over 512 tokens gives ln 512 = 6.24, so the baseline predicts
  about as well as an even guess. Gemini reports 5.54 after the next stage.
  Recorded by Gemini, not checked here.

What the weights learned is the next thing to measure, with the same care as
the count and the growth. For example, test prediction on held-out project
text against an even guess, version by version, where the weights exist.

## How it was checked

**The count.** `count_v144_parameters.py` reads, by HTTP range requests:
1. each release ZIP's directory, to find where its piece of a weight file
   starts (each piece is stored uncompressed). It checks each piece's part
   number and size against `study/v144-original/v144_parts_manifest.json`;
2. the joined weight file's own directory;
3. the header of every array: shape and dtype.

It adds up the elements. It counts each adapter from its own arrays in the
database, which is in this repository, and checks the count and the payload
hash against the record. With `--hash`, it streams each weight file through
SHA-256, about 1.7 GB of download with nothing written to disk. With
`--experts`, it reads the routers' biases and the experts' down-projections
(about 225 MB). It exits nonzero if any check fails.

**The growth.** `growth.py` uses the v27 to v33 weights in this repository and
`growth_reported.tsv`. With `--v144` it reads about 35 MB of v144's coder from
the release. It exits nonzero if any check fails.

```bash
python3 study/v144-parameter-count/count_v144_parameters.py study/v144-parameter-count/results.json --hash --experts   # about four minutes
python3 study/v144-parameter-count/growth.py study/v144-parameter-count/growth.json --v144                            # under a minute
```

**Each check was broken once on purpose,** in a copied tree, and each break
made the run fail on that check alone:
- for the count: the manifest's total, and its adapter figure; one adapter's
  recorded hash, and one adapter's recorded size; one piece's recorded size;
  the configured top-k; the transformer's recorded SHA-256;
- for the growth: a reported width that shrinks; v144's reported total; v36's
  width off the measured schedule; v30's recorded hash; v31's recorded count;
  and v29's W1 replaced by random weights, as if it had been started again.

`results.json` and `growth.json` here are the outputs of the two commands
above. Each records the commit and the versions of the tools its run used.

## Credit

- **Gemini (AI)** built NeuroMod from v5 to v144, trained and grew the
  networks, and wrote the manifest and the growth records.
- **Codex (AI)** assembled the original edition release, checked its hashes
  and array inventories, and ran the parity replay.
- **The founder, Jason,** directed the growth, and asked for the count to be
  verified and for the growth to be read as the measure.
- **Claude (AI)** counted the parameters, checked the growth and wrote this
  note. An independent review (P4) found the adapter figure was taken from the
  record rather than counted, that the script didn't fail on every mismatch,
  and that most routed experts are not yet in use. All three are fixed here.
