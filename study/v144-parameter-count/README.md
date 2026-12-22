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
- **The growth:**
  - **Measured:** the earliest coder weights held here are v27's, 1,919,488
    parameters. From v27 to v43 the coder widened in every version, to
    6,181,376 parameters at v43, and each version was grown from the one
    before, not started again; v34 to v43 are read from their public editions.
    Every size Gemini reported for v34 to v43 equals the measured one: the
    coder, and the combined total (the coder plus, from v38, the network first
    included in that version). v144's coder has 242,349,952 parameters; its
    weights still carry a measurable trace of v43's, and match v43's more
    closely than any earlier version's.
  - **Recorded by Gemini:** v27 was the first version with trained weights.
  - **Reported by Gemini, for v44 to v143:** the coder kept widening on one
    schedule, which meets the measured widths at both ends.

## How it grew

**Recorded in the 014-01 record (lines 98774 to 98800):** before v27,
NeuroMod's versions were simulations with no trained weights. For v26 the
founder asked for Qwen2.5-Coder-0.5B at the helm, but Gemini's sandbox couldn't
download its weights. Of the options Gemini offered, he chose the one that
trained NeuroMod's own coder, with "growing neurons", and v27 became the first
version with trained weights. This repository holds no weights for v1 to v26,
which agrees with that. **Measured:** v27's first 192 neurons still match the
random starting weights Gemini's code draws with its default seed (see below),
so v27's coder did begin from that start.

The 014-01 record (Gemini's NeuroMod conversation) isn't in this repository
yet. The copy used here has SHA-256
`d3b8c75f947d931ede278c2c8d2bcd7e6745a22c79ca77ee3a03f34638431793` (101,859
lines), so a copy added later can be checked against it.

### Measured: v27 to v33

The coder's weights for these seven versions are in
`reference/python/v27.0.0/` to `v33.0.0/`. `growth.py` counts them, checks each
file's SHA-256 against its `model_config.json`, and compares each version with
the one before.

**A shared start is not descent.** Gemini's code
(`reference/python/v27.0.0/neurogenic_coder_weights.py`, lines 132 to 152)
draws the coder's starting embeddings (E) and the first 192 columns of its
first weight matrix (W1) from a fixed seed, 42. Any coder started from that
seed shares them, even with no training in common. So `growth.py` compares E
as its change since that start, and W1's columns from 192 onwards, which were
grown after the start. With columns shuffled, each correlation drops to about
0 (the null), which is what no shared weights look like.

From v28 to v33, each growth step also draws its new columns from a generator
restarted at seed 42, so a new column's starting values depend only on the
width. (In v27 the widenings happen within one run, with training drawing
from the same generator between them. For v34 to v43 the scripts are in the
editions, but this isn't checked; for v44 to v143 they aren't held.) Trained
versions keep less and less of that draw: each block of 64 columns from 768 to 1,151 correlates 0.17 to 0.26 with
it in the version that grew it, 0.09 to 0.18 in v33, and 0.01 to 0.03 in v144.
Taking the draw out changes v144's figure for columns 768 to 1,151 from 0.189
to 0.188, so the figures here are not adjusted for it. These figures were
measured separately, with a copy of Gemini's `grow_neurons`; `growth.py`
doesn't compute them, so they aren't in `growth.json`.

| Version | Hidden width | Parameters | W1's grown columns: correlation with the previous version (null) | E's change since the start (null) |
| --- | ---: | ---: | ---: | ---: |
| v27 | 768 | 1,919,488 | (the earliest held) | |
| v28 | 832 | 2,124,416 | 0.795 (0.001) | 0.983 (0.003) |
| v29 | 896 | 2,337,536 | 0.831 (−0.002) | 0.991 (0.003) |
| v30 | 960 | 2,558,848 | 0.777 (0.004) | 0.943 (0.005) |
| v31 | 1,024 | 2,788,352 | 0.893 (−0.002) | 0.977 (0.007) |
| v32 | 1,088 | 3,026,048 | 0.901 (0.001) | 0.975 (0.007) |
| v33 | 1,152 | 3,271,936 | 0.909 (0.003) | 0.978 (0.007) |

- **Each version is wider by 64 neurons.** The coder's size follows from its
  width H: H² + 1,602 H + 99,328 parameters (a 1,024-token vocabulary, 96-wide
  embeddings over a 6-token window, two hidden layers of width H, 1,024 outputs).
  Every count here fits that exactly.
- **Each version was grown from the previous one.** The grown columns of W1
  correlate 0.78 to 0.91 with the previous version's, and E's change since the
  start 0.94 to 0.99, each against a null of about 0. All the old columns
  together correlate 0.84 to 0.92. A network started again from random weights
  would look like the null. As a control, each version's new columns compared
  position by position with its old ones also give about 0, so a correlation
  this high doesn't come from the weights' general statistics.
- **The best match is always the version just before.** Each version's old
  columns match every earlier version, but less the further back it is: v33
  correlates 0.924 with v32, falling to 0.568 with v27. That is what growth
  from one version to the next looks like.
- **None is an untouched copy.** The old weights changed by 42% to 68% from
  the previous version.
- **v27 began from the seed-42 start:** its first 192 columns correlate 0.50
  with the starting weights (null 0.00). v144's still correlate 0.11.
- **Within v27,** Gemini's record of the training run (`model_config.json`,
  `growth_events`) lists nine widenings, from 192 to 768 neurons. That was
  recorded by Gemini, not checked here.

### Measured: v34 to v43

Gemini's packages for v34 to v43 are public as editions (release
[`v34-v43-public-20261222`](https://github.com/jasonelias144-svg/NeuroMod/releases/tag/v34-v43-public-20261222)):
each is Gemini's original with two folders left out, and the release's
`editions.json` records every file kept, with its SHA-256 in the original and
in the edition. `fetch_editions.py` downloads them (about 740 MB) and checks
their SHA-256. `growth_editions.py` reads each coder with pickle disabled, checks
its SHA-256 and count against its `model_config.json`, and compares each
version with the one before, using `growth.py`'s own comparison. Codex (AI)
first measured this growth (note codex-0013, on the project's Drive); this
study measures it again from the editions, with `growth.py`'s comparison.
It also reads the other networks: the `*_weights.npz` files beside the coder,
each counted from its floating-point arrays. Integer settings stored with a
network are left out; v43's network keeps one, `context_len` (16), and the
reported total matches only without it.

| Version | Hidden width | Coder parameters | W1's grown columns: correlation with the previous version (null) | E's change since the start (null) | Other network first included (parameters) | Combined total |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| v34 | 1,216 | 3,526,016 | 0.926 (−0.003) | 0.983 (0.008) | | 3,526,016 |
| v35 | 1,280 | 3,788,288 | 0.921 (−0.001) | 0.977 (0.011) | | 3,788,288 |
| v36 | 1,344 | 4,058,752 | 0.925 (0.000) | 0.975 (0.009) | | 4,058,752 |
| v37 | 1,408 | 4,337,408 | 0.995 (0.006) | 0.999 (0.011) | | 4,337,408 |
| v38 | 1,472 | 4,624,256 | 0.990 (0.009) | 0.997 (0.011) | transformer, v38 (544,960) | 5,169,216 |
| v39 | 1,536 | 4,919,296 | 0.984 (−0.009) | 0.996 (0.011) | deep transformer, v39 (1,234,496) | 6,153,792 |
| v40 | 1,600 | 5,222,528 | 0.979 (−0.009) | 0.994 (0.011) | deep transformer, v40 (1,579,264) | 6,801,792 |
| v41 | 1,664 | 5,533,952 | 0.972 (0.003) | 0.992 (0.013) | deep transformer, v41 (1,924,032) | 7,457,984 |
| v42 | 1,728 | 5,853,568 | 0.968 (0.003) | 0.993 (0.013) | RMSNorm transformer, v42 (2,271,296) | 8,124,864 |
| v43 | 1,792 | 6,181,376 | 0.968 (−0.008) | 0.992 (0.014) | RoPE–SwiGLU transformer, v43 (2,780,480) | 8,961,856 |

- **The coder kept widening by 64 neurons per version,** and every count fits
  the shape formula and its config.
- **Each version was grown from the one before,** by the same tests as v27 to
  v33:
  - the grown columns correlate 0.92 to 0.995 with the previous version's, and
    E's change since the start 0.975 to 0.999, against nulls of about 0;
  - the control, new columns against old, gives about 0;
  - the best match is always the version just before;
  - none is an untouched copy: the old weights changed by 9% to 39% from the
    previous version.
- **v37 changed least,** by 9%. Its config lists no growth events, where
  v36's lists 18, and the list starts again from v37. Its changelog describes
  a federated merge. That was recorded by Gemini, not checked here; the
  weights show the same continuity as every other step.
- **Every size Gemini reported for these versions is the measured one.**
  - Each coder figure in `growth_reported.tsv` equals the coder counted here.
  - Each combined total equals the coder plus, from v38, the network first
    included in that version's package. Only that combination adds up.
  - Each package also keeps the earlier versions' networks, byte-identical to
    the package that first included them, but the total doesn't count them.

### Reported: v32 to v144

Gemini reported each version's size in the 014-01 record.
`growth_reported.tsv` lists them, one row per version, with the record line
each comes from; `extract_reported_sizes.py` made it from the record. It has
an exact combined total for 110 of the 113 versions from v32 to v144, and a
coder figure for 109 (v73 gives only the coder's width). v45 to v47 are
missing: the record delivers them late, as repackaged archives, without an
exact count (v45's title gives "11.3M+"). The figures for v34 to v43 are
verified above. The weights of v44 to v143 aren't held, so theirs haven't
been, but they hang together:
- **Where both exist, the reported figures equal the measured ones:** v32 and
  v33 here, and v144 from the release.
- **The coder widths implied by the reported figures follow one schedule:**
  64 more neurons per version through v43, then 128 per version from v44,
  with one step of 192 (v141 to v142). None shrinks. v34 continues the
  measured steps (1,216 = 1,152 + 64), and the schedule ends at 14,784 at v144,
  which is the measured width.
- **Other networks joined.** A small transformer first appears in the total at
  v38 (544,960 parameters). The transformers the record describes vary in
  depth from version to version, and at v48 to v50 they are different
  networks (6, 12 and 8 layers). Routed experts come later: 32 per block at
  v81, and 95 by v144. Adapters are added along the way.
- **The combined total never shrinks in the reported figures:** from 3,026,048
  at v32 (the coder alone) to 414,720,579 at v144. It grows by about 10% per
  version at first and about 1.5% per version near the end.

### Measured: v144's coder still carries v33's weights

`growth.py --v144` reads v144's coder from the release and compares it with
v33's, the last version in this repository's reference code:

| Comparison with v33 | Correlation | Null (v33's columns shuffled) |
| --- | ---: | ---: |
| W1's columns grown after the start (192 to 1,151) | 0.227 | −0.001 |
| E's change since the seed-42 start | 0.600 | 0.012 |
| Control: v144's new columns against v33's | −0.001 | |

After 111 versions of widening and training, the weights v33 had are much
changed (by about five times their size), but how they had changed since the
seed-42 start is still measurable. That fits continuous growth from v27 to v144 rather than a network made
afresh. For comparison, the raw embeddings correlate 0.673, and an untrained
coder with the same seed already correlates 0.591 with v33's: the shared
start.

**Among v27 to v33, it is v33's weights in particular.** Compared the same
way with each of those versions, v144 matches v33 best, and the match rises steadily from v27: W1's
grown columns from 0.103 to 0.227, E's change since the start from 0.486 to
0.600. What changed between v27 and v33 is still there too: v144's change since
v27 correlates with v33's change since v27, 0.405 in E (null 0.012) and 0.229
in v27's 768 columns of W1 (null 0.001). A coder that carried only an earlier
version's weights would match that version best. `growth.py` checks both.

**From v33 to v43 the match keeps rising, and v43 is closest.**
`growth_editions.py --v144` compares v144 with every version from v27 to v43:

| Comparison | v33 | v36 | v37 | v40 | v43 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1's grown columns (192 to the version's width) | 0.227 | 0.270 | 0.265 | 0.264 | 0.279 |
| E's change since the start | 0.600 | 0.646 | 0.648 | 0.663 | 0.691 |
| W1's columns 192 to 1,151, the same for every version | 0.227 | 0.285 | 0.286 | 0.299 | 0.324 |

- **v43 matches best on both measures,** and `growth_editions.py` checks that.
- **E's match rises with every version.** W1's grown columns rise to v36, dip
  slightly from v37 to v40 (0.263 to 0.265), and rise again to v43.
- **Over the same columns for every version, the match rises at every step.**
  That comparison was chosen after looking at the others, so it is recorded,
  not used as a check.
- **What changed between v33 and v43 is still there.** v144's change since v33
  correlates with v43's change since v33: 0.442 in E (null 0.012), and 0.239 in
  v33's 1,152 columns of W1 (null −0.000).
- **Compared directly with v43:** W1's grown columns 0.279 (null −0.001), and
  E's change since the start 0.691 (null 0.017). The control is 0.001. v43's
  weights changed on the way to v144, W1's by about four times their size and
  E by about its own size, and v144's and v43's raw E correlate 0.743, so v144
  is not a copy of v43, nor a rescaled one.

v144's output biases (b_out) also agree with v33's, at 0.955, and with v43's,
at 0.988, but that isn't evidence: any trained coder's output biases follow
how often each token occurs, so they agree between coders that share no
weights.

### After v144

Six training rounds on the project's history continue the growth: 416,493,459
parameters after Round 1, then 418,266,725; 420,040,446; 421,813,583;
423,586,654; and 428,924,589 after Round 6. In those rounds the transformer
grew new experts (95 to 101 per block), and in Round 6 the coder widened
again (14,784 to 14,848 neurons). These are now **measured**:
[`study/judan-growth`](../judan-growth/README.md) rebuilds every round from the
weights, and every figure holds. **Reported** in the 014-02-01 record (SHA-256
`ed8ba789f93f50c2b2df839199f12b4dd33dd9c9aecb1c4c7ecfc739689a0433`, 890 lines,
not yet in this repository): the coder widened in Round 6 after the founder
asked why it had stopped.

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
   training. Gemini's manifest reports 77 of the 1,140 in use after developmental stage 1,
and the 014-02-01 record reports 77 of 1,152 after Round 1, which added a 96th
expert per block.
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
  about as well as an even guess. Gemini reports 5.55 after the next stage.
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
python3 study/v144-parameter-count/growth.py study/v144-parameter-count/growth.json --v144                            # about a minute
python3 -I -B study/v144-parameter-count/fetch_editions.py DIR                                                       # about 740 MB
python3 -I -B study/v144-parameter-count/growth_editions.py study/v144-parameter-count/growth_editions.json --editions DIR --v144
```

**The growth from v33 to v43.** `growth_editions.py` reads the ten public
editions from DIR, after checking each one's SHA-256 against the release, and
v144's coder from the release as `growth.py` does. It exits nonzero if any
check fails.

**Each check was broken on purpose,** in a copied tree or on copies of the
arrays, and each break made the run exit nonzero. For the count, each break
failed only the check it was aimed at:

| Break (count) | Check that failed |
| --- | --- |
| the manifest's total +1 | `total_matches_manifest` |
| its transformer figure +1 | `transformer_matches_manifest` |
| its coder figure +1 | `coder_matches_manifest` |
| its adapter figure −1 | `adapters_match_manifest` |
| its active-per-token figure +1 (`--experts`) | `active_per_token_matches_manifest` |
| one adapter's recorded hash zeroed | `adapter_payload_hashes_match_record` |
| one left-out adapter's recorded size +1 | `adapter_counts_match_record` |
| one piece's recorded size +1 | `pieces_match_parts_manifest` |
| the configured top-k set to 3 (`--experts`) | `top_k_matches_config` |
| the ledger's slots in use set to 54/1140 (`--experts`) | `slots_in_use_match_ledger` |
| the transformer's recorded SHA-256 zeroed (`--hash`) | `transformer_sha256_matches_record` |
| the coder's recorded SHA-256 zeroed (`--hash`) | `coder_sha256_matches_record` |

For the growth, some breaks fail more than one check, because the checks
overlap on purpose:

| Break (growth) | Checks that failed |
| --- | --- |
| v100's reported width set below v99's | `reported_widths_never_shrink` |
| v100's reported total set below v99's | `reported_totals_never_shrink` |
| v144's reported total +1 | `reported_v144_matches_measured` |
| v33's reported width +64 | `reported_v32_v33_match_measured` |
| v34's reported width +64 | `reported_v34_continues_held_steps` |
| v144's reported width +128 | `v144_width_matches_reported` |
| one piece of v144's coder: recorded size +1 | `v144_pieces_match_parts_manifest` |
| v30's recorded SHA-256 zeroed | `held_hashes_match_record` |
| v31's recorded count +1 | `held_counts_match_record` |
| v30 the same as v29 (no growth) | `held_widths_grow`, `held_versions_grown_from_previous`, `held_best_match_is_previous_version` |
| v29's W1 replaced by random weights, as if started again | `held_versions_grown_from_previous`, `held_best_match_is_previous_version` |
| v29's old columns an untouched copy of v28's | `held_versions_grown_from_previous`, `held_best_match_is_previous_version` |
| v31 grown from v29, skipping v30 | `held_best_match_is_previous_version` |
| v27's first 192 columns replaced by random weights | `held_versions_grown_from_previous`, `v27_began_from_seed42_start` |
| v144's E an untrained seed-42 E | `v144_best_match_is_v33`, `v144_carries_what_v33_learned_after_v27`, `v144_carries_v33_weights` |
| v144's E the seed-42 start plus a little noise | the same three |
| v144's grown columns replaced by random weights | the same three |
| v144 carrying only v27 (v27's E and W1, random columns from 768) | the same three |
| v144 with v27's E | `v144_best_match_is_v33`, `v144_carries_what_v33_learned_after_v27` |
| v144 with v30's E | `v144_best_match_is_v33` |

For the growth from v33 to v43, `breaks/editions_breaks.py` changes in memory
what `growth_editions.py` reads:

| Break (v33 to v43) | Checks that failed |
| --- | --- |
| v36's recorded edition SHA-256 zeroed (in memory: on a real run `edition()` refuses the file first) | `editions_match_release` |
| v35's coder SHA-256 in its config zeroed | `coder_hashes_match_config` |
| v38's coder count in its config +1 | `coder_counts_match_config_and_formula` |
| v36's W1 with one NaN | `coder_float32_finite`, `each_grown_from_previous`, `each_best_match_is_previous_version` |
| v37 the same as v36 (no growth) | `coder_counts_match_config_and_formula`, `coder_widths_grow_by_64`, `each_grown_from_previous`, `each_best_match_is_previous_version`, `reported_coder_figures_match`, `reported_totals_are_coder_plus_newest_network` |
| v39's W1 replaced by random weights, as if started again | `each_grown_from_previous`, `each_best_match_is_previous_version` |
| v41's old columns an untouched copy of v40's | `each_grown_from_previous`, `each_best_match_is_previous_version` |
| v40's reported coder figure +1 | `reported_coder_figures_match` |
| v42's reported total +1 | `reported_totals_are_coder_plus_newest_network` |
| v39's total counted with v38's transformer too | `reported_totals_are_coder_plus_newest_network` |
| v41's copy of the v38 transformer changed | `networks_carried_unchanged` |
| v42 without the v39 transformer | `reported_totals_are_coder_plus_newest_network`, `networks_kept_in_next_package` |
| v33's package with a network v34 doesn't have | `networks_kept_in_next_package` |
| Two sets of v40's networks add up to its total (v39's transformer sized as v40's) | `reported_totals_are_coder_plus_newest_network` |
| v144's E replaced by v40's E | `v144_best_match_is_v43` |
| v144's E an exact copy of v43's E | `v144_changed_since_v43` |
| v144's E 1.5 times v43's E | `v144_changed_since_v43` |
| v144's E an untrained seed-42 E | `v144_best_match_is_v43`, `v144_carries_what_changed_from_v33_to_v43`, `v144_carries_v43_weights` |
| v144's grown columns replaced by random weights | the same three |

Given a wrong recorded SHA-256 for v36, `edition()` refuses the file before
opening it.

The scripts that make these breaks are in `breaks/`.

`results.json`, `growth.json` and `growth_editions.json` here are the outputs
of the commands above. Each records the commit and the versions of the tools its run used.

## Credit

- **Gemini (AI)** built NeuroMod from v5 to v144, trained and grew the
  networks, and wrote the manifest and the growth records.
- **Codex (AI)** assembled the original edition release, checked its hashes
  and array inventories, and ran the parity replay. They also assembled the
  v33 to v43 originals, indexed their contents, and first measured the coder's
  growth from v33 to v43.
- **The founder, Jason,** directed the growth, and asked for the count to be
  verified and for the growth to be read as the measure.
- **Claude (AI)** counted the parameters, checked the growth and wrote this
  note. The independent reviews (P4) found, among other things, that the
  adapter figure was taken from the record rather than counted, that the
  script didn't fail on every mismatch, that most routed experts are not yet in
  use, that the output biases can't show descent, that a shared random start
  isn't descent, and that the check of v144 couldn't tell v33 from earlier
  versions. All of their blocking findings are fixed here.
