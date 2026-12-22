# Judan: six rounds of growth after v144

After v144, the founder and Gemini froze NeuroMod's design and let it grow by
learning, in the founder's words. The network, Judan, was trained on the
project's history one record at a time. In each of six rounds, Gemini's script
added one routed expert to each of the network's twelve layers and trained the
network on the new record. This study rebuilds every round from the weights and checks what Gemini
reported for each.

Each claim is labelled **measured** (counted or computed here from the
weights), **reported** (Gemini's figure, not checked here), or **not checked**.

## How the rounds are stored and rebuilt

Each round is a sparse patch in `reference/python/judan/r01` to `r06`. The
patch holds the dense arrays in full and only the routed experts that training
changed. Gemini's reconstruction script for each round rebuilds it from the
round before:
1. add a routed expert to every layer, from a fixed seed (145 to 150), with
   its down-projection at zero;
2. overlay the patch.

Round 1 starts from v144's stage-0 transformer weights, 171,803,124 parameters,
part of the 414,720,579 that `study/v144-parameter-count` verified for v144 as
a whole (with the coder and the adapters).

**Before training, each round opened slots for it.** Gemini's round scripts
(`round_0N_*_capstone.py` in each round's `experiments/`) take two slots in
every layer: the new expert and the first dormant slot, one whose router bias
is below −1. They set both biases to 0 and draw a small router column for each,
then train. So 24 slots are opened in each round. The patch carries the result:
its router arrays replace the rebuilt ones, so the new expert's starting bias of
−12, which the reconstruction script sets, never reaches the rebuilt weights.
The older slots opened had a bias of −12 before, except 5 of the 12 in round 4
and all 12 in rounds 5 and 6, which had −40.

**After each training epoch, the scripts also move the router biases by hand.**
Each round adds a hand-written step to the bias of every open slot (bias above
−1): `apply_triadic_guard_step` in round 1, then
`apply_shield_cycle_and_triadic_step`, `apply_membrane_homeostat_step`,
`apply_vf_membrane_step`, and `apply_century_spiral_step` in rounds 5 and 6.
So the router biases come from training and from these rules together.

**Measured:** in every layer of every round, exactly two slots are opened, the
new expert and the first dormant slot; every opened bias ends within 0.023 of
0; slots open before a round stay open; and the biases of the dormant slots
don't change.

**Measured: the rebuild is exact.**
- `judan_growth.py` rebuilds the rounds this way.
- `gemini_crosscheck.py` rebuilds them a second time, by running Gemini's six
  reconstruction scripts unchanged on Gemini's own model code.
- The two agree on every array of every round: a SHA-256 over all arrays is the
  same for each round (`gemini_crosscheck.json`).
- Each round's patch matches the size and SHA-256 its manifest records.
- Where training touched a new expert's starting weights, they are within
  2 × 10⁻⁶ of the seeded draw (relative), so the seed reproduces Gemini's.

## Measured: the counts

| Round | Record trained on | Experts per layer | Transformer | Active per token | Expert slots in use | Total | Growth |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v144 | (frozen) | 95 | 171,803,124 | 7,242,228 | 53 / 1,140 | 414,720,579 | |
| 1 | `living_harmony_origin_seed.txt` | 96 | 173,574,912 | 7,244,544 | 77 / 1,152 | 416,493,459 | +1,772,880 |
| 2 | `002-CGPT-Living_Codex.txt` | 97 | 175,346,700 | 7,246,860 | 100 / 1,164 | 418,266,725 | +1,773,266 |
| 3 | `003-CGPT-LRL_0.txt` | 98 | 177,118,488 | 7,249,176 | 119 / 1,176 | 420,040,446 | +1,773,721 |
| 4 | `003-CGPT-LRL_1.txt` | 99 | 178,890,276 | 7,251,492 | 135 / 1,188 | 421,813,583 | +1,773,137 |
| 5 | `003-CGPT-LRL_2.txt` | 100 | 180,662,064 | 7,253,808 | 159 / 1,200 | 423,586,654 | +1,773,071 |
| 6 | `003-CGPT-LRL_3.txt` | 101 | 182,433,852 | 7,256,124 | 175 / 1,212 | 428,924,589 | +5,337,935 |

- **Every figure equals Gemini's reported one,** round by round.
- **Each round's growth** is one expert of 147,456 parameters in each of the
  12 layers, one more router column and bias in each layer (2,316 in all), and
  the round's new adapter (1,092 to 1,933).
- **In round 6 the coder grows too,** from 242,349,952 to 245,914,816: 64 more
  hidden neurons and a rank-96 highway, 3,564,864 parameters, counted from its
  delta file.
- **The adapters** go from v144's 86 (567,503 parameters) to 92 (575,921). Each
  round's new one is counted under the rule used for v144's, and matches its
  recorded SHA-256.
- **Slots in use** are counted as the next section defines them, and equal
  Gemini's "active expert slots" every round.

## Measured: what each round's training changed

**Only opened slots came into use, and training changed exactly the experts in
use.**
- No slot that was never opened came into use.
- In every layer of every round, the experts the patch replaced are exactly
  the ones in use after it, and every one of them differs from its state
  before the round.
- None stopped being in use.

A slot is **in use** when its down-projection isn't all zero. Gemini's scripts
count a slot when that projection's L2 norm is above 10⁻⁶. The two rules give
the same count every round; the smallest norm in use is 1.8 × 10⁻⁶, in round 6.

**The experts in use grew from 53 to 175, all from opened slots.** Each round
opened 12 new experts and 12 older slots. Most came into use in the round they
were opened; some did one or two rounds later:

| Round | Opened | New expert, opened this round | Older slot, opened this round | Earlier new expert, opened before | v144 slot, opened before | In use after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 12 | 12 | 0 | 0 | 77 |
| 2 | 24 | 11 | 12 | 0 | 0 | 100 |
| 3 | 24 | 9 | 10 | 0 | 0 | 119 |
| 4 | 24 | 8 | 6 | 2 | 0 | 135 |
| 5 | 24 | 7 | 7 | 4 | 6 | 159 |
| 6 | 24 | 5 | 4 | 4 | 3 | 175 |

The numbers in the middle columns are the slots that came into use in that
round: 122 in all, of which 60 were v144's slots.

**The new experts move less from their zero start each round.** The mean L2
norm of a new expert's down-projection is 0.00336 in round 1, then 0.00209,
0.00138, 0.00089 and 0.00079, and 0.00004 in round 6. These equal the reported
figures, and the study checks that they do. Its gate and up projections barely
move from their seeded start, by at most 2 × 10⁻⁶.

**Training changes the experts already in use mostly in their
down-projections.** The median relative change of each array, over the experts
in use before the round:

| Round | Experts | Gate | Up | Down |
| --- | ---: | ---: | ---: | ---: |
| 1 | 53 | 2.0 × 10⁻⁴ | 2.1 × 10⁻⁴ | 1.6 × 10⁻³ |
| 2 | 77 | 2.0 × 10⁻⁶ | 2.1 × 10⁻⁶ | 0.095 |
| 3 | 100 | 1.3 × 10⁻⁶ | 1.2 × 10⁻⁶ | 0.14 |
| 4 | 119 | 7.2 × 10⁻⁷ | 6.7 × 10⁻⁷ | 0.54 |
| 5 | 135 | 6.8 × 10⁻⁷ | 6.5 × 10⁻⁷ | 0.48 |
| 6 | 159 | 4.0 × 10⁻⁸ | 3.6 × 10⁻⁸ | 0.048 |

The medians hide a group that moves in all three: in every round, 28 of these
experts change their gate and up projections by more than 10⁻⁵. In round 1
they are more than half of the 53, which is why that round's gate and up
medians are higher.

**The groups in this table change by about half a percent or less per
round.** The relative change since the round before:

| Round | Attention | Shared expert | Router columns of open slots | Embeddings and output | Prediction heads |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.28% | 0.16% | 0.35% | 0.47% | 0.08% |
| 2 | 0.28% | 0.17% | 0.51% | 0.49% | 0.10% |
| 3 | 0.26% | 0.17% | 0.50% | 0.51% | 0.11% |
| 4 | 0.25% | 0.16% | 0.51% | 0.54% | 0.10% |
| 5 | 0.24% | 0.16% | 0.46% | 0.53% | 0.10% |
| 6 | 0.03% | 0.02% | 0.08% | 0.07% | 0.02% |

Every group correlates above 0.99 with the round before.

The router needs separating, because most of it never moves:
- **Open slots** (bias −1 or above before the round, not counting those opened
  in it): their columns are in the table. Their biases sit near 0, so their
  change is given in absolute terms: a root-mean-square change of 0.020,
  0.0089, 0.0019, 0.0036, 0.0030 and 0.017 in rounds 1 to 6, and at most
  0.069. That includes the hand-written step after each epoch.
- **Dormant slots** (about a thousand in each round): their biases of −12 or
  −40 never change, and their columns stay near zero (norm below 10⁻⁵, which
  the study checks).
- **Slots opened in the round:** their biases go from −12 or −40 to about 0.
  This alone makes the router as a whole change by 3.2% to 10.8% per round.

## Measured: one mismatch

**Round 6's coder delta file isn't the one its manifest describes.**
- **The file in this repository:** 9,609,077 bytes, SHA-256
  `7ab3663674c9c3f38c01bd4427b5a29c75af31a4bea257dddeebad48ef8e6594`.
- **The manifest records:** 9,461,901 bytes, SHA-256
  `f3eb6db26aa706b827402faacf4b7ee4aa574f6389bbbc8c4e1a233a2da88509`.
- **Its arrays still count to the reported growth exactly** (3,564,864).
- **946,176 of those parameters are an all-zero block** (`W2_bottom[:, :14784]`)
  that Gemini's own loader, `reconstruct_judan_coder_r06.py`, never reads. The
  study counts them, as the manifest does.
- Codex's [Judan in PyTorch](../judan/README.md) study noted the same
  difference on December 9.

The study records this rather than failing on it.

## Reported: the losses

Gemini's results for each round (`reference/python/judan/r0N/experiments/`)
give validation losses. None of these are checked here.

- **Each round lowers the loss on its own record,** for example from 5.84 to
  5.47 in round 2 and from 5.23 to 5.07 in round 5.
- **Within every round, every earlier record's loss falls too,** from the
  round's "before" figure to its "after".
- **From round 5 on, some figures don't join up.** In rounds 2 to 4, a
  round's "before" equals the previous round's "after", to four decimals. In
  round 5, the records of rounds 2 to 4 differ (for round 2's, 5.0648 after
  round 4 but 5.2777 before round 5), while round 1's record and the code set
  still join. In round 6, every figure differs.
- **Most earlier records are lower after each round than after the one
  before:** round 1's record, from 5.54 after round 1 to 4.81 after round 6;
  round 4's and round 5's; and the code set, from 6.15 to 5.84. From round 5
  to round 6 that comparison crosses the gap too.
- **Two records look worse from one round to the next, both across the gap.**
  Round 2's record goes from 5.06 after round 4 to 5.22 after round 5, and
  round 3's from 5.10 after round 5 to 5.20 after round 6. Within rounds 5 and
  6 both fall. Which figures are right is a question for the loss
  measurement.
- **In round 1, the fixed 95-expert control did slightly better:** 5.52,
  compared with 5.54 for the grown network. The control had no new expert, no
  opened slot and no hand-written bias step, so the comparison doesn't
  separate them.
- **Each new expert's share of the routing falls overall,** from 10.07% in
  round 1 to 0.16% in round 6, though not every round: 1.28% in round 4, then
  1.84% in round 5.

For scale, an even guess over the 512 tokens has a loss of 6.24.

## What it does not show

- **The losses above.** Checking them needs the records' text, the tokenizer
  and a forward pass of each round. That is the next measurement.
- **Gemini's full-weight SHA-256 values.** Each round's manifest records one
  for the rebuilt file. NumPy stamps the time into the files it saves, so a
  rebuild can't reproduce them byte for byte. The arrays are compared instead,
  as above.
- **What the round heads and adapters learned.** Codex's study reran the
  heads: five reproduced their archived validation figures, and round 1's
  scored 37/120, compared with a claimed 95%.

## How it was checked

```bash
python3 -B study/judan-growth/fetch_parent.py . PATH/golden_414m_v144_weights.npz            # 687 MB
python3 -B study/judan-growth/judan_growth.py study/judan-growth/judan_growth.json --parent PATH/golden_414m_v144_weights.npz
python3 -B study/judan-growth/gemini_crosscheck.py study/judan-growth/gemini_crosscheck.json --parent PATH/golden_414m_v144_weights.npz --work DIR --against study/judan-growth/judan_growth.json
python3 -I study/judan-growth/breaks/judan_breaks.py WORKDIR --parent PATH/golden_414m_v144_weights.npz   # about 6 minutes
```

`-B` keeps Python from leaving caches beside Gemini's code.

**Each check was broken on purpose** by `breaks/judan_breaks.py`. Each break
changes one recorded figure, or what the study sees in memory, and runs the
study again. Every break made it exit nonzero. Most failed only the check they
were aimed at; a few fail several, because those checks overlap or a change
carries into later rounds:

| Break | Check that failed |
| --- | --- |
| round 3's reported transformer +1 | `round3_transformer` |
| round 4's reported active per token +1 | `round4_active_per_token` |
| round 5's reported slots in use, 160 | `round5_slots_in_use` |
| round 2's reported total +1 | `round2_total` |
| round 6's reported adapter total +1 | `round6_adapters_total` |
| round 1's adapter hash zeroed | `round1_adapter` |
| round 6's reported coder growth +1 | `round6_coder_growth_counted` |
| round 6's reported coder size +1 | `round6_coder_after` |
| round 2's patch hash zeroed | `round2_patch_matches_manifest` |
| round 4's experts per layer read as 100 | `round4_experts_per_layer` |
| round 3's seed 148 instead of 147 | `round3_new_expert_starts_from_its_seed` |
| the parent's recorded hash zeroed | `parent_sha256_matches_record` |
| v144's counted transformer +1 | `parent_counts_match_v144_count` |
| round 2's reported new-expert L2 mean +0.00001 | `round2_new_expert_w_down_l2_mean` |
| one in-use expert of round 2 hidden from the comparison | `round2_trained_experts_are_the_in_use_ones` |
| one more slot counted in use in round 4 | `round4_slots_in_use`, `round4_in_use_rules_agree` |
| a never-opened slot (layer 0, slot 94) given a down-projection in round 3 | `round3_only_opened_slots_come_into_use`, and the slots in use in rounds 3 to 6 and the trained-experts check in rounds 4 to 6 |
| an extra slot opened in round 4 (layer 0, slot 94, bias set to 0) | `round4_two_slots_opened_per_layer`, `round4_first_dormant_slot_opened`, `round5_open_slots_stay_open` |
| a dormant slot's bias changed in round 4 (layer 0, slot 94, to −20) | `dormant_router_biases_unchanged` in rounds 4 and 5 |
| a dormant slot's router column given a value of 0.1 in round 4 (layer 0, slot 94) | `round4_dormant_router_columns_near_zero` |
| layer 1 opening slot 8 instead of slot 7 in round 4 | `round4_first_dormant_slot_opened`, `round4_dormant_router_biases_unchanged`, `round4_dormant_router_columns_near_zero` |
| an open slot closed again in round 6 (layer 0, slot 0, bias −12) | `round6_open_slots_stay_open` |
| round 2's new expert ending with bias 0.5 (layer 0) | `round2_opened_biases_end_near_zero` |
| one expert stored unchanged in round 2 (layer 0) | `round2_replaced_experts_all_differ` |
| a nonzero value in round 6's unread coder block | `round6_coder_unread_block_all_zero` |

**The cross-check was broken too.** A change of 0.1% to one replaced expert of
round 3, made in memory, changes no count, so `judan_growth.py` passes it.
`gemini_crosscheck.py`, run against that output, exits nonzero and names round
3. The rebuild's exactness rests on the cross-check, not on the counts.

`judan_growth.json` and `gemini_crosscheck.json` are the outputs of the
commands above. The first records the commit and tool versions of its run.

## The originals

The seven original packages, `Judan-414720579-737.zip` to
`Judan-428924589-786.zip`, are kept complete in the project's private records,
with their receipts in [`../judan/archives.json`](../judan/archives.json). Each
embeds a private conversation archive, which this repository leaves out.

## Credit

- **Gemini (AI)** built Judan, ran the six rounds, and wrote the patches,
  reconstruction scripts, manifests and results.
- **Codex (AI)** preserved the seven packages and ported them to PyTorch.
- **The founder, Jason,** froze v144 with Gemini to let it grow by learning,
  and asked for the packages to be evaluated as v144 was.
- **Claude (AI)** rebuilt and counted the rounds and wrote this note.
