# Judan: how v144 grew by learning

After v144, Gemini froze NeuroMod's design and let it grow by learning. The
network, Judan, read the project's history one record at a time. In each of
six rounds it added one routed expert to each of its twelve layers and trained
on the new record. This study rebuilds every round from the weights and checks
what Gemini reported for each.

Each claim is labelled **measured** (counted or computed here from the
weights), **reported** (Gemini's figure, not checked here), or **not checked**.

## How the rounds are stored and rebuilt

Each round is a sparse patch in `reference/python/judan/r01` to `r06`. The
patch holds the dense arrays in full and only the routed experts that training
changed. Gemini's reconstruction script for each round rebuilds it from the
round before:
1. add a routed expert to every layer, from a fixed seed (145 to 150), with
   its down-projection at zero and its router bias at −12;
2. overlay the patch.

Round 1 starts from v144's stage-0 weights, whose 414,720,579 parameters
`study/v144-parameter-count` verified.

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

| Round | Record learned | Experts per layer | Transformer | Active per token | Expert slots in use | Total | Growth |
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
- A slot is **in use** when its down-projection isn't all zero. Gemini's
  "active expert slots" are the same count.

## Measured: what each round's training changed

**Training changed the experts in use, and only those.** In every layer of
every round, the experts the patch replaced are exactly the ones in use after
it. None stopped being in use.

**The experts in use grew from 53 to 175.** Each round, some of v144's dormant
slots woke, and so did some experts added in earlier rounds:

| Round | v144 slots woken | Earlier rounds' experts woken | This round's new experts learning | In use after |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12 | 0 | 12 of 12 | 77 |
| 2 | 12 | 0 | 11 of 12 | 100 |
| 3 | 10 | 0 | 9 of 12 | 119 |
| 4 | 6 | 2 | 8 of 12 | 135 |
| 5 | 13 | 4 | 7 of 12 | 159 |
| 6 | 7 | 4 | 5 of 12 | 175 |

A new expert "learns" when its down-projection leaves its zero start.

**The new experts learn less each round.** The mean L2 norm of a new expert's
down-projection is 0.00336 in round 1, then 0.00209, 0.00138, 0.00089 and
0.00079, and 0.00004 in round 6. These equal the reported figures. Its gate and
up projections barely move from their seeded start, by at most 2 × 10⁻⁶.

**The rest changes a little each round**, as continued training does. The
relative change since the round before:

| Round | Attention | Shared expert | Router (old columns) | Embeddings and output | Prediction heads | Replaced experts, median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.28% | 0.16% | 3.2% | 0.47% | 0.08% | 3.1 × 10⁻⁴ |
| 2 | 0.28% | 0.17% | 3.2% | 0.49% | 0.10% | 2.2 × 10⁻⁴ |
| 3 | 0.26% | 0.17% | 3.2% | 0.51% | 0.11% | 3.6 × 10⁻⁶ |
| 4 | 0.25% | 0.16% | 7.3% | 0.54% | 0.10% | 3.0 × 10⁻⁶ |
| 5 | 0.24% | 0.16% | 10.7% | 0.53% | 0.10% | 2.1 × 10⁻⁶ |
| 6 | 0.03% | 0.02% | 10.8% | 0.07% | 0.02% | 1.7 × 10⁻⁷ |

The last column is the median over the replaced experts' arrays that weren't
all zero before. Every group correlates above 0.99 with the round before.

## Measured: one mismatch

**Round 6's coder delta file isn't the one its manifest describes.**
- **The file in this repository:** 9,609,077 bytes, SHA-256
  `7ab3663674c9c3f38c01bd4427b5a29c75af31a4bea257dddeebad48ef8e6594`.
- **The manifest records:** 9,461,901 bytes, SHA-256
  `f3eb6db26aa706b827402faacf4b7ee4aa574f6389bbbc8c4e1a233a2da88509`.
- **Its arrays still count to the reported growth exactly** (3,564,864).
- Codex's [Judan in PyTorch](../judan/README.md) study noted the same
  difference on December 9.

The study records this rather than failing on it.

## Reported: what the learning did

Gemini's results for each round (`reference/python/judan/r0N/experiments/`)
give validation losses. None of these are checked here.

- **Each round lowers the loss on its own record,** for example from 5.84 to
  5.47 in round 2 and from 5.23 to 5.07 in round 5.
- **Earlier records keep improving, rather than being forgotten.** The loss on
  round 1's record is 5.54 after round 1, then 5.24, 5.07, 4.97, 4.86 and 4.81.
  The loss on the code set goes from 6.15 to 5.84.
- **In round 1, training without the new expert did slightly better:** 5.52
  for the fixed 95-expert control, against 5.54 with the new expert.
- **Each new expert's share of the routing falls** from 10.07% in round 1 to
  0.16% in round 6.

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
  scored 37/120 against a claimed 95%.

## How it was checked

```bash
python3 study/judan-growth/fetch_parent.py . PATH/golden_414m_v144_weights.npz            # 687 MB
python3 study/judan-growth/judan_growth.py study/judan-growth/judan_growth.json --parent PATH/golden_414m_v144_weights.npz
python3 study/judan-growth/gemini_crosscheck.py study/judan-growth/gemini_crosscheck.json --parent PATH/golden_414m_v144_weights.npz --work DIR --against study/judan-growth/judan_growth.json
```

**Each check was broken on purpose** by `breaks/judan_breaks.py`. Each break
changes one recorded figure and runs the study again; every break failed only
the check it was aimed at:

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
| one in-use expert of round 2 hidden from the comparison | `round2_trained_experts_are_the_in_use_ones` |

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
- **The founder, Jason,** froze v144 to let it grow by learning, and asked for
  the packages to be evaluated as v144 was.
- **Claude (AI)** rebuilt and counted the rounds and wrote this note.
