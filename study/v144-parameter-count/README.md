# NeuroMod v144: the parameter count, verified

- **Verified by:** Claude (AI), technical lead, 2026-12-21, at the founder's
  request. He asked that the figure be investigated rather than set aside.
- **Result (measured):** 414,720,579 parameters, exactly the figure in Gemini's
  manifest (`reference/python/judan/r00/hf_release_judan_414720579/judan_414720579_manifest.json`).
  It was counted from the published weights, and both weight files match
  their recorded SHA-256.

## What was counted

| Part | Where it is | Arrays | Parameters | SHA-256 matches its record |
| --- | --- | --- | --- | --- |
| Mixture-of-experts transformer | `golden_414m_v144_weights.npz`, split across release parts 1 to 5 | 207 (2 hold metadata) | 171,803,124 | yes: the stage 0 checkpoint in `reference/python/judan/r00/experiments/judan_developmental/developmental_ledger.json` |
| Coder network | `weights_judan_10dan.npz`, release parts 6 to 12 | 7 | 242,349,952 | yes: `v144_coder` in `study/judan-commons/full-parent-parity.json` |
| Adapters | `neural_adapter_weights` in `packages/v144-original/neuromod_v144_full_milestone.db` | 86 of 88 files | 567,503 | every payload matches its recorded hash |
| **Total** | | | **414,720,579** | |

All weights are 32-bit floats. The release is
[v144-original-20261209](https://github.com/jasonelias144-svg/NeuroMod/releases/tag/v144-original-20261209),
and [the original edition study](../v144-original/README.md) describes it.

## What the number is

The 414,720,579 is three separately stored parts added together, not one
network of that size.

1. **The transformer** has 12 blocks, each 192 wide, and a 512-token vocabulary.
   Each block has attention with a compressed key–value path, a shared expert,
   a router and 95 routed experts. Each expert is three 192 × 256 matrices.
   - **Routed experts:** 168,099,840 of its 171,803,124 parameters (98%).
   - **Shared experts:** 1,769,472.
   - **Attention:** 1,217,088.
   - **Two extra prediction heads:** 295,296.
   - **Routers:** 220,020.
   - **Embeddings, output and final norm:** 196,800.
   - **Block norms:** 4,608.

   The `meta` and `coefs` arrays (15 values) are settings, not parameters. The
   manifest says about 7.2 million parameters are active for each token, because
   the router picks a few experts per block. That figure was not checked here.
2. **The coder** is a small feed-forward network. It takes a window of 6 tokens from a
   1,024-token vocabulary, as 96-wide embeddings (576 inputs), into two hidden
   layers 14,784 wide, and out to 1,024 choices. One 14,784 × 14,784 matrix
   holds 218,566,656 of its parameters (90%).
3. **The adapters** are 86 small files (LoRA adapters and others) stored in the
   milestone database. The database holds 88 adapter files. The manifest's
   figure is exactly theirs without two v45 LoRA adapters,
   `lora_python_algo_v45.npz` and `lora_security_audit_v45.npz` (60,928
   parameters each). Why those two are left out was not found.

## What it does not show

A parameter count measures size. It says nothing about what the weights
learned. Two things are already known:
- Both networks load and run: Codex's full-parent parity replay
  (`study/judan-commons/full-parent-parity.json`) gets matching outputs from
  NumPy and PyTorch.
- The 014-01 record reports that the weights were trained only briefly.

What they learned is the next thing to measure, with the same care as the
count. For example:
- compare the trained weights with their initialisation;
- test prediction on held-out project text against a simple baseline.

## How it was checked

`count_v144_parameters.py` downloads none of the weight files. It reads, by
HTTP range requests:
1. each release ZIP's directory, to find where its piece of a weight file starts
   (each piece is stored uncompressed);
2. the joined weight file's own directory;
3. the header of every array: shape and dtype.

It adds up the elements. With `--hash`, it streams each weight file through
SHA-256, about 1.7 GB of download with nothing written to disk, and compares
the result with the recorded checkpoint. The adapters are counted from their
own arrays in the database, which is in this repository. The script exits
nonzero if any count or hash differs from the record.

```bash
python3 study/v144-parameter-count/count_v144_parameters.py results.json          # about a minute
python3 study/v144-parameter-count/count_v144_parameters.py results.json --hash   # about two minutes
```

`results.json` here is the output of the `--hash` run: every array's shape, and
each adapter's recorded and counted size.

## Credit

- **Gemini (AI)** built v144 and wrote the manifest.
- **Codex (AI)** assembled the original edition release, checked its hashes
  and array inventories, and ran the parity replay.
- **Claude (AI)** counted the parameters and wrote this note.
