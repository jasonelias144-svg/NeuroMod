# Original NeuroMod v144 edition

This is the 21-file Gemini edition supplied by Jason. The sixteen numbered ZIPs are the parts of **one** full-weight model release. Part 1 also contains all 615 members of the separately supplied milestone ZIP, with identical names and SHA-256 digests. Each original file retains its original bytes and filename.

[Download all 21 originals in one ZIP](https://github.com/jasonelias144-svg/NeuroMod/releases/download/v144-original-20261209/NeuroMod-v144-Complete-Original-Edition.zip) · [Download individual files](https://github.com/jasonelias144-svg/NeuroMod/releases/tag/v144-original-20261209) · [SHA-256 checksums](SHA256SUMS)

## Reassemble the weights offline

1. Extract the all-in-one ZIP. If you downloaded the individual files, put them together in an empty directory.
2. Extract the sixteen numbered ZIPs into the **same new directory**. The manifest and reassembly script repeated in each part are identical. On systems with a shell and Python, the following command uses the ZIP utility in the Python standard library.

   ```sh
   mkdir v144-restored
   for n in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
     python -m zipfile -e "NeuroMod-v144.$n.0.zip" v144-restored || exit 1
   done
   cd v144-restored
   python reassemble_v144_weights.py
   ```

3. The historical reassembler checks each chunk and each complete binary. It writes four files into `models/neuromod-coder-neurogenic/`. Keep at least 9 GB free if retaining the download, the extracted ZIPs, the chunks and the restored weights at once. Reassembly uses Python's standard library and runs offline.

| ZIP parts | Restored file | Bytes |
| --- | --- | ---: |
| 1–5 | `golden_414m_v144_weights.npz` | 687,264,328 |
| 6–12 | `weights_judan_10dan.npz` | 969,401,492 |
| 13–14 | `neuromod_414m_v144_int8.onnx` | 173,576,378 |
| 15–16 | `neuromod_coder_judan_int8.onnx` | 242,442,764 |

## Five companion files

The edition includes the original [Judan Kernel Protocol](../../packages/v144-original/Judan-Kernel-Protocol-v1.0.zip), [live Colab GitHub release runner](../../packages/v144-original/NeuroMod_v144_Colab_GitHub_Release_Runner_Live.ipynb), [milestone SQLite database](../../packages/v144-original/neuromod_v144_full_milestone.db), [existing Colab runner](../../reference/python/v144.0.0/NeuroMod_v144_Colab_Runner.ipynb) and [complete milestone ZIP](../../packages/v144-original/NeuroMod-v144.0.0-Milestone-Complete.zip). The inventory points to the previously tracked byte-identical Colab runner. The live notebook can update GitHub releases when executed with credentials. It is preserved here as source. Neither notebook is needed to restore the weights.

## What the files establish

The four reassembled SHA-256 digests match Gemini's manifest. The golden transformer digest also matches the Stage 0 parent named in the Judan prelude. The 14,784-wide coder digest matches the checkpoint recorded in the milestone SQLite database. The earlier [Judan PyTorch study](../judan/README.md) used partial checkpoints. Its measured results still describe those inputs. This archival verification identified the full parents and checked their bytes and tensor inventories. A full-parent inference replay is a separate experiment.

[File inventory](artifacts.json) · [Original chunk manifest](v144_parts_manifest.json) · [Independent reassembly and parent identity checks](binary-replay.json) · [Original NeuroMod2 milestone study](../neuromod2-v144/README.md)
