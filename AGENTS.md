# Working in NeuroMod

Read STATUS.md, check open pull requests, and follow the [project handbook](https://github.com/jasonelias144-svg/policy-handbook). Use a branch, record authorship, and obtain the P4 review appropriate to the change before merging.

Claude is the [technical lead](https://github.com/jasonelias144-svg/policy-handbook/blob/main/GOVERNANCE.md#roles). Send proposed changes to Claude for a recorded P4 decision at the exact commit. Codex contributes code, experiments and independent review where eligible.

Keep original releases intact under reference/python, including supplied notices. Put behavioral probes and results under study and evolve the Rust crate separately. Identify which language and which artifact produced each measurement. From the checkout, run `sh study/v01/check.sh`, `sh study/v02/check.sh`, `sh study/v03/check.sh` and `sh study/v04/check.sh` to check the first four stages. Keep each supplied ZIP in packages alongside its expanded reference.

Keep the office and its occupant separate. Define the role's responsibility, ID, architectural order and typed input/output contract. Appoint the smallest local implementation that can perform that task. Its model, parameters and learned state belong to the occupant. Start with the native role in routine stage checks and score the behavior introduced by the stage. A focused contract test covers replacement. Live comparisons with larger models are optional experiments when a backend or research question calls for them. [Role design and previous experiments](study/models/README.md).

For each historical stage, locate its source in the [engineering decision register](study/design/README.md) and name the behavior demonstrated by the Rust reconstruction. Preserve the distinction between an original design request, a transcript report and a reproduced result.

Every native release includes a direct full ZIP with explicit weights in a populated SQLite database, complete local source, an inventory, and a tested offline path. Retain originals byte-for-byte. A separate lightweight Colab option may reproduce or explore the same edition. Verify the downloadable full package in a fresh process before reporting the release.

For each NeuroMod2 release, include a previous-to-current architecture comparison in the study, in the full download, and at the bottom of the handoff immediately before its single direct full-package link. Count original and native architectures separately. Report width, layers, connections and parameter counts where measured, distinguish buffers from trainable parameters and database rows, label control snapshots and keep the five seeds separate. Record unchanged geometry and identify any unavailable counts.

From v17 onward, follow [the two-round release workflow](study/RELEASE-WORKFLOW.md). Run the original and rebuilt course first, then exercise the saved model on different tasks inside Wayfarer Commons. Archive both checkpoints, the world's receipts and the held-out comparison.

State how the Commons exercise relates to the first round, preserve the identity of the model across both rounds, and measure retention alongside the new skill.
