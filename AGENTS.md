# Working in NeuroMod

Read STATUS.md, check open pull requests, and follow the [project handbook](https://github.com/jasonelias144-svg/policy-handbook). Use a branch, record authorship, and obtain the P4 review appropriate to the change before merging.

Keep original releases intact under reference/python, including supplied notices. Put behavioral probes and results under study and evolve the Rust crate separately. Identify which language and which artifact produced each measurement. From the checkout, run `sh study/v01/check.sh` for the v1.0.0 stage.

Every native release includes a direct full ZIP with explicit weights in a populated SQLite database, complete local source, an inventory, and a tested offline path. Retain originals byte-for-byte. A separate lightweight Colab option may reproduce or explore the same edition. Verify the downloadable full package in a fresh process before reporting the release.
