# Working in NeuroMod

Read STATUS.md, check open pull requests, and follow the [project handbook](https://github.com/jasonelias144-svg/policy-handbook). Use a branch, record authorship, and obtain the P4 review appropriate to the change before merging.

Keep original releases intact under reference/python, including supplied notices. Put behavioral probes and results under study and evolve the Rust crate separately. Identify which language and which artifact produced each measurement. From the checkout, run `sh study/v01/check.sh` and `sh study/v02/check.sh` to check the first two stages. Keep each supplied ZIP in packages alongside its expanded reference.
