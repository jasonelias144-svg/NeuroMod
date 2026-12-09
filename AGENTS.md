# Working in NeuroMod

Read STATUS.md, check open pull requests, and follow the [project handbook](https://github.com/jasonelias144-svg/policy-handbook). Use a branch, record authorship, and obtain the P4 review appropriate to the change before merging.

Keep original releases intact under reference/python, including supplied notices. Put behavioral probes and results under study and evolve the Rust crate separately. Identify which language and which artifact produced each measurement. From the checkout, run `sh study/v01/check.sh`, `sh study/v02/check.sh`, `sh study/v03/check.sh` and `sh study/v04/check.sh` to check the first four stages. Keep each supplied ZIP in packages alongside its expanded reference.

Keep the office and its occupant separate. Define the role's responsibility, ID, architectural order and typed input/output contract. Appoint the smallest local implementation that can perform that task. Its model, parameters and learned state belong to the occupant. Start with the native role in routine stage checks and score the behavior introduced by the stage. A focused contract test covers replacement. Live comparisons with larger models are optional experiments when a backend or research question calls for them. [Role design and previous experiments](study/models/README.md).

For each historical stage, locate its source in the [engineering decision register](study/design/README.md) and name the behavior demonstrated by the Rust reconstruction. Preserve the distinction between an original design request, a transcript report and a reproduced result.
