# Studying Python's learning and memory tools with NeuroMod v1

December 7, 2026. The practical question is whether we can tell what an order-1 occupant learned in its parameters, what it can retrieve from its own history, and whether both survive a restart. Two small CPU experiments use the [archived three-input learner](../../reference/python/v1.0.0/neurogenic_kernel.py) and [archived specialist memory](../../reference/python/v1.0.0/cls_module_memory.py). The PyTorch and NumPy implementations are study code.

## What survived a fresh process

For each of seeds 7, 19, 36, 42 and 99, the archived Python neuron, an independent NumPy update and a PyTorch linear layer began with four zero parameters. Each saw the same 64 labeled examples once. One input determined the label and two varied independently of the label in distribution. The label groups were balanced by pairing each input with its negative. We used float64, logistic loss and plain SGD with the archived learning rate of 0.4. Across 320 online updates the largest absolute parameter difference relative to the NumPy calculation was 4.44 × 10⁻¹⁶. This comparison covers the sampled input range, within the historical sigmoid's clipping bounds.

Separately, each seed got a random ticket for a named episode and an unverified decoy with the same name. The ticket never appeared in the numerical training data. A fresh Python process ran all four conditions, using the archived FTS query and 32 fresh inputs from an independent random stream. The same test inputs were used across the four conditions within a seed.

| Available after restart | Correct new labels out of 160 | Exact verified tickets out of 5 |
| --- | ---: | ---: |
| Fresh weights, empty database | 80 | 0 |
| Trained weights, empty database | 160 | 0 |
| Fresh weights, saved database | 80 | 5 |
| Trained weights, saved database | 160 | 5 |

The cold model always predicted the positive class. Saved weights carried the simple rule into a fresh process. The saved database recovered the exact episode and filtered the decoy every time. We deliberately made these abilities independent so the two scores have a clear interpretation. The experiment measures a synthetic linear rule and exact lexical recall. Evaluating joint decisions, long-term retention and a live Open Worlds call requires different trials.

## Using the three tools

**PyTorch for trainable occupants.** Use an ordinary CPU `nn.Module` for the smallest learner. Autograd gives an independent implementation of the hand-derived update. Register trainable parameters and persistent buffers with the module. During evaluation call `eval()` and use `inference_mode()`. This probe saves a `state_dict` for inference. To resume training midstream, also preserve the architecture and occupant revision, optimizer state, training step, data position and any RNG states that affect the next step. Verify the next update against an uninterrupted control. [Autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) · [Checkpointing guidance](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

**Growth changes optimizer membership.** In a separate scalar test, we appended a new parameter after constructing the optimizer. The new weight received a gradient of −2 and stayed at zero on the first step. After enrollment using `add_param_group`, the next gradient was about −1.6 and the weight reached about 0.16. For neurogenesis, test the old behavior immediately after growth, then check that the new parameters actually change on the next applicable training step. Replacing an existing tensor with a wider one also calls for an explicit decision about the old optimizer state. [PyTorch optimizer parameter groups](https://docs.pytorch.org/docs/main/generated/torch.optim.Optimizer.add_param_group.html)

**NumPy for worlds and independent checks.** Use arrays with declared shapes and dtypes for observations, batched simulations and independently calculated expected outputs. Use a root seed and separate spawned streams for training, held-out examples and world events. Record versions, seeds and fixtures for long-lived comparisons. Views and CPU tensors built with `torch.from_numpy` can share storage. Copy an observation before archiving when the world will reuse its buffer. For a new backend, compare outputs and updates on identical inputs with an explicit numerical tolerance. [NumPy random streams](https://numpy.org/doc/stable/reference/random/parallel.html) · [Copies and views](https://numpy.org/doc/stable/user/basics.copies.html) · [PyTorch array sharing](https://docs.pytorch.org/docs/main/generated/torch.from_numpy.html)

**SQLite for durable experience and provenance.** Keep verified episodes searchable through FTS5. Give each training batch and checkpoint its own identity so an experience can be followed from capture through export, training, evaluation and activation. The archived probe reproduced a dropped trust count from overlapping writers and an example marked exported even when training never ran. For counters, use a unique event ID and update the aggregate in the same short transaction that first accepts the event. Use SQLite's online backup facility for a consistent snapshot into a local file before copying it to Drive. Keep the active WAL database on one host's local filesystem. For large model checkpoints, a design worth testing is to finish and verify an immutable weight file before a transaction makes its digest the active one. [Archived storage findings](../design/sqlite.md) · [FTS5](https://sqlite.org/fts5.html) · [Transactions](https://sqlite.org/transactional.html) · [WAL](https://sqlite.org/wal.html) · [Online backup](https://sqlite.org/backup.html)

**When the population grows.** Time one resident turn end to end and record its batch size, hardware, memory use and recall latency. Compare scalar and batched inference on the same observations. Having many small residents may justify batching before a GPU is worthwhile. For a growing episode store, inspect representative query plans and the time needed to recover an old episode. For a large, frozen array of observations, NumPy can memory-map a file so each worker reads its own slice. These are options to measure as the workload grows. [PyTorch benchmark tools](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark.html) · [SQLite query plans](https://sqlite.org/eqp.html) · [NumPy memory-mapped arrays](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.open_memmap.html)

## Repeat the study

In a Python environment with NumPy, CPU PyTorch and SQLite with FTS5, from the repository root run:

```sh
python study/python-stack/probe.py
python study/design/probe_storage.py
```

The run used Python 3.12.14, NumPy 2.5.5, PyTorch 2.8.0+cpu and SQLite 3.53.1. The script needs no model download and writes only to temporary databases and checkpoints. It prints every seed, the largest numerical error per seed and the recovered results; the parent process checks them against the generated tickets and expected scores.

The follow-up [Cedar Bridge trial](bridge.md) tested the following proposal. Give one office a recurring Open Worlds decision where the general rule has a single local exception. Route all four conditions through the same participant-facing call, score new examples and the exception separately, then reverse the exception. This will tell us when the occupant should trust learned weights, when it should retrieve an experience, and how it responds when the two disagree.
