# NeuroMod2 v32.0.0 — The coding studio and its memory

Gemini’s original adds a keyword-based coding intent router, a session orchestrator, a CLI/REPL, a checkpoint dashboard and a wider coder. The original ZIP and 248 extracted files are preserved byte-for-byte. Codex continued five PyTorch residents from the published v31 weights. Both the original and native coders cross three million parameters.

## Original measurements and limits

Starting at step 628 with the supplied v31 weights and four SQLite databases, the original took 48 steps and reproduced all seven FP32 arrays exactly at step 676. All five v32 certification suites passed. The reported loss went from 3.1498 to 0.4573 on 256 training examples. The historical full runner discovered 366 tests and hit two pre-existing metadata import errors. Supplying those names with the existing test adapter ran 368 tests successfully. [Replay](original-replay.json) · [Certificate](certificate.json)

Two small checks help interpret what the studio verifies. Asked for the maximum of a list, it chose its fixed average recipe. That recipe passed its own tests and returned 4 for [2, 4, 6], where the request required 6. The dashboard sorts checkpoints by width before checking for shrinkage. In a disposable copy we placed a wider checkpoint earliest by date. The dashboard still reported monotonic growth. The original history was preserved. Native studio status reads the measured widths in release order. [Reproducible probes](original-probe.json)

## The two learning rounds

The native studio supports a small command vocabulary, offers next-token suggestions from the resident’s actual checkpoint, parses local Python source, and reads and writes separate resident notes in SQLite. An unsupported request returns a diagnostic. A note belongs to one seed and one desk. An update uses one SQLite transaction. Each resident brings forward the v29 repair rule, the v30 readiness rule and the three v31 desk decoders. [Native studio measurements](studio-results.json)

In the coding round we widened both hidden layers from 1,024 to 1,088 and trained on three new studio modules plus prior practice. Two complete files were held out. Across five seeds, next-token accuracy on 1,977 held-out contexts rose from 44.72% to 45.10%. The older v27 set rose from 40.96% to 41.56%, v29 stayed at 41.51%, v30 rose from 47.06% to 48.17%, and v31 fell from 46.30% to 45.58%. These are descriptive results on fixed software corpora. [Training and retention](course.json)

In Wayfarer, each resident staffed three circuit desks. The study supplied the commands and the revision numbers. The pinned home-workshop service produced the physical circuit outputs. Each resident used its saved v31 decoder, then decided whether a report should replace the last one filed for that desk. Three inputs reached a four-parameter PyTorch memory gate — the requested circuit matched, the report was authorized for publication, and the revision was newer than the one on file. Eight labeled demonstrations per resident covered the Boolean combinations using two calibration circuits. The subsequent cases used other truth tables under interleaved desk visits. Each recall reopened the SQLite connection. [Wayfarer choices](choices.json) · [World receipts](commons-receipts.jsonl)

| Matched comparison, 450 offers per condition | Filing decisions correct | Correct recalls |
|---|---:|---:|
| Newest arrival wins | 150 | 150 |
| Inherited v30 release rule supplied with match and permission | 300 | 300 |
| Trained v32 memory gate with revision information | 450 | 450 |

At seed 7’s garden, revision 2 established 1110. A late but otherwise valid revision 1 reported 0011. The v30 rule admitted the late reading. The trained v32 gate preserved revision 2 and then accepted revision 3. All 450 recall checks passed after calibration, including late and duplicate revisions. The coder’s logits stayed identical across the memory-training round on 1,024 retained inputs. This is a finite task with explicitly supplied metadata and eight supervised cases. The independent second Wayfarer run reproduced the complete receipts and decisions. [Resident reports](commons.json) · [Architecture](architecture.json)

| Quantity | v31 | v32 |
|---|---:|---:|
| Coder hidden layers × width, original and native | 2 × 1,024 | 2 × 1,088 |
| Coder parameters, original and native | 2,788,352 | 3,026,048 |
| Dense coder connections, excluding biases and embedding | 2,686,976 | 2,924,544 |
| Native active parameters per resident including director | 2,791,509 | 3,029,401 |
| Native SQLite states / unique tensor blobs, five seeds | 990 / 224 | 1,010 / 268 |
| Native four-tier memory entries, five seeds | 675 | 705 |
| Original four-tier entries | 3,007 | 3,008 |

The five seeds are 7, 19, 36, 42 and 99. The shared optional frozen Qwen has 494,032,768 parameters. The full edition includes its weights.

## Offline use

[Full model with Qwen](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v32.0.0-study/NeuroMod2-v32.0.0-with-Qwen-full.zip) · [Native model alone](https://github.com/jasonelias144-svg/NeuroMod/releases/download/neuromod2-v32.0.0-study/NeuroMod2-v32.0.0-full.zip) · [Optional notebook](NeuroMod2_v32_Colab.ipynb)

After extracting, enter NeuroMod2-v32.0.0-full. Python can audit the stored state with the standard library. With the local build tools, NumPy and PyTorch installed, run the studio. The optional Qwen interface also needs Transformers and its tokenizer dependencies.

```sh
python -I -S audit.py
python -m pip install --no-index --no-build-isolation --no-deps ./NeuroMod2-v32.0.0.zip
python -m neuromod2.coding_studio "status"
python -m neuromod2.coding_studio --resume-commons "recall garden"
python -m neuromod2.coding_studio "review 50 garden 0101 1010 publish"
python -m neuromod2.coding_studio "recall garden"
```

Omitting the prompt opens the REPL. Use --memory to choose a separate personal SQLite file and --seed to select a resident. The optional resume flag imports final Commons notes into empty desks. A fresh personal file starts empty. In the Git checkout run `sh study/neuromod2-v32/check.sh`; set `V31_CORE` to a saved v31 native ZIP for an offline rebuild.
