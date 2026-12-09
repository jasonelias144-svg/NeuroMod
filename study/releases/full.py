"""Freeze a full local edition. Only the release builder needs PyTorch."""

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import torch

from neuromod2 import BinaryNeuron, Memory

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ROOT / "packages"
SEEDS = (7, 19, 36, 42, 99)
ROLES = (
    (
        "sign",
        "sign.samples",
        "cue",
        "decoy",
        "cue.samples",
        "decoy.samples",
        "balance",
        "flat_control",
        "executive.before",
        "executive.after",
    ),
    ("radio.before", "radio.after", "radio.permutation"),
    (
        "senses",
        "senses.samples",
        "studio.clean",
        "studio.detuned",
        "studio.vocabulary",
        "studio.tone",
        "practice.course",
        "practice.settings",
        "practice.senses",
    ),
    ("embodiment", "embodiment.samples", "embodiment.visits"),
    (
        "perspective",
        "perspective.stages",
        "perspective.archive",
        "oak.years",
        "inquiry.journals",
    ),
    (
        "triage",
        "triage.cases",
        "field",
        "field.missions",
        "science.trials",
        "peer.beliefs",
        "teaching.lessons",
        "foresight.episodes",
    ),
    (
        "constellation",
        "council",
        "constellation.traces",
        "council.decisions",
        "apprenticeship.traces",
        "kernel.traces",
        "codex.missions",
        "codex.calibration",
    ),
    (
        "release",
        "peace.table",
        "strategy.calibration",
        "peace.sessions",
        "rhythm.sessions",
        "field.sessions",
        "release.sessions",
        "release.probes",
        "strategy.missions",
        "strategy.memory",
    ),
    (
        "way.evidence",
        "way.geometry",
        "way.calibration",
        "way.cases",
        "way.ranks",
        "way.threshold_memory",
        "way.geometry_memory",
        "way.revision_memory",
        "way.mastery_memory",
        "way.capstone",
    ),
    (
        "mind.alert",
        "mind.frames",
        "mind.shield",
        "mind.calibration",
        "mind.alert_cases",
        "mind.transfers",
        "mind.ledgers",
        "mind.combined",
    ),
    (
        "opposites.bridge",
        "opposites.calibration",
        "opposites.routes",
        "opposites.census",
        "opposites.ledgers",
        "opposites.combined",
    ),
    (
        "dynamics.feedback",
        "dynamics.calibration",
        "dynamics.rehearsals",
        "dynamics.ledgers",
        "dynamics.combined",
    ),
    (
        "synthesis.patch",
        "synthesis.calibration",
        "synthesis.patches",
        "synthesis.ledgers",
        "synthesis.combined",
    ),
    (
        "patterns.lantern",
        "patterns.calibration",
        "patterns.trials",
        "patterns.ledgers",
        "patterns.combined",
    ),
    (
        "resonance.reader",
        "resonance.calibration",
        "resonance.trials",
        "resonance.ledgers",
        "resonance.combined",
    ),
    (
        "systems.amplifier",
        "systems.growth",
        "systems.calibration",
        "systems.trials",
        "systems.ledgers",
        "systems.combined",
    ),
    (
        "poetics.foundation",
        "poetics.practice",
        "poetics.ledgers",
        "poetics.combined",
        "commons.reader",
        "commons.trials",
        "commons.results",
    ),
    (
        "plaza.entry",
        "plaza.calibration",
        "plaza.bench",
        "errand.return",
        "errand.walks",
        "errand.results",
    ),
    (
        "presence.entry",
        "presence.calibration",
        "presence.bench",
        "greeting.coarse",
        "greeting.return",
        "greeting.trials",
        "greeting.probes",
        "greeting.results",
    ),
    (
        "timing.entry",
        "timing.samples",
        "timing.bench",
        "rendezvous.warm",
        "rendezvous.consolidated",
        "rendezvous.intervals",
        "rendezvous.trials",
        "rendezvous.scores",
    ),
    (
        "metric.entry",
        "metric.samples",
        "metric.holdout",
        "metric.bench",
        "survey.paced",
        "survey.mapped",
        "survey.trials",
        "survey.scores",
    ),
    (
        "buffer.entry",
        "buffer.examples",
        "buffer.holdout",
        "buffer.bench",
        "window.adapted",
        "window.trials",
        "window.scores",
    ),
    (
        "ear.entry",
        "ear.examples",
        "ear.holdout",
        "ear.probes",
        "counterpoint.grown",
        "counterpoint.trials",
        "counterpoint.scores",
    ),
    (
        "canary.entry",
        "canary.examples",
        "canary.holdout",
        "canary.archive",
        "yard.grown",
        "yard.trials",
        "yard.scores",
    ),
    (
        "director.entry",
        "director.lessons",
        "director.holdout",
        "director.course",
        "exchange.grown",
        "exchange.trials",
        "exchange.scores",
    ),
    (
        "coder.entry",
        "coder.lessons",
        "coder.attempts",
        "coder.scores",
        "bench.grown",
        "bench.trials",
        "bench.scores",
    ),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(level, records):
    version = f"{level}.0.0"
    original = PACKAGES / f"NeuroMod-v{version}.zip"
    source = PACKAGES / f"NeuroMod2-v{version}.zip"
    title = f"NeuroMod2-v{version}-full"
    selected = {
        (seed, role): data for stage, seed, role, data in records if stage <= level
    }
    expected = {
        (seed, role) for seed in SEEDS for roles in ROLES[:level] for role in roles
    }
    if expected != selected.keys():
        raise ValueError("incomplete release state")
    readme = f"""# NeuroMod2 v{version} full offline edition

Unzip the entire directory. Run `python3 play.py`. Python 3 with its standard SQLite module is all this demonstration needs. No downloads, cloud account, training, or package installation are involved. The database is opened read-only.

Use `python3 play.py --list` for the roles, `python3 play.py --weights sign` for the exact values, and `python3 play.py --original` for the full historical executive. With the native dependencies installed, use the included `load_models.load(role, seed=7)` to restore a PyTorch module directly. For example, `load("cue")` restores a trained attention specialist. Choose a study seed with `--seed 19`. For example, SQL clients can directly query `SELECT role, seed, CAST(data AS TEXT) FROM states`. Each payload is ordinary lossless JSON, including every released parameter, centroid and learned counter in its role. The five seeds are separate checkpoints.

`model.sqlite` is also a ready-to-open native resident database. Its sign checkpoint and any radio convention and studio settings use the release's SQLite interfaces. For new experiments first make a writable copy. The source ZIP provides the full Python/PyTorch implementation, its other supplied checkpoints and tests. The historical ZIP preserves the complete original release, notices, simulators, supplied model data and original verification program. Run its `neuromod_cli.py verify dist/NeuroMod-O3-v{version}` from the extracted historical source directory using local Python. The native package requires PyTorch, NumPy and SQLite FTS5 to train and run its full research suite. Third-party runtimes are separate installations. Colab is optional.

The published native checkpoints are preserved as distributed. Additional study states were frozen from deterministic replays with seeds 7, 19, 36, 42 and 99. Synthetic sign and cue inputs and the current edition's sensory calibration examples are included where applicable. Exact package resources and upstream JSON files are also stored in the documents table. These are inference snapshots. Optimizer transient state and every intermediate training step are outside this edition. The model families in the original and native release are distinct. See manifest.json for hashes, provenance and contents.
"""
    if level == 4:
        readme += """
## The v4 expedition

For a first look use `python3 play.py`. The eight joint targets come directly from the stored controller. Inspect every motor and ranking weight with `python3 play.py --weights embodiment`.

With the included native source ZIP installed locally and its PyTorch and NumPy dependencies available, run `python3 mission.py --mission 1 --seed 7` from this directory for a full four-world mission. Add `--zero-prior` to compare it with the same starting conditions and the prior disabled. It loads the chosen stored model and uses the original worlds from the included Gemini ZIP. Working memory is a fresh temporary SQLite database. The release database stays read-only. Missions 1–4 and all five study seeds are available. See STUDY.md for the complete results.
"""
    if level >= 5:
        readme += """
## The v5 inquiry study

Run `python3 play.py --record 0` to read one observation through four saved perspectives. Use any index from 0 to 47 with any of the five seeds. The portable player performs inference from the actual weights. For a complete local run install the included native source ZIP with CPU PyTorch and NumPy and run `python3 inquiry.py --replay 7`. See STUDY.md for the seven experiments.

The oak/ directory holds five sealed example-memory shards, a catalog and verified backups for seed 7. The SQLite model contains the exact exemplars for all five seeds under oak.years. The seed-7 resident tables also contain the initial observations and their successive interpretations.
"""
    if level >= 6:
        readme += """
## The v6 discovery study

Run `python3 play.py --case 0` for a decision from the frozen triage model. Select any of 120 observations per seed. Compare the first action and final decision when additional measurements are available. The references in the output are scored after inference.

Use `python3 discovery.py --replay 7` to replay all six v6 experiments with the local native dependencies. The model database includes both new classifiers, all five seeds, every original v5 state, calibration observations and decision records. See STUDY.md for outcomes and limits.
"""
    if level >= 7:
        readme += """
## The v7 Living Codex study

Run `python3 play.py --council-turn 0` to seat both councils at an archived decision. Each seed contains 180 dilemmas. The portable player computes the choices directly from the SQLite weights and displays the recorded outcomes. Use `python3 codex_study.py --replay 7` with native dependencies for the five-study replay. STUDY.md gives the measured results and the assumptions in the simulator.
"""
    if level >= 8:
        readme += """
## The v8 stewardship study

Run `python3 play.py --handoff 0` to see the same simulated handoff with and without the resources the incoming team needs. The player computes readiness directly from the SQLite model. To try your own numbers, use `python3 play.py --readiness 72 87 90` (stability, capability, means on scales of 0–100).

With the native CPU dependencies installed, `python3 strategy_study.py --replay 7` replays all five v8 studies. The evidence and assumptions are in STUDY.md. The optional Colab kit can rebuild this full download.
"""
    if level >= 9:
        readme += """
## The v9 Formless Way study

Run `python3 play.py --camera-case 7` to replay a judgment from its story, camera readings, and earlier feedback. The portable player calculates the branch probabilities from the supplied weights. With the native dependencies installed, run `python3 way_study.py --replay 7` to replay all five studies. STUDY.md includes the paired comparison of one, two and selectively requested observations.
"""
    if level >= 10:
        readme += """
## The v10 Sovereign Mind study

Run `python3 play.py --seed 19 --alert-case 195` to see how verifying a synthetic urgent notice changed its disposition. The local player computes the decision from the stored coefficients. Use `python3 mind_study.py --replay 7` with the native dependencies for all five studies, including the paired cross-room memory experiment. See STUDY.md for details.
"""
    if level >= 11:
        readme += """
## The v11 Theory of Opposites study

Run `python3 play.py --bridge-case 0` and `python3 play.py --bridge-case 1` to compare two worlds with identical public room connections. The player reads the stored model weights and shows which door each route uses. With native dependencies, `python3 opposites_study.py --replay 7` replays five studies. See STUDY.md for the matched simulations and the exhaustive finite counts.
"""
    if level >= 12:
        readme += """
## The v12 dynamics study

Run `python3 play.py --rehearsal 1 --noise noisy` to compare two fitted timing decisions and the resulting trajectories. Switch to `--noise quiet` to revisit the same room. With the native dependencies installed, `python3 dynamics_study.py --replay 7` reproduces all five v12 studies. The full database includes the calibration readings and both possible outcomes for every rehearsal.
"""
    if level >= 13:
        readme += """
## The v13 synthesis study

Open synth-demo.wav to hear the same four notes through the two wiring orders. The first phrase filters before modulation, and the second filters afterward. Run `python3 play.py --seed 7 --patch-case 4` to replay a measured patch, or `python3 synthesis_study.py --replay 7` with the native dependencies to reproduce five studies. See STUDY.md for the trials and the bypass control.
"""
    if level >= 14:
        readme += f"""
## The v14 lantern and its SQLite records

Run `python3 lantern_replay.py --seed 7 --pair 0` to follow two dial paths that end at the same setting. Use `python3 sqlite_audit.py` to identify the inherited and newly generated records. Add `--previous PATH_TO_V{level - 1}_FULL_ZIP` for a direct byte comparison with your own saved release. Both commands work with standard Python. With the included native source installed, `python3 patterns_study.py --replay 7` reruns the five exercises using stored weights.
"""
    if level >= 15:
        readme += """
## V15 resonator listening study

Play `resonators-demo.wav` to compare the two resonators at the midpoint and then at the quarter point. Use `python3 resonator_replay.py --seed 7 --pair 1` to reclassify an archived pair with standard Python. Run `python3 sqlite_audit.py` to identify this edition's new SQLite states. Supply the v14 full ZIP with `--previous` for a direct byte comparison. With native dependencies installed, `python3 resonance_study.py --replay 7` regenerates the measurements.
"""
    if level >= 16:
        readme += """
## V16 amplifier growth

Run `python3 amplifier_replay.py --x 0.5` for inference directly from the SQLite weights using standard Python. Read architecture-comparison.json for per-seed statistics. With the native runtime installed, run `python3 systems_study.py --replay 7` or reproduce the census with `python3 architecture.py --previous PATH_TO_V15_FULL_ZIP`. At this edition sqlite_audit.py compares against v15.
"""
    if level >= 17:
        readme += """
## V17 Wayfarer Commons

Read STUDY.md for the two simulation rounds. Run `python3 duet_replay.py --seed 7 --trial 143` to recall a duet from SQLite and predict its answer with standard Python. With the included native runtime installed, `python3 poetics_study.py --replay 7` reruns the first round and `python3 commons.py --database model.sqlite --states replay.jsonl` replays the second from the recorded world responses. The actual local rehearsal used the pinned Wayfarer service described in WORKFLOW.md. The full model and all receipts are already present.
"""
    if level >= 18:
        readme += """
## V18 Wayfarer errands

Run `python3 walk_replay.py` to choose a path from the SQLite weights, or add `--entry` to use the same head at the end of the Gemini course. STUDY.md describes both rounds. The source archive and recorded walk receipts support a local replay with PyTorch and NumPy.
"""
    if level >= 19:
        readme += """
## V19 · A greeting within earshot

Run `python3 greeting_replay.py` for an offline decision, or choose the entry or coarse checkpoint with `--stage`. STUDY.md describes the two rounds and the remaining error at the acoustic boundary.
"""
    if level >= 20:
        readme += """
## V20 · Keeping an appointment

Run `python3 rendezvous_replay.py` to restore a departure from the SQLite weights offline. Compare four memory conditions using `--stage`. STUDY.md describes what survived a cold return.
"""
    if level >= 21:
        readme += """
## V21 · Reading a rotated map

Run `python3 survey_replay.py` to replay a trip from SQLite. Compare entry, pace calibration, and the fitted bend correction with `--stage`. STUDY.md describes the chemistry and Commons rounds.
"""
    if level >= 22:
        readme += """
## V22 · A phrase before the window closes

Run `python3 window_replay.py` for an offline replay of the two timing policies in the drum circle and ensemble studio.
"""
    if level >= 23:
        readme += """
## V23 · Hearing a subject through two voices

Run `python3 ensemble_replay.py` to play back the learner's decisions from the supplied SQLite weights and verify the published room scores. The full package works offline. STUDY.md gives the experimental conditions and both historical certification hashes.
"""
    if level >= 24:
        readme += """
## V24 · Rehearsing a footbridge

Run `python3 yard_replay.py` to verify the two construction policies, all committed and discarded designs, and the actual weight change. STUDY.md covers source provenance and the historical certification.
"""
    if level >= 25:
        readme += """
## V25 · A director for the Makers’ Exchange

Run `python3 exchange_replay.py` to load the SQLite checkpoints and follow both residents to their shelves. STUDY.md explains the original six gates and the two-round native course.
"""
    if level >= 26:
        readme += """
## V26 · A circuit command office

Run `python3 workbench_replay.py` to check the recorded circuits from SQLite. STUDY.md explains the live Qwen test. The with-Qwen edition also includes the original frozen transformer weights under weights/.
"""
    contents = {
        "README.md": readme.encode(),
        "play.py": Path(__file__).with_name("play.py").read_bytes(),
        "load_models.py": Path(__file__).with_name("load_models.py").read_bytes(),
        source.name: source.read_bytes(),
        original.name: original.read_bytes(),
    }
    if level >= 4:
        study = ROOT / "study/neuromod2-v4"
        contents["mission.py"] = (study / "bench.py").read_bytes()
        contents["STUDY.md"] = (study / "README.md").read_bytes()
    if level >= 5:
        study = ROOT / "study/neuromod2-v5"
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["inquiry.py"] = (study / "bench.py").read_bytes()
        from neuromod2.oak import OakArchive

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            OakArchive.restore(folder, selected[7, "oak.years"])
            for file in sorted(folder.iterdir()):
                contents["oak/" + file.name] = file.read_bytes()
    if level >= 6:
        study = ROOT / "study/neuromod2-v6"
        contents["inquiry-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["discovery.py"] = (study / "bench.py").read_bytes()
    if level >= 7:
        study = ROOT / "study/neuromod2-v7"
        contents["discovery-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["codex_study.py"] = (study / "bench.py").read_bytes()
    if level >= 8:
        study = ROOT / "study/neuromod2-v8"
        contents["codex-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["strategy_study.py"] = (study / "bench.py").read_bytes()
    if level >= 9:
        study = ROOT / "study/neuromod2-v9"
        contents["strategy-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["way_study.py"] = (study / "bench.py").read_bytes()
    if level >= 10:
        study = ROOT / "study/neuromod2-v10"
        contents["way-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["mind_study.py"] = (study / "bench.py").read_bytes()
    if level >= 11:
        study = ROOT / "study/neuromod2-v11"
        contents["mind-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["opposites_study.py"] = (study / "bench.py").read_bytes()
    if level >= 12:
        study = ROOT / "study/neuromod2-v12"
        contents["opposites-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["dynamics_study.py"] = (study / "bench.py").read_bytes()
    if level >= 13:
        from neuromod2.patch import audio_example

        study = ROOT / "study/neuromod2-v13"
        contents["dynamics-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["synthesis_study.py"] = (study / "bench.py").read_bytes()
        contents["synth-demo.wav"] = audio_example()
    if level >= 14:
        study = ROOT / "study/neuromod2-v14"
        contents["synthesis-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["patterns_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "sqlite_audit.py",
            "lantern_replay.py",
            "compare_scratchpads.py",
            "v13-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 15:
        from neuromod2.resonator import audio_example as resonator_example

        study = ROOT / "study/neuromod2-v15"
        contents["patterns-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["resonance_study.py"] = (study / "bench.py").read_bytes()
        contents["resonators-demo.wav"] = resonator_example()
        for name in (
            "sqlite_audit.py",
            "compare_scratchpads.py",
            "resonator_replay.py",
            "v14-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 16:
        study = ROOT / "study/neuromod2-v16"
        contents["resonance-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["systems_study.py"] = (study / "bench.py").read_bytes()
        contents["architecture.py"] = (
            Path(__file__).with_name("architecture.py").read_bytes()
        )
        for name in (
            "amplifier_replay.py",
            "compare_scratchpads.py",
            "sqlite_audit.py",
            "v15-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 17:
        study = ROOT / "study/neuromod2-v17"
        contents["systems-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["WORKFLOW.md"] = (ROOT / "study/RELEASE-WORKFLOW.md").read_bytes()
        contents["poetics_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "commons.py",
            "world.mjs",
            "commons-receipts.jsonl",
            "commons-results.jsonl",
            "check_world.py",
            "world-audit.json",
            "duet_replay.py",
            "sqlite_audit.py",
            "compare_scratchpads.py",
            "v16-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 18:
        study = ROOT / "study/neuromod2-v18"
        contents["poetics-study.md"] = contents["STUDY.md"]
        contents["duet-world-audit.json"] = contents["world-audit.json"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["plaza_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "walk_replay.py",
            "errand_study.py",
            "walk.mjs",
            "check_walks.py",
            "walk-receipts.jsonl",
            "errand-results.jsonl",
            "world-audit.json",
            "sqlite_audit.py",
            "compare_scratchpads.py",
            "v17-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 19:
        study = ROOT / "study/neuromod2-v19"
        contents["errand-study.md"] = contents["STUDY.md"]
        contents["errand-world-audit.json"] = contents["world-audit.json"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["hierarchy_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "greeting_replay.py",
            "greeting_study.py",
            "mirror.mjs",
            "check_mirrors.py",
            "mirror-receipts.jsonl",
            "greeting-results.jsonl",
            "world-audit.json",
            "sqlite_audit.py",
            "compare_scratchpads.py",
            "v18-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 20:
        study = ROOT / "study/neuromod2-v20"
        contents["greeting-study.md"] = contents["STUDY.md"]
        contents["greeting-world-audit.json"] = contents["world-audit.json"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["timing_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "rendezvous_replay.py",
            "rendezvous_study.py",
            "rendezvous.mjs",
            "check_journeys.py",
            "rendezvous-receipts.jsonl",
            "rendezvous-results.jsonl",
            "world-audit.json",
            "sqlite_audit.py",
            "compare_scratchpads.py",
            "v19-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 21:
        study = ROOT / "study/neuromod2-v21"
        contents["rendezvous-study.md"] = contents["STUDY.md"]
        contents["rendezvous-world-audit.json"] = contents["world-audit.json"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["quantum_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "survey_replay.py",
            "survey_study.py",
            "survey.mjs",
            "check_survey.py",
            "survey-receipts.jsonl",
            "survey-results.jsonl",
            "world-audit.json",
            "sqlite_audit.py",
            "compare_scratchpads.py",
            "v20-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 22:
        study = ROOT / "study/neuromod2-v22"
        contents["survey-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["coordination_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "window_replay.py",
            "window_study.py",
            "window.mjs",
            "window-receipts.jsonl",
            "window-results.jsonl",
            "sqlite_audit.py",
            "v21-state-hashes.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 23:
        study = ROOT / "study/neuromod2-v23"
        contents["window-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["developmental_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "ensemble_replay.py",
            "ensemble_study.py",
            "ensemble.mjs",
            "ensemble-receipts.jsonl",
            "ensemble-results.jsonl",
            "sqlite_audit.py",
            "v22-state-hashes.json",
            "upstream-certificate.json",
            "upstream-gates.json",
            "upstream-gates-py311.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 24:
        study = ROOT / "study/neuromod2-v24"
        contents["counterpoint-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["canary_study.py"] = (study / "bench.py").read_bytes()
        for name in (
            "yard_replay.py",
            "yard_study.py",
            "bridgeyard.mjs",
            "yard-receipts.jsonl",
            "yard-results.jsonl",
            "sqlite_audit.py",
            "v23-state-hashes.json",
            "original-certificate.json",
            "original-gates.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 25:
        study = ROOT / "study/neuromod2-v25"
        contents["yard-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["director_course.py"] = (study / "bench.py").read_bytes()
        for name in (
            "director_gateway.py",
            "exchange_study.py",
            "exchange_replay.py",
            "exchange.mjs",
            "exchange-receipts.jsonl",
            "exchange-results.jsonl",
            "sqlite_audit.py",
            "v24-state-hashes.json",
            "closure-certificate.json",
            "closure-gates.json",
        ):
            contents[name] = (study / name).read_bytes()
    if level >= 26:
        study = ROOT / "study/neuromod2-v26"
        contents["exchange-study.md"] = contents["STUDY.md"]
        contents["STUDY.md"] = (study / "README.md").read_bytes()
        contents["command_course.py"] = (study / "bench.py").read_bytes()
        for name in (
            "workbench_study.py",
            "workbench_replay.py",
            "workbench.mjs",
            "workbench-receipts.jsonl",
            "workbench-results.jsonl",
            "sqlite_audit.py",
            "v25-state-hashes.json",
            "cert.json",
            "coder-report.json",
            "qwen-live.json",
            "qwen-ranked.json",
            "qwen-files.json",
            "live_coder.py",
            "ranked_probe.py",
            "run_command.py",
        ):
            contents[name] = (study / name).read_bytes()
    for i in range(1, level + 1):
        path = ROOT / f"study/neuromod2-v{i}/results.jsonl"
        contents[f"evidence/v{i}-results.jsonl"] = path.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        dbpath = Path(tmp) / "model.sqlite"
        with Memory(dbpath) as mem:
            db = mem.db
            db.executescript("""
                CREATE TABLE states(seed INTEGER NOT NULL,role TEXT NOT NULL,data BLOB NOT NULL,sha256 TEXT NOT NULL,PRIMARY KEY(seed,role));
                CREATE TABLE documents(name TEXT PRIMARY KEY,data BLOB NOT NULL,sha256 TEXT NOT NULL);
            """)
            for (seed, role), obj in sorted(selected.items()):
                data = json.dumps(
                    obj, sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode()
                db.execute(
                    "INSERT INTO states VALUES(?,?,?,?)",
                    (seed, role, data, digest(data)),
                )
            if level >= 14:
                first_release = {
                    role: stage
                    for stage, roles in enumerate(ROLES[:level], 1)
                    for role in roles
                }
                provenance = {
                    "coder.entry": "prior_director_and_learned_canary_threshold",
                    "coder.lessons": "single_input_sorting_observations",
                    "coder.attempts": "fixed_source_attempts_and_verified_dispatch",
                    "coder.scores": "sorting_and_frozen_qwen_decisions",
                    "bench.grown": "command_policy_with_workshop_budget",
                    "bench.trials": "observed_tables_routes_and_home_effects",
                    "bench.scores": "matched_commissions_and_coding_retention",
                    "director.entry": "inherited_v24_gate_and_fitted_pairwise_rank",
                    "director.lessons": "pairwise_preferences_observed_from_original_director",
                    "director.holdout": "original_choices_and_native_dispatch_paths",
                    "director.course": "native_course_totals_and_loopback_receipt",
                    "exchange.grown": "same_director_with_two_observed_edition_capacities",
                    "exchange.trials": "paired_work_choices_and_shelf_counts",
                    "exchange.scores": "matched_commissions_and_historical_retention",
                    "canary.entry": "thresholds_from_original_shadow_approval_gate",
                    "canary.examples": "controlled_legacy_boundary_probes",
                    "canary.holdout": "unmodified_original_blueprint_decisions",
                    "canary.archive": "verified_milestone_index_and_seeded_review_rehearsal",
                    "yard.grown": "same_gate_with_learned_clearance_constraint",
                    "yard.trials": "proposals_shadow_observations_and_world_decisions",
                    "yard.scores": "paired_holdouts_demo_feedback_and_retention",
                    "ear.entry": "contour_from_historical_score_examples",
                    "ear.examples": "three_historical_subject_demonstrations",
                    "ear.holdout": "disjoint_transpositions_and_near_misses",
                    "ear.probes": "tensor_kernel_results_in_reference_fixtures",
                    "counterpoint.grown": "same_ear_with_second_contour_from_room_scores",
                    "counterpoint.trials": "synthetic_world_scores_choices_and_replies",
                    "counterpoint.scores": "matched_room_outcomes_and_retention",
                    "buffer.entry": "linear_head_fitted_to_verified_buffer_heights",
                    "buffer.examples": "original_buffer_measurements",
                    "buffer.holdout": "disjoint_buffer_inputs",
                    "buffer.bench": "native_coordination_verdicts",
                    "window.adapted": "same_head_after_two_room_measurements",
                    "window.trials": "synthetic_phrases_and_confirmed_room_observations",
                    "window.scores": "room_choices_and_buffer_retention",
                    "metric.entry": "quadratic_metric_from_verified_rotated_gemini_vectors",
                    "metric.samples": "original_rotated_training_vectors",
                    "metric.holdout": "disjoint_seed_rotated_evaluation_vectors",
                    "metric.bench": "native_compilation_rule_scores",
                    "survey.paced": "same_metric_after_three_straight_trials",
                    "survey.mapped": "shared_bend_fit_on_one_walker_trial",
                    "survey.trials": "actual_wayfarer_actions_and_map_observations",
                    "survey.scores": "three_executed_conditions_and_metric_retention",
                    "timing.entry": "signed_clock_fitted_on_verified_delay_examples",
                    "timing.samples": "original_delay_calibration_examples",
                    "timing.bench": "native_finite_rule_course_scores",
                    "rendezvous.warm": "after_two_contexts_practice",
                    "rendezvous.consolidated": "after_context_scoped_transfer_and_reset",
                    "rendezvous.intervals": "intersected_arrival_observations",
                    "rendezvous.trials": "arrivals_on_pinned_wayfarer_engine",
                    "rendezvous.scores": "four_executed_conditions_on_matched_returns",
                    "presence.entry": "expiry_threshold_from_gemini_home_presence",
                    "presence.calibration": "original_eligible_home_presence_examples",
                    "presence.bench": "native_multiverse_rule_scores",
                    "greeting.coarse": "same_head_after_practice",
                    "greeting.return": "same_head_after_active_sound_checks",
                    "greeting.trials": "actual_actions_and_world_observations",
                    "greeting.probes": "adaptive_positions_and_chime_observations",
                    "greeting.results": "matched_held_out_three_stage_scores",
                    "plaza.entry": "route_cost_fitted_to_gemini_crossings",
                    "plaza.calibration": "reachable_routes_from_gemini_generator",
                    "plaza.bench": "finite_rule_reconstruction_scores",
                    "errand.return": "same_route_head_after_wayfarer_practice",
                    "errand.walks": "wayfarer_moves_and_paired_model_choices",
                    "errand.results": "practice_and_frozen_return_by_detour",
                    "poetics.foundation": "gemini_listener_calibration_weights",
                    "poetics.practice": "gemini_generated_listener_pairs",
                    "poetics.ledgers": "bounded_native_rung_decisions",
                    "poetics.combined": "native_and_reference_scores",
                    "commons.reader": "wayfarer_rehearsal_trained_weights",
                    "commons.trials": "actual_duet_readbacks_choices_and_grades",
                    "commons.results": "paired_control_and_return_counts",
                    "systems.amplifier": "fitted_hinge_positions_and_coefficients",
                    "systems.growth": "candidate_states_validation_decisions_and_linear_control",
                    "systems.calibration": "training_and_validation_inputs_and_observations",
                    "systems.trials": "independent_test_inputs_targets_and_predictions",
                    "systems.ledgers": "bounded_native_decision_records",
                    "systems.combined": "native_and_reference_scores",
                    "resonance.reader": "fitted_band_classifier",
                    "resonance.calibration": "generated_labeled_spectral_pairs",
                    "resonance.trials": "held_out_recordings_and_position_controls",
                    "resonance.ledgers": "native_decisions_on_reference_questions",
                    "resonance.combined": "paired_native_and_reference_scores",
                    "patterns.lantern": "fitted_coefficients",
                    "patterns.calibration": "generated_instrument_and_noisy_readings",
                    "patterns.trials": "held_out_paths_outcomes_and_predictions",
                    "patterns.ledgers": "native_decisions_on_reference_questions",
                    "patterns.combined": "paired_native_and_reference_scores",
                }
                db.execute("""CREATE TABLE state_provenance (
                    seed INTEGER NOT NULL, role TEXT NOT NULL, first_release INTEGER NOT NULL,
                    origin TEXT NOT NULL, PRIMARY KEY(seed,role),
                    FOREIGN KEY(seed,role) REFERENCES states(seed,role))""")
                db.executemany(
                    "INSERT INTO state_provenance VALUES(?,?,?,?)",
                    (
                        (
                            seed,
                            role,
                            first_release[role],
                            provenance.get(role, "inherited_checkpoint"),
                        )
                        for seed, role in sorted(selected)
                    ),
                )
            with zipfile.ZipFile(original) as z:
                docs = {
                    Path(k).name: z.read(k)
                    for k in z.namelist()
                    if "dist" in Path(k).parts and k.endswith(".json")
                }
            with zipfile.ZipFile(source) as z:
                native = {
                    Path(k).name: z.read(k)
                    for k in z.namelist()
                    if "/src/neuromod2/" in k and k.endswith(".json")
                }
            for name, data in {**docs, **native}.items():
                db.execute(
                    "INSERT INTO documents VALUES(?,?,?)", (name, data, digest(data))
                )
            checks = [
                ("executive.json", "executive.after"),
                ("radio.json", "radio.before"),
                ("senses.json", "senses"),
                ("embodiment.json", "embodiment"),
                ("perspective.json", "perspective"),
                ("triage.json", "triage"),
                ("council.json", "council"),
                ("release.json", "release"),
                ("camera.json", "way.evidence"),
                ("alert.json", "mind.alert"),
                ("bridge.json", "opposites.bridge"),
                ("feedback.json", "dynamics.feedback"),
                ("patch.json", "synthesis.patch"),
                ("lantern.json", "patterns.lantern"),
                ("resonator.json", "resonance.reader"),
                ("amplifier.json", "systems.amplifier"),
                ("duet.json", "commons.reader"),
                ("errand.json", "errand.return"),
                ("greeting.json", "greeting.return"),
                ("rendezvous.json", "rendezvous.consolidated"),
                ("survey.json", "survey.mapped"),
                ("window.json", "window.adapted"),
                ("ear.json", "counterpoint.grown"),
                ("promotion.json", "yard.grown"),
                ("director.json", "exchange.grown"),
                ("command.json", "bench.grown"),
            ]
            for name, role in checks[:level]:
                assert json.loads(native[name]) == selected[7, role], (level, role)
            db.commit()
            sign = BinaryNeuron()
            sign.load_state_dict(
                {
                    k: torch.tensor(v, dtype=torch.float64)
                    for k, v in selected[7, "sign"].items()
                }
            )
            mem.save("sign", sign)
            if level >= 2:
                mem.put("radio", "pair", selected[7, "radio.before"])
            if level >= 3:
                from neuromod2.studio import Studio

                Studio(mem)
                settings = [
                    *selected[7, "studio.clean"],
                    *(
                        ("tone", label, cmd)
                        for label, cmd in selected[7, "studio.tone"].items()
                    ),
                ]
                with db:
                    db.executemany(
                        "INSERT INTO n3_settings(instrument,intent,command) VALUES(?,?,?)",
                        [(m, e, json.dumps(p)) for m, e, p in settings],
                    )
            if level >= 4:
                mem.put(
                    "embodiment",
                    "visits",
                    selected[7, "embodiment.visits"][0]["visits"],
                )
            if level >= 5:
                from neuromod2.inquiry import Perspective, PerspectiveLedger

                ledger = PerspectiveLedger(db)
                archive = selected[7, "perspective.archive"]["raw_and_interpretations"]
                for record in archive:
                    ledger.observe(record["id"], record["context"], record["x"])
                for stage in selected[7, "perspective.stages"]:
                    ledger.revisit(Perspective.restore(stage))
                assert list(ledger.records()) == archive
            if level >= 6:
                cases = selected[7, "triage.cases"]["cases"]
                gaps = [c["id"] for c in cases if c["decision"]["action"] == "flag"]
                mem.put("discovery", "recent_gaps", gaps[-16:])
                mem.put(
                    "discovery", "lessons", selected[7, "field.missions"]["lessons"]
                )
            if level >= 7:
                mem.put("codex", "lessons", selected[7, "codex.missions"]["salient"])
            if level >= 8:
                mem.put("strategy", "phase_ledgers", selected[7, "strategy.memory"])
            if level >= 9:
                mem.put("way", "phase_digest", selected[7, "way.capstone"]["digest"])
            if level >= 10:
                mem.put("mind", "phase_ledgers", selected[7, "mind.ledgers"])
            if level >= 11:
                mem.put("opposites", "phase_ledgers", selected[7, "opposites.ledgers"])
            if level >= 12:
                mem.put("dynamics", "phase_ledgers", selected[7, "dynamics.ledgers"])
            if level >= 13:
                mem.put("synthesis", "phase_ledgers", selected[7, "synthesis.ledgers"])
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("VACUUM")
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        if level >= 16:
            from architecture import compare

            comparison = compare(
                PACKAGES / f"NeuroMod2-v{level - 1}.0.0-full.zip", dbpath
            )
            contents["architecture-comparison.json"] = (
                json.dumps(comparison, indent=2, sort_keys=True) + "\n"
            ).encode()
        contents["model.sqlite"] = dbpath.read_bytes()
    manifest = {
        "version": version,
        "study_seeds": SEEDS,
        "native_seed_in_resident_tables": 7,
        "roles_per_seed": sorted({name for _, name in selected}),
        "documents": {name: digest(v) for name, v in {**docs, **native}.items()},
        "files": {
            k: {"bytes": len(v), "sha256": digest(v)} for k, v in contents.items()
        },
    }
    contents["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    ).encode()
    output = PACKAGES / (title + ".zip")
    with zipfile.ZipFile(output, "w") as z:
        for name, data in sorted(contents.items()):
            member = zipfile.ZipInfo(title + "/" + name)
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            z.writestr(
                member, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="JSONL from freeze_samples.py")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.records.read_text().splitlines()]
    for level in (1, 2, 3):
        file = build(level, records)
        print(file.name, len(file.read_bytes()), digest(file.read_bytes()))
