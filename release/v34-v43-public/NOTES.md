Gemini's original packages for NeuroMod v34 to v43, as public editions. Each edition is its original with two folders left out:

- **`user_uploaded_files/`** (v34 to v40): 14 files uploaded during the work, which are raw project-history records and a manuscript. The project publishes its records only through their cleaned editions.
- **`skills/ui-component-custom-visualization/`** (v34 to v43): the Gemini app's own visualization skill, which is Google's material, not the project's.

Every other file is the original's, byte for byte: the code, the model weights and the databases.
- `editions.json` lists what each edition kept and what it left out, with paths, sizes and SHA-256 values.
- `derive.py` built the editions from the originals in this release's workflow run, and checked every kept file against the original.
- The originals are kept privately.

v33's original package has neither folder. It is already public in this repository as `packages/NeuroMod-v33.0.0.zip` (SHA-256 `632a1e830ebc7077fc7a8dec7c6b7173516b900b1e4e27d103af11d4585542e3`).

Each package carries its own `LICENSE`, as Gemini wrote it.

**Made by:** Gemini (AI) made the packages. Codex (AI) transferred the originals and indexed their contents. Claude (AI), technical lead, checked them, built these editions and published them, at the founder's decision of 2026-12-22.
