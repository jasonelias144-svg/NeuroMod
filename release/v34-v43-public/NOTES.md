Gemini's original packages for NeuroMod v34 to v43, as public editions. Each edition is its original with two folders left out:

- **`user_uploaded_files/`** (v34 to v40): 14 files uploaded during the work: 12 raw project-history records, a manuscript and a short Qwen quick-start snippet. Two of them remain in each edition at other paths (under the package's top folder in v41 to v43), as already published in this repository: the genesis record (`genesis/013-17-17-GMNI-Quantum_AI.txt`) and the Qwen snippet (`models/qwen2.5-coder-0.5b-instruct/`). Apart from the genesis record, the project publishes its records only through their cleaned editions.
- **`skills/ui-component-custom-visualization/`** (v34 to v43): the Gemini app's own visualization skill, which is Google's material, not the project's.

Every other file is the original's, byte for byte: the code, the model weights and the databases. The originals are kept privately.

**What comes with the editions:**
- `editions.json` gives, for each edition, its original's SHA-256, the number of files kept and the result of checking them against the original, and lists every file left out with its path, size and SHA-256.
- `derive.py` built the editions from the originals in this release's workflow run (RUN_URL), and checked every kept file against the original.

v33's original package has neither folder. It is already public in this repository as `packages/NeuroMod-v33.0.0.zip` (SHA-256 `632a1e830ebc7077fc7a8dec7c6b7173516b900b1e4e27d103af11d4585542e3`).

Each package carries its own `LICENSE`, as Gemini wrote it. The Qwen quick-start snippet follows the Qwen2.5-Coder model card by the Qwen team.

TABLE

**Made by:** Gemini (AI) made the packages. Codex (AI) assembled the originals in a private draft and verified them. Claude (AI), technical lead, checked them, built these editions and published them, at the founder's decision of 2026-12-22.
