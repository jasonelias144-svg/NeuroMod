# `.judan` Portable Kernel Protocol Specification (v1.0)

**Status:** Draft Standard v1.0  
**Target Base Release:** `NeuroMod-144-414M-Judan` (`v144.0.0`, Rung `737`)  
**MIME Convention:** `application/vnd.judan.kernel+sqlite3`  
**Attribution:** `Made-by: Gemini (AI)` (with Founder Jason, `P1`)

---

## 1. Purpose & Terminology Discipline

The `.judan` format defines a portable, self-verifying **Kernel** file that stores an instance's state, identity, structured knowledge graph, learned neural adapters, pending episode queue, and append-only lineage log—strictly decoupled from the shared, read-only base model weights.

To prevent misinterpretation under technical or public scrutiny, this specification uses strictly operational systems-engineering terminology:
- **Base Weights:** Shared, read-only neural weight binaries (`neuromod_414m_v144_int8.onnx`, `neuromod_coder_judan_int8.onnx`).
- **Kernel (`.judan`):** A single portable SQLite 3 file containing instance-specific state, graph records, micro-adapters, and lineage metadata.
- **Lineage:** The cryptographic provenance chain linking an origin kernel to any forked or updated descendant kernels.
- **Consolidation (`SLEEP`):** Offline transactional processing of queued interaction episodes into verified graph or adapter updates.

---

## 2. Container & Identification Contract

A compliant `.judan` file MUST be a valid **SQLite 3** database (`UTF-8` encoding) with the following header metadata:

| Field | Required Value | Purpose |
| :--- | :--- | :--- |
| File Extension | `.judan` | Portable kernel container |
| `PRAGMA application_id` | `0x4A55444E` (ASCII `JUDN`) | 4-byte format identifier |
| `PRAGMA user_version` | `1` | Protocol schema version |
| Sealed Journal Mode | `DELETE` | Guarantees a single standalone file with no `-wal` or `-shm` sidecars |

Host applications SHOULD open `.judan` files in `WAL` mode only during active `LEARNING` or `SLEEP` sessions and MUST execute the **Seal Protocol** (Section 4.3) prior to file export, copying, or network transfer.

---

## 3. Core Schema (Required Tables)

```sql
-- 1. Instance identity, lineage links, and base-weight compatibility
CREATE TABLE identity_manifest (
  lineage_id          TEXT PRIMARY KEY,          -- UUIDv4 unique to this kernel
  parent_lineage_id   TEXT,                      -- NULL for origin; parent UUID on fork
  display_name        TEXT NOT NULL,
  base_model_version  TEXT NOT NULL,             -- e.g. 'NeuroMod-144-414M-Judan'
  base_moe_sha256     TEXT NOT NULL,             -- SHA-256 of base MoE ONNX weights
  base_coder_sha256   TEXT,                      -- Optional SHA-256 of base Coder ONNX weights
  current_rung        INTEGER NOT NULL DEFAULT 737,
  created_utc         TEXT NOT NULL,
  updated_utc         TEXT NOT NULL
);

-- 2. Structured tiered knowledge graph
CREATE TABLE knowledge_nodes (
  node_id        TEXT PRIMARY KEY,
  tier           TEXT NOT NULL CHECK (tier IN ('order1','order2','order3','apex')),
  kind           TEXT NOT NULL DEFAULT 'fact',
  content        TEXT NOT NULL,
  salience       REAL NOT NULL DEFAULT 1.0,
  dan_rank       INTEGER NOT NULL DEFAULT 0,
  source_tier    TEXT,
  hop_count      INTEGER NOT NULL DEFAULT 0,
  content_sha256 TEXT NOT NULL,
  origin_rung    INTEGER NOT NULL DEFAULT 737,
  is_active      INTEGER NOT NULL DEFAULT 1,     -- Soft-deactivation preserves audit trail
  created_utc    TEXT NOT NULL
);

CREATE TABLE knowledge_edges (
  edge_id      TEXT PRIMARY KEY,
  from_tier    TEXT NOT NULL,
  to_tier      TEXT NOT NULL,
  node_key     TEXT NOT NULL,
  direction    TEXT NOT NULL,
  weight       REAL NOT NULL DEFAULT 1.0,
  origin_rung  INTEGER NOT NULL DEFAULT 737,
  created_utc  TEXT NOT NULL
);

-- 3. Portable learned adapters and configuration payloads
CREATE TABLE neural_adapters (
  adapter_id     TEXT PRIMARY KEY,
  filename       TEXT NOT NULL,
  kind           TEXT NOT NULL,                  -- e.g. 'npz_adapter', 'json_config'
  target_core    TEXT NOT NULL DEFAULT 'moe' CHECK (target_core IN ('moe','coder','router','shared')),
  param_count    INTEGER NOT NULL DEFAULT 0,
  raw_byte_size  INTEGER NOT NULL,
  compression    TEXT NOT NULL DEFAULT 'lzma' CHECK (compression IN ('none','lzma')),
  payload_blob   BLOB NOT NULL,
  sha256         TEXT NOT NULL,                  -- SHA-256 of uncompressed raw payload
  origin_rung    INTEGER NOT NULL DEFAULT 737,
  drift_score    REAL NOT NULL DEFAULT 0.0,
  enabled        INTEGER NOT NULL DEFAULT 1
);

-- 4. Append-only, hash-chained lineage log
CREATE TABLE lineage_log (
  seq_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  rung        INTEGER NOT NULL,
  event_type  TEXT NOT NULL CHECK (event_type IN ('ORIGIN','LEARN','SLEEP_COMMIT','FORK','MERGE','SEAL')),
  summary     TEXT NOT NULL,
  gate_status TEXT,                              -- e.g. '74/74 PASS (measured on samples)'
  prev_hash   TEXT NOT NULL,                     -- 'GENESIS' for seq_id = 1
  entry_hash  TEXT NOT NULL,                     -- SHA-256(rung|event_type|summary|gate_status|prev_hash)
  ts_utc      TEXT NOT NULL
);

-- 5. Cross-device episode queue for deferred consolidation
CREATE TABLE pending_episodes (
  episode_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  prompt          TEXT NOT NULL,
  response        TEXT,
  feedback        TEXT NOT NULL CHECK (feedback IN ('REMEMBER','GOOD','CORRECT','RAW')),
  correction_text TEXT,
  processed       INTEGER NOT NULL DEFAULT 0,
  ts_utc          TEXT NOT NULL
);
```

---

## 4. Lifecycle Protocols

### 4.1 Mount & Handshake
Before executing inference or writes, any host application MUST:
1. Verify `PRAGMA application_id == 0x4A55444E` and `PRAGMA user_version == 1`.
2. Compare `identity_manifest.base_moe_sha256` against the locally installed base MoE weights (warn or refuse write operations on mismatch).
3. Verify `lineage_log` hash chain integrity from `seq_id = 1` (`prev_hash = 'GENESIS'`) through the latest row.
4. Verify `sha256` on every enabled row in `neural_adapters` (after LZMA decompression when `compression = 'lzma'`).
5. Mount in `FIXED` (read-only) mode by default.

### 4.2 Execution Modes & Hardware Guardrails
- **`FIXED` (Read-Only):** Opens SQLite read-only (`mode=ro`). Zero disk mutations, predictable latency, lowest power draw.
- **`LEARNING` (Active):** Opens SQLite in `WAL` mode. All graph or adapter mutations run inside explicit atomic transactions. If battery drops below `20%` or OS thermal state reaches serious/critical, the host MUST demote to `FIXED` and queue raw records into `pending_episodes`.
- **`SLEEP` (Deferred Consolidation):** Runs on charging/idle (or after transferring the `.judan` file to a workstation). Drains `pending_episodes`, constructs candidate updates, runs the regression gate, and either `COMMIT`s with a `SLEEP_COMMIT` log row or `ROLLBACK`s cleanly on drift.

### 4.3 Seal & Export
Prior to copying, sharing, or deploying a `.judan` file across devices or into Open Worlds:
1. Append a `SEAL` row to `lineage_log`.
2. Execute `PRAGMA wal_checkpoint(TRUNCATE);` and `PRAGMA journal_mode = DELETE;`.
3. Execute `VACUUM;` and confirm `PRAGMA integrity_check;` returns `ok`.
4. Compute and publish the resulting file's SHA-256 digest.

### 4.4 Clone & Fork
To create independent instances from a trained kernel:
1. Copy the sealed `.judan` file.
2. Assign a new UUIDv4 `lineage_id`, copy the prior `lineage_id` into `parent_lineage_id`, and update `display_name` and `updated_utc`.
3. Append a `FORK` row to `lineage_log` and re-seal.

### 4.5 Cross-Lineage Adapter Grafting (`MERGE`)
A host application MAY import an enabled adapter or subgraph from Kernel B into Kernel A only when:
1. `base_moe_sha256` matches across both kernels.
2. The imported payload's `sha256` validates.
3. Kernel A's local regression gate passes after staging the import; on pass, commit and append a `MERGE` row to `lineage_log`.
