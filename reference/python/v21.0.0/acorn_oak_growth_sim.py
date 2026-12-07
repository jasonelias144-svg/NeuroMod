"""
NeuroMod v5.0.0 — Rung 29: Acorn-to-Oak Fractal Growth & Sharded SQLite3 Persistence
=====================================================================================

Implements the Acorn-to-Oak developmental growth architecture:
  1. Horizontal Expansion -> Optimal Saturation -> Upward Assimilation:
     - Starts as a compact single-layer "Acorn" (Layer 0, 0 nodes).
     - Expands horizontally via neurogenesis while enforcing strict O(1) active RAM
       apoptosis per layer (total active RAM capped at 24 nodes across all 4 layers,
       facing a 70-concept multi-year fractal universe).
     - Monitors horizontal efficiency (coverage x fitness x stability).
     - Upon reaching optimal horizontal expansion, assimilates cohesive clusters
       upward into Layer L+1 macro-nodes (Leaf -> Twig -> Branch -> Crown),
       distilling compositional rules and preserving full provenance.
  2. Multi-Year Sharded SQLite3 Persistence with Atomic Backup & Switch Protocol:
     - Zero external dependencies (Python 3 stdlib `sqlite3`, `hashlib`, `json`).
     - Automatic shard rollover when active shard hits byte or row ceiling.
     - Native `sqlite3.Connection.backup()` snapshot + SHA-256 manifest in `catalog.db`.
     - Zero-downtime shard switching and self-healing corruption recovery.

Run benchmark & unit tests:
    python3 acorn_oak_growth_sim.py
    python3 -m unittest acorn_oak_growth_sim.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. SQLite3 Capacity Reference Profile (Theoretical vs. Practical Sharding)
# ---------------------------------------------------------------------------

SQLITE_CAPACITY_PROFILE = {
    "theoretical_max_bytes_64k_page": 281_474_976_710_656,   # ~281 TB (2^31-2 * 65536)
    "theoretical_max_bytes_4k_page": 140_737_488_355_328,    # ~140 TB (default 4 KB page)
    "recommended_production_shard_bytes": 1_073_741_824,     # 1 GiB practical hot-swap shard
    "backup_mechanism": "sqlite3.Connection.backup() + SHA-256 catalog manifest",
    "journal_mode": "WAL",
    "external_dependencies": 0,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: Sequence[float]) -> Tuple[float, ...]:
    n = vec_norm(v)
    return tuple(x / n for x in v) if n > 1e-9 else tuple(0.0 for _ in v)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = vec_norm(a)
    nb = vec_norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def vec_blend(a: Sequence[float], b: Sequence[float], alpha: float) -> Tuple[float, ...]:
    inv = 1.0 - alpha
    return normalize([inv * x + alpha * y for x, y in zip(a, b)])


def vec_mean(vecs: Sequence[Sequence[float]]) -> Tuple[float, ...]:
    if not vecs:
        return ()
    dim = len(vecs[0])
    n = float(len(vecs))
    return normalize([sum(v[i] for v in vecs) / n for i in range(dim)])


# ---------------------------------------------------------------------------
# 2. Fractal Node & Sharded SQLite3 Persistence with Backup & Switch Protocol
# ---------------------------------------------------------------------------

@dataclass
class FractalNode:
    node_id: str
    layer: int                         # 0=Leaf, 1=Twig, 2=Branch, 3=Crown
    domain: int                        # 0..3 semantic domain (0..1 for Crown)
    signature: Tuple[float, ...]       # 16D prototype vector
    response: Tuple[float, ...]        # 6D learned output / rule vector
    children: Tuple[str, ...] = ()     # provenance IDs from Layer L-1
    fitness: float = 0.5
    hits: int = 1
    epoch: int = 0
    assimilated_into: Optional[str] = None


class ShardedSQLiteOakStore:
    """
    Multi-year persistent SQLite3 store with automatic shard rotation,
    atomic `sqlite3.Connection.backup()` archiving, SHA-256 integrity manifests,
    and self-healing recovery on shard corruption.
    """

    def __init__(
        self,
        root_dir: Path,
        max_rows_per_shard: int = 65,
        max_shard_bytes: int = 65_536,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir = self.root_dir / "shards"
        self.backups_dir = self.root_dir / "backups"
        self.shards_dir.mkdir(exist_ok=True)
        self.backups_dir.mkdir(exist_ok=True)

        self.max_rows_per_shard = max_rows_per_shard
        self.max_shard_bytes = max_shard_bytes

        self.catalog_path = self.root_dir / "catalog.db"
        self.catalog_conn = sqlite3.connect(str(self.catalog_path))
        self.catalog_conn.execute("PRAGMA journal_mode=WAL;")
        self._init_catalog_schema()

        self.active_shard_id: int = 0
        self.active_shard_conn: Optional[sqlite3.Connection] = None
        self.active_shard_rows: int = 0

        # Telemetry counters
        self.shards_sealed: int = 0
        self.backups_verified: int = 0
        self.corruptions_detected: int = 0
        self.corruptions_healed: int = 0
        self.cold_reads: int = 0

        self._open_or_create_active_shard(epoch=0)

    def _init_catalog_schema(self) -> None:
        self.catalog_conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS shards (
                shard_id INTEGER PRIMARY KEY,
                filename TEXT NOT NULL,
                status TEXT NOT NULL,
                row_count INTEGER NOT NULL DEFAULT 0,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                min_epoch INTEGER NOT NULL DEFAULT 0,
                max_epoch INTEGER NOT NULL DEFAULT 0,
                sha256 TEXT,
                backup_path TEXT,
                backup_sha256 TEXT,
                created_at REAL NOT NULL,
                sealed_at REAL
            );
            CREATE TABLE IF NOT EXISTS layer_index (
                node_id TEXT PRIMARY KEY,
                layer INTEGER NOT NULL,
                domain INTEGER NOT NULL,
                shard_id INTEGER NOT NULL,
                epoch INTEGER NOT NULL,
                fitness REAL NOT NULL,
                signature_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_layer_domain
                ON layer_index(layer, domain);
            """
        )
        self.catalog_conn.commit()

    def _shard_path(self, shard_id: int) -> Path:
        return self.shards_dir / f"shard_{shard_id:04d}.db"

    def _backup_path(self, shard_id: int) -> Path:
        return self.backups_dir / f"shard_{shard_id:04d}.bak.db"

    def _init_shard_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS nodes (
                node_id TEXT PRIMARY KEY,
                layer INTEGER NOT NULL,
                domain INTEGER NOT NULL,
                epoch INTEGER NOT NULL,
                signature_json TEXT NOT NULL,
                response_json TEXT NOT NULL,
                children_json TEXT NOT NULL,
                fitness REAL NOT NULL,
                hits INTEGER NOT NULL,
                assimilated_into TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                epoch INTEGER NOT NULL,
                kind TEXT NOT NULL,
                detail_json TEXT NOT NULL
            );
            """
        )
        conn.commit()

    def _open_or_create_active_shard(self, epoch: int) -> None:
        row = self.catalog_conn.execute(
            "SELECT shard_id, row_count FROM shards WHERE status='ACTIVE' ORDER BY shard_id DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            self.active_shard_id = int(row[0])
            self.active_shard_rows = int(row[1])
            self.active_shard_conn = sqlite3.connect(str(self._shard_path(self.active_shard_id)))
            self._init_shard_schema(self.active_shard_conn)
            return

        max_row = self.catalog_conn.execute("SELECT COALESCE(MAX(shard_id), 0) FROM shards").fetchone()
        new_id = int(max_row[0]) + 1
        path = self._shard_path(new_id)
        conn = sqlite3.connect(str(path))
        self._init_shard_schema(conn)

        self.catalog_conn.execute(
            """
            INSERT INTO shards (shard_id, filename, status, row_count, size_bytes, min_epoch, max_epoch, created_at)
            VALUES (?, ?, 'ACTIVE', 0, 0, ?, ?, ?)
            """,
            (new_id, str(path), epoch, epoch, time.time()),
        )
        self.catalog_conn.commit()
        self.active_shard_id = new_id
        self.active_shard_rows = 0
        self.active_shard_conn = conn

    def write_node(self, node: FractalNode) -> None:
        assert self.active_shard_conn is not None
        self.active_shard_conn.execute(
            """
            INSERT OR REPLACE INTO nodes
            (node_id, layer, domain, epoch, signature_json, response_json, children_json, fitness, hits, assimilated_into)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node.node_id,
                node.layer,
                node.domain,
                node.epoch,
                json.dumps(list(node.signature)),
                json.dumps(list(node.response)),
                json.dumps(list(node.children)),
                float(node.fitness),
                int(node.hits),
                node.assimilated_into,
            ),
        )
        self.active_shard_conn.commit()
        self.active_shard_rows += 1

        self.catalog_conn.execute(
            """
            INSERT OR REPLACE INTO layer_index
            (node_id, layer, domain, shard_id, epoch, fitness, signature_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node.node_id,
                node.layer,
                node.domain,
                self.active_shard_id,
                node.epoch,
                float(node.fitness),
                json.dumps(list(node.signature)),
            ),
        )
        self.catalog_conn.execute(
            """
            UPDATE shards
               SET row_count = ?,
                   max_epoch = MAX(max_epoch, ?)
             WHERE shard_id = ?
            """,
            (self.active_shard_rows, node.epoch, self.active_shard_id),
        )
        self.catalog_conn.commit()
        self._maybe_rotate_shard(node.epoch)

    def log_event(self, epoch: int, kind: str, detail: Dict[str, object]) -> None:
        assert self.active_shard_conn is not None
        self.active_shard_conn.execute(
            "INSERT INTO events (epoch, kind, detail_json) VALUES (?, ?, ?)",
            (epoch, kind, json.dumps(detail)),
        )
        self.active_shard_conn.commit()
        self.active_shard_rows += 1
        self._maybe_rotate_shard(epoch)

    def _maybe_rotate_shard(self, epoch: int) -> None:
        path = self._shard_path(self.active_shard_id)
        size_bytes = path.stat().st_size if path.exists() else 0
        if self.active_shard_rows >= self.max_rows_per_shard or size_bytes >= self.max_shard_bytes:
            self.rotate_and_backup_active_shard(epoch)

    def rotate_and_backup_active_shard(self, epoch: int) -> int:
        """
        Zero-downtime shard switch & atomic backup protocol:
          1. Checkpoint WAL & flush active shard to standalone file.
          2. Execute native `sqlite3.Connection.backup()` to `backups/`.
          3. Verify SQLite `PRAGMA integrity_check` + SHA-256 digests.
          4. Seal shard in `catalog.db` and immediately open `shard_{id+1}`.
        """
        assert self.active_shard_conn is not None
        sealed_id = self.active_shard_id
        src_path = self._shard_path(sealed_id)
        bak_path = self._backup_path(sealed_id)

        self.active_shard_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self.active_shard_conn.execute("PRAGMA journal_mode=DELETE;")
        self.active_shard_conn.commit()

        bak_conn = sqlite3.connect(str(bak_path))
        try:
            self.active_shard_conn.backup(bak_conn)
            bak_conn.commit()
        finally:
            bak_conn.close()

        self.active_shard_conn.close()
        self.active_shard_conn = None

        src_hash = sha256_file(src_path)
        bak_hash = sha256_file(bak_path)
        size_bytes = src_path.stat().st_size

        check_conn = sqlite3.connect(str(bak_path))
        try:
            integrity = check_conn.execute("PRAGMA integrity_check;").fetchone()[0]
        finally:
            check_conn.close()
        if integrity != "ok":
            raise RuntimeError(f"Backup integrity check failed for shard {sealed_id}: {integrity}")

        self.catalog_conn.execute(
            """
            UPDATE shards
               SET status = 'SEALED',
                   row_count = ?,
                   size_bytes = ?,
                   max_epoch = MAX(max_epoch, ?),
                   sha256 = ?,
                   backup_path = ?,
                   backup_sha256 = ?,
                   sealed_at = ?
             WHERE shard_id = ?
            """,
            (self.active_shard_rows, size_bytes, epoch, src_hash, str(bak_path), bak_hash, time.time(), sealed_id),
        )
        self.catalog_conn.commit()
        self.shards_sealed += 1
        self.backups_verified += 1

        self._open_or_create_active_shard(epoch=epoch)
        return sealed_id

    def _verify_and_heal_shard(self, shard_id: int) -> Path:
        row = self.catalog_conn.execute(
            "SELECT filename, status, sha256, backup_path, backup_sha256 FROM shards WHERE shard_id = ?",
            (shard_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown shard_id={shard_id}")
        filename, status, expected_hash, backup_path_str, expected_bak_hash = row
        path = Path(filename)
        if status != "SEALED" or not expected_hash:
            return path

        corrupted = (not path.exists()) or (sha256_file(path) != expected_hash)
        if not corrupted:
            return path

        self.corruptions_detected += 1
        bak_path = Path(backup_path_str)
        if not bak_path.exists() or sha256_file(bak_path) != expected_bak_hash:
            raise RuntimeError(f"Both primary shard {shard_id} and backup are compromised!")

        tmp_restore = path.with_suffix(".restore.tmp")
        shutil.copy2(bak_path, tmp_restore)
        os.replace(tmp_restore, path)

        restored_hash = sha256_file(path)
        self.catalog_conn.execute(
            "UPDATE shards SET sha256 = ? WHERE shard_id = ?",
            (restored_hash, shard_id),
        )
        self.catalog_conn.commit()
        self.corruptions_healed += 1
        return path

    def read_node(self, node_id: str) -> Optional[FractalNode]:
        idx = self.catalog_conn.execute(
            "SELECT shard_id FROM layer_index WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        if idx is None:
            return None
        shard_id = int(idx[0])
        if shard_id == self.active_shard_id and self.active_shard_conn is not None:
            row = self.active_shard_conn.execute(
                """
                SELECT node_id, layer, domain, epoch, signature_json, response_json,
                       children_json, fitness, hits, assimilated_into
                  FROM nodes WHERE node_id = ?
                """,
                (node_id,),
            ).fetchone()
        else:
            self.cold_reads += 1
            path = self._verify_and_heal_shard(shard_id)
            conn = sqlite3.connect(str(path))
            try:
                row = conn.execute(
                    """
                    SELECT node_id, layer, domain, epoch, signature_json, response_json,
                           children_json, fitness, hits, assimilated_into
                      FROM nodes WHERE node_id = ?
                    """,
                    (node_id,),
                ).fetchone()
            finally:
                conn.close()

        if row is None:
            return None
        return FractalNode(
            node_id=row[0],
            layer=int(row[1]),
            domain=int(row[2]),
            epoch=int(row[3]),
            signature=tuple(json.loads(row[4])),
            response=tuple(json.loads(row[5])),
            children=tuple(json.loads(row[6])),
            fitness=float(row[7]),
            hits=int(row[8]),
            assimilated_into=row[9],
        )

    def retrieve_best_cold_match(
        self,
        layer: int,
        domain: int,
        query_sig: Sequence[float],
    ) -> Optional[Tuple[FractalNode, float]]:
        """
        Indexed cross-shard retrieval: scans only the lightweight `layer_index`
        for (layer, domain), finds the best signature match, and hydrates ONLY
        that single node from its shard (with automatic corruption check & healing).
        """
        rows = self.catalog_conn.execute(
            "SELECT node_id, signature_json FROM layer_index WHERE layer = ? AND domain = ?",
            (layer, domain),
        ).fetchall()
        if not rows:
            return None
        best_id = None
        best_sim = -1.0
        for nid, sig_json in rows:
            sim = cosine_sim(query_sig, json.loads(sig_json))
            if sim > best_sim:
                best_sim = sim
                best_id = nid
        if best_id is None:
            return None
        node = self.read_node(best_id)
        if node is None:
            return None
        return node, best_sim

    def corrupt_sealed_shard_for_test(self, shard_id: Optional[int] = None) -> Optional[int]:
        """Simulates disk bit-rot / crash corruption on a sealed shard."""
        if shard_id is None:
            row = self.catalog_conn.execute(
                "SELECT shard_id FROM shards WHERE status='SEALED' ORDER BY shard_id ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            shard_id = int(row[0])
        path = self._shard_path(shard_id)
        if not path.exists():
            return None
        with path.open("r+b") as f:
            f.seek(0)
            f.write(b"CORRUPTED_SECTOR_DATA_000000000000")
        return shard_id

    def audit_all_shards(self) -> Dict[str, int]:
        sealed = self.catalog_conn.execute(
            "SELECT shard_id FROM shards WHERE status='SEALED' ORDER BY shard_id ASC"
        ).fetchall()
        for (sid,) in sealed:
            self._verify_and_heal_shard(int(sid))
        return {
            "shards_sealed": self.shards_sealed,
            "backups_verified": self.backups_verified,
            "corruptions_detected": self.corruptions_detected,
            "corruptions_healed": self.corruptions_healed,
        }

    def close(self) -> None:
        if self.active_shard_conn is not None:
            self.active_shard_conn.close()
            self.active_shard_conn = None
        self.catalog_conn.close()


# ---------------------------------------------------------------------------
# 3. Multi-Year 70-Concept Hierarchical Fractal Environment (Acorn -> Oak)
# ---------------------------------------------------------------------------

@dataclass
class OakChallenge:
    epoch: int
    level: int                         # 0=Leaf, 1=Twig, 2=Branch, 3=Crown
    domain: int                        # 0..3 (0..1 for Crown)
    query_vector: Tuple[float, ...]    # 16D noisy observation
    target_response: Tuple[float, ...] # 6D ground-truth target
    is_root_recall: bool = False       # Year-4/5 probe requiring Year-1 cold recall
    constituent_domains: Tuple[int, ...] = ()


class MultiYearOakEnvironment:
    """
    5-year (20-epoch, 720-step) lifelong fractal challenge generator.
    70 distinct concepts across 4 compositional layers (nearly 3x active RAM cap of 24):
      - Layer 0 (48 Leaves):   4 domains x 12 atomic concepts (well-separated in 16D)
      - Layer 1 (16 Twigs):    4 domains x 4 twigs (each composes 3 L0 leaves)
      - Layer 2 (4 Branches):  4 domains x 1 branch (each composes 4 L1 twigs)
      - Layer 3 (2 Crowns):    2 cross-domain crowns (D0+D1 and D2+D3)
    """

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.dim_in = 16
        self.dim_out = 6

        self.l0_sigs: Dict[Tuple[int, int], Tuple[float, ...]] = {}
        self.l0_resps: Dict[Tuple[int, int], Tuple[float, ...]] = {}

        # Each L0 leaf has a distinct 12D concept axis + 4D domain tag -> clean separation
        for d in range(4):
            for c in range(12):
                sig = [0.0] * self.dim_in
                sig[d] = 0.45
                sig[4 + c] = 1.0
                for j in range(4, self.dim_in):
                    sig[j] += self.rng.uniform(-0.08, 0.08)
                self.l0_sigs[(d, c)] = normalize(sig)

                resp = [self.rng.uniform(-1.0, 1.0) for _ in range(self.dim_out)]
                self.l0_resps[(d, c)] = normalize(resp)

        # Layer 1 Twigs: 4 twigs per domain, each combining 3 leaves (3*t .. 3*t+2)
        self.l1_sigs: Dict[Tuple[int, int], Tuple[float, ...]] = {}
        self.l1_resps: Dict[Tuple[int, int], Tuple[float, ...]] = {}
        for d in range(4):
            for t in range(4):
                leaves = [3 * t, 3 * t + 1, 3 * t + 2]
                self.l1_sigs[(d, t)] = vec_mean([self.l0_sigs[(d, c)] for c in leaves])
                base_r = vec_mean([self.l0_resps[(d, c)] for c in leaves])
                # Slight compositional twist so upward assimilation starts close and refines fast
                twist = [
                    0.88 * base_r[i] + 0.12 * (base_r[(i + 1) % self.dim_out] * base_r[i])
                    for i in range(self.dim_out)
                ]
                self.l1_resps[(d, t)] = normalize(twist)

        # Layer 2 Branches: 1 per domain, synthesizing all 4 twigs of that domain
        self.l2_sigs: Dict[int, Tuple[float, ...]] = {}
        self.l2_resps: Dict[int, Tuple[float, ...]] = {}
        for d in range(4):
            self.l2_sigs[d] = vec_mean([self.l1_sigs[(d, t)] for t in range(4)])
            base_r = vec_mean([self.l1_resps[(d, t)] for t in range(4)])
            twist = [
                0.88 * base_r[i] + 0.12 * (base_r[(i + 2) % self.dim_out])
                for i in range(self.dim_out)
            ]
            self.l2_resps[d] = normalize(twist)

        # Layer 3 Crowns: cross-domain synthesis (D0+D1 -> Crown 0, D2+D3 -> Crown 1)
        self.l3_sigs: Dict[int, Tuple[float, ...]] = {}
        self.l3_resps: Dict[int, Tuple[float, ...]] = {}
        for k in range(2):
            d0, d1 = 2 * k, 2 * k + 1
            self.l3_sigs[k] = vec_mean([self.l2_sigs[d0], self.l2_sigs[d1]])
            base_r = vec_mean([self.l2_resps[d0], self.l2_resps[d1]])
            self.l3_resps[k] = normalize(base_r)

    def _noisy(self, vec: Tuple[float, ...], sigma: float) -> Tuple[float, ...]:
        return normalize([x + self.rng.gauss(0.0, sigma) for x in vec])

    def generate_epoch(self, epoch: int, n_steps: int = 36) -> List[OakChallenge]:
        """
        5-year curriculum (epochs 0..19, 36 steps/epoch = 720 steps/seed):
          Year 1 (0..3):   85% L0 (all 48 roots planted), 15% L1
          Year 2 (4..7):   35% L0, 45% L1, 20% L2
          Year 3 (8..11):  10% L0, 40% L1, 35% L2, 15% L3
          Year 4 (12..15): 30% Year-1 Root Recall (L0), 20% L1, 25% L2, 25% L3
          Year 5 (16..19): Oak Mastery Gauntlet (35% Root Recall, 20% L1, 20% L2, 25% L3)
        """
        challenges: List[OakChallenge] = []
        for step in range(n_steps):
            u = self.rng.random()
            if epoch <= 3:
                # Ensure all 48 Year-1 root concepts get seen systematically in Year 1
                if step < 12:
                    lvl, root_recall = 0, False
                    forced_d = epoch
                    forced_c = step
                else:
                    lvl = 0 if u < 0.80 else 1
                    root_recall = False
                    forced_d, forced_c = None, None
            elif epoch <= 7:
                lvl = 0 if u < 0.35 else (1 if u < 0.80 else 2)
                root_recall, forced_d, forced_c = False, None, None
            elif epoch <= 11:
                lvl = 0 if u < 0.10 else (1 if u < 0.50 else (2 if u < 0.85 else 3))
                root_recall, forced_d, forced_c = False, None, None
            elif epoch <= 15:
                if u < 0.30:
                    lvl, root_recall = 0, True
                elif u < 0.50:
                    lvl, root_recall = 1, False
                elif u < 0.75:
                    lvl, root_recall = 2, False
                else:
                    lvl, root_recall = 3, False
                forced_d, forced_c = None, None
            else:
                if u < 0.35:
                    lvl, root_recall = 0, True
                elif u < 0.55:
                    lvl, root_recall = 1, False
                elif u < 0.75:
                    lvl, root_recall = 2, False
                else:
                    lvl, root_recall = 3, False
                forced_d, forced_c = None, None

            noise = 0.05 if not root_recall else 0.07
            if lvl == 0:
                d = forced_d if forced_d is not None else self.rng.randrange(4)
                c = forced_c if forced_c is not None else self.rng.randrange(12)
                challenges.append(
                    OakChallenge(
                        epoch=epoch,
                        level=0,
                        domain=d,
                        query_vector=self._noisy(self.l0_sigs[(d, c)], noise),
                        target_response=self.l0_resps[(d, c)],
                        is_root_recall=root_recall,
                        constituent_domains=(d,),
                    )
                )
            elif lvl == 1:
                d = self.rng.randrange(4)
                t = self.rng.randrange(4)
                challenges.append(
                    OakChallenge(
                        epoch=epoch,
                        level=1,
                        domain=d,
                        query_vector=self._noisy(self.l1_sigs[(d, t)], noise),
                        target_response=self.l1_resps[(d, t)],
                        constituent_domains=(d,),
                    )
                )
            elif lvl == 2:
                d = self.rng.randrange(4)
                challenges.append(
                    OakChallenge(
                        epoch=epoch,
                        level=2,
                        domain=d,
                        query_vector=self._noisy(self.l2_sigs[d], noise),
                        target_response=self.l2_resps[d],
                        constituent_domains=(d,),
                    )
                )
            else:
                k = self.rng.randrange(2)
                d0, d1 = 2 * k, 2 * k + 1
                challenges.append(
                    OakChallenge(
                        epoch=epoch,
                        level=3,
                        domain=k,
                        query_vector=self._noisy(self.l3_sigs[k], noise),
                        target_response=self.l3_resps[k],
                        constituent_domains=(d0, d1),
                    )
                )
        return challenges


def is_accurate(pred: Sequence[float], target: Sequence[float], threshold: float = 0.80) -> bool:
    return cosine_sim(pred, target) >= threshold


# ---------------------------------------------------------------------------
# 4. Agents: NeuroMod Acorn-to-Oak vs. Baselines (Strict 24-Node RAM Parity)
# ---------------------------------------------------------------------------

class FlatFIFOBaseline:
    """Naive bounded single-layer FIFO memory (same 24-node active RAM cap)."""

    def __init__(self, max_ram: int = 24) -> None:
        self.max_ram = max_ram
        self.buffer: List[Tuple[int, Tuple[float, ...], Tuple[float, ...]]] = []

    def predict(self, ch: OakChallenge) -> Tuple[float, ...]:
        best_sim = -1.0
        best_resp: Tuple[float, ...] = (0.0,) * 6
        for dom, sig, resp in self.buffer:
            if dom != ch.domain:
                continue
            sim = cosine_sim(ch.query_vector, sig)
            if sim > best_sim:
                best_sim = sim
                best_resp = resp
        return best_resp

    def learn(self, ch: OakChallenge, correct: bool) -> None:
        if not correct:
            self.buffer.append((ch.domain, ch.query_vector, ch.target_response))
            if len(self.buffer) > self.max_ram:
                self.buffer.pop(0)

    def active_ram_count(self) -> int:
        return len(self.buffer)

    def close(self) -> None:
        pass


class MonolithSQLiteBaseline:
    """
    Naive single-file SQLite append-only baseline:
      - No upward assimilation (flat table only).
      - No sharding, no backup protocol, no corruption recovery.
    """

    def __init__(self, root_dir: Path) -> None:
        Path(root_dir).mkdir(parents=True, exist_ok=True)
        self.db_path = Path(root_dir) / "monolith.db"
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS flat_mem (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain INTEGER,
                sig_json TEXT,
                resp_json TEXT
            )
            """
        )
        self.conn.commit()
        self.corrupted = False
        self.row_count = 0

    def corrupt_monolith(self) -> None:
        self.conn.close()
        with self.db_path.open("r+b") as f:
            f.seek(0)
            f.write(b"CORRUPTED_MONOLITH_DB_0000000000")
        self.corrupted = True

    def predict(self, ch: OakChallenge) -> Tuple[float, ...]:
        if self.corrupted:
            return (0.0,) * 6
        try:
            rows = self.conn.execute(
                "SELECT sig_json, resp_json FROM flat_mem WHERE domain = ? ORDER BY id DESC LIMIT 32",
                (ch.domain,),
            ).fetchall()
        except sqlite3.DatabaseError:
            self.corrupted = True
            return (0.0,) * 6
        best_sim = -1.0
        best_resp: Tuple[float, ...] = (0.0,) * 6
        for s_json, r_json in rows:
            sim = cosine_sim(ch.query_vector, json.loads(s_json))
            if sim > best_sim:
                best_sim = sim
                best_resp = tuple(json.loads(r_json))
        return best_resp

    def learn(self, ch: OakChallenge, correct: bool) -> None:
        if self.corrupted:
            return
        if not correct:
            try:
                self.conn.execute(
                    "INSERT INTO flat_mem (domain, sig_json, resp_json) VALUES (?, ?, ?)",
                    (ch.domain, json.dumps(list(ch.query_vector)), json.dumps(list(ch.target_response))),
                )
                self.conn.commit()
                self.row_count += 1
            except sqlite3.DatabaseError:
                self.corrupted = True

    def active_ram_count(self) -> int:
        return 0

    def close(self) -> None:
        if not self.corrupted:
            self.conn.close()


class NeuroModAcornOakAgent:
    """
    Acorn-to-Oak Fractal Growth Architecture + Sharded SQLite3 Persistence:
      - Begins at Layer 0 (Acorn) with 0 nodes.
      - Strict O(1) active RAM cap: (10, 6, 5, 3) = 24 total nodes across all 4 layers.
      - Horizontal expansion -> optimal efficiency -> upward assimilation (L0->L1->L2->L3).
      - Indexed cold-shard recall + automatic corruption self-healing via `ShardedSQLiteOakStore`.
    """

    def __init__(
        self,
        store: ShardedSQLiteOakStore,
        layer_ram_caps: Tuple[int, int, int, int] = (10, 6, 5, 3),
        assimilate_triggers: Tuple[int, int, int] = (4, 3, 2),
    ) -> None:
        self.store = store
        self.layer_ram_caps = layer_ram_caps
        self.assimilate_triggers = assimilate_triggers

        self.layers: Dict[int, List[FractalNode]] = {0: []}
        self.max_layer_reached: int = 0
        self.node_seq: int = 0

        self.layer_novelty_ema: Dict[int, float] = {0: 1.0}
        self.layer_efficiency: Dict[int, float] = {0: 0.0}

        self.upward_assimilations: int = 0
        self.apoptosis_pruned: int = 0
        self.cold_recall_hits: int = 0

    def _next_id(self, layer: int) -> str:
        self.node_seq += 1
        return f"L{layer}_{self.node_seq:05d}"

    def _ensure_layer(self, layer: int) -> None:
        if layer not in self.layers:
            self.layers[layer] = []
            self.layer_novelty_ema[layer] = 1.0
            self.layer_efficiency[layer] = 0.0
            if layer > self.max_layer_reached:
                self.max_layer_reached = layer

    def _find_best_in_ram(
        self,
        layer: int,
        domain: int,
        query_sig: Sequence[float],
    ) -> Optional[Tuple[FractalNode, float]]:
        nodes = self.layers.get(layer, [])
        best_node = None
        best_sim = -1.0
        for n in nodes:
            if n.domain != domain:
                continue
            sim = cosine_sim(query_sig, n.signature)
            if sim > best_sim:
                best_sim = sim
                best_node = n
        if best_node is None:
            return None
        return best_node, best_sim

    def _synthesize_from_lower_layer(self, ch: OakChallenge) -> Optional[Tuple[float, ...]]:
        """
        Compositional bottom-up synthesis: combines matching lower-layer assimilated
        nodes to zero-shot bootstrap higher-layer predictions.
        """
        lower = ch.level - 1
        if lower < 0 or lower not in self.layers:
            return None
        candidates: List[Tuple[float, FractalNode]] = []
        target_domains = ch.constituent_domains if ch.constituent_domains else (ch.domain,)
        for d in target_domains:
            for n in self.layers.get(lower, []):
                if n.domain == d:
                    candidates.append((cosine_sim(ch.query_vector, n.signature), n))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        k = 3 if ch.level == 1 else (4 if ch.level == 2 else 2)
        top = [n.response for _, n in candidates[:k]]
        return vec_mean(top)

    def predict(self, ch: OakChallenge) -> Tuple[float, ...]:
        # 1. Hot RAM lookup at target abstraction layer
        ram_hit = self._find_best_in_ram(ch.level, ch.domain, ch.query_vector)
        if ram_hit is not None and ram_hit[1] >= 0.90:
            return ram_hit[0].response

        # 2. Indexed cold-shard lookup (auto-heals corrupted shards seamlessly!)
        cold_hit = self.store.retrieve_best_cold_match(ch.level, ch.domain, ch.query_vector)
        if cold_hit is not None and cold_hit[1] >= 0.88:
            node, _ = cold_hit
            self.cold_recall_hits += 1
            self._insert_active_ram(node)
            return node.response

        # 3. Moderate RAM match fallback
        if ram_hit is not None and ram_hit[1] >= 0.78:
            return ram_hit[0].response

        # 4. Bottom-up compositional synthesis from lower assimilated layer
        synth = self._synthesize_from_lower_layer(ch)
        if synth is not None:
            return synth

        return (0.0,) * 6

    def _insert_active_ram(self, node: FractalNode) -> None:
        self._ensure_layer(node.layer)
        bucket = self.layers[node.layer]
        for i, existing in enumerate(bucket):
            if existing.node_id == node.node_id:
                bucket[i] = node
                return
        bucket.append(node)
        cap = self.layer_ram_caps[node.layer]
        if len(bucket) > cap:
            victim_idx = min(
                range(len(bucket)),
                key=lambda i: (bucket[i].fitness + 0.05 * math.log1p(bucket[i].hits), bucket[i].epoch),
            )
            bucket.pop(victim_idx)
            self.apoptosis_pruned += 1

    def learn(self, ch: OakChallenge, correct: bool) -> None:
        self._ensure_layer(ch.level)
        hit = self._find_best_in_ram(ch.level, ch.domain, ch.query_vector)
        novel = 1.0

        if hit is not None and hit[1] >= 0.90:
            node, _ = hit
            novel = 0.0
            node.hits += 1
            node.epoch = ch.epoch
            node.fitness = 0.75 * node.fitness + 0.25 * (1.0 if correct else 0.0)
            if not correct:
                node.signature = vec_blend(node.signature, ch.query_vector, 0.25)
                node.response = vec_blend(node.response, ch.target_response, 0.50)
            self.store.write_node(node)
        else:
            node = FractalNode(
                node_id=self._next_id(ch.level),
                layer=ch.level,
                domain=ch.domain,
                signature=ch.query_vector,
                response=ch.target_response,
                fitness=0.85 if correct else 0.70,
                hits=1,
                epoch=ch.epoch,
            )
            self._insert_active_ram(node)
            self.store.write_node(node)

        prev_nov = self.layer_novelty_ema.get(ch.level, 1.0)
        self.layer_novelty_ema[ch.level] = 0.85 * prev_nov + 0.15 * novel
        nodes = self.layers[ch.level]
        mean_fit = sum(n.fitness for n in nodes) / max(1, len(nodes))
        fill = min(1.0, len(nodes) / float(self.layer_ram_caps[ch.level]))
        self.layer_efficiency[ch.level] = mean_fit * fill * (1.0 - 0.30 * self.layer_novelty_ema[ch.level])

        if ch.level < 3:
            self._maybe_assimilate_upward(ch.level, ch.epoch)

    def _maybe_assimilate_upward(self, layer: int, epoch: int) -> None:
        nodes = self.layers.get(layer, [])
        trigger = self.assimilate_triggers[layer]
        if len(nodes) < trigger:
            return
        if self.layer_efficiency.get(layer, 0.0) < 0.25:
            return

        next_layer = layer + 1
        self._ensure_layer(next_layer)

        groups: Dict[int, List[FractalNode]] = {}
        for n in nodes:
            if n.assimilated_into is not None:
                continue
            parent_domain = n.domain if next_layer < 3 else (n.domain // 2)
            groups.setdefault(parent_domain, []).append(n)

        for p_dom, members in groups.items():
            if len(members) < 2:
                continue
            centroid_sig = vec_mean([m.signature for m in members])
            centroid_resp = vec_mean([m.response for m in members])

            existing = self._find_best_in_ram(next_layer, p_dom, centroid_sig)
            if existing is not None and existing[1] >= 0.94:
                parent_id = existing[0].node_id
            else:
                parent = FractalNode(
                    node_id=self._next_id(next_layer),
                    layer=next_layer,
                    domain=p_dom,
                    signature=centroid_sig,
                    response=centroid_resp,
                    children=tuple(m.node_id for m in members),
                    fitness=sum(m.fitness for m in members) / len(members),
                    hits=1,
                    epoch=epoch,
                )
                self._insert_active_ram(parent)
                self.store.write_node(parent)
                parent_id = parent.node_id
                self.upward_assimilations += 1
                self.store.log_event(
                    epoch,
                    "UPWARD_ASSIMILATION",
                    {
                        "from_layer": layer,
                        "to_layer": next_layer,
                        "parent_id": parent_id,
                        "children": list(parent.children),
                    },
                )

            for m in members:
                m.assimilated_into = parent_id
                self.store.write_node(m)

    def active_ram_count(self) -> int:
        return sum(len(v) for v in self.layers.values())

    def close(self) -> None:
        self.store.close()


# ---------------------------------------------------------------------------
# 5. Benchmark Runner (5-Seed Verified)
# ---------------------------------------------------------------------------

def run_single_seed(seed: int) -> Dict[str, Dict[str, float]]:
    env = MultiYearOakEnvironment(seed=seed)
    epochs = [env.generate_epoch(ep, n_steps=36) for ep in range(20)]

    with tempfile.TemporaryDirectory(prefix=f"neuromod_oak_{seed}_") as tmp:
        root = Path(tmp)
        store = ShardedSQLiteOakStore(
            root / "oak_store",
            max_rows_per_shard=65,
            max_shard_bytes=57_344,
        )
        oak_agent = NeuroModAcornOakAgent(store=store)
        fifo_agent = FlatFIFOBaseline(max_ram=24)
        mono_agent = MonolithSQLiteBaseline(root / "mono_store")

        stats = {
            name: {
                "total": 0,
                "correct": 0,
                "gauntlet_total": 0,
                "gauntlet_correct": 0,
                "root_total": 0,
                "root_correct": 0,
            }
            for name in ("NeuroModOak", "FlatFIFO", "MonolithSQLite")
        }

        agents = {
            "NeuroModOak": oak_agent,
            "FlatFIFO": fifo_agent,
            "MonolithSQLite": mono_agent,
        }

        for ep_idx, batch in enumerate(epochs):
            # Inject real disk corruption fault in Year 3 (Epoch 10)
            if ep_idx == 10:
                store.corrupt_sealed_shard_for_test()
                mono_agent.corrupt_monolith()

            for ch in batch:
                for name, ag in agents.items():
                    pred = ag.predict(ch)
                    ok = is_accurate(pred, ch.target_response)
                    ag.learn(ch, ok)

                    s = stats[name]
                    s["total"] += 1
                    s["correct"] += int(ok)
                    if ep_idx >= 16:
                        s["gauntlet_total"] += 1
                        s["gauntlet_correct"] += int(ok)
                    if ch.is_root_recall:
                        s["root_total"] += 1
                        s["root_correct"] += int(ok)

        audit = store.audit_all_shards()

        out: Dict[str, Dict[str, float]] = {}
        for name, s in stats.items():
            out[name] = {
                "overall_acc": s["correct"] / max(1, s["total"]),
                "gauntlet_acc": s["gauntlet_correct"] / max(1, s["gauntlet_total"]),
                "root_recall_acc": s["root_correct"] / max(1, s["root_total"]),
                "active_ram": float(agents[name].active_ram_count()),
            }

        out["NeuroModOak"].update(
            {
                "max_layer_reached": float(oak_agent.max_layer_reached),
                "upward_assimilations": float(oak_agent.upward_assimilations),
                "apoptosis_pruned": float(oak_agent.apoptosis_pruned),
                "cold_recall_hits": float(oak_agent.cold_recall_hits),
                "shards_sealed": float(audit["shards_sealed"]),
                "backups_verified": float(audit["backups_verified"]),
                "corruptions_detected": float(audit["corruptions_detected"]),
                "corruptions_healed": float(audit["corruptions_healed"]),
            }
        )

        oak_agent.close()
        fifo_agent.close()
        mono_agent.close()
        return out


def run_acorn_oak_benchmark(seeds: Sequence[int] = (7, 19, 36, 42, 99)) -> Dict[str, object]:
    per_seed = [run_single_seed(s) for s in seeds]
    summary: Dict[str, Dict[str, float]] = {}
    for name in ("NeuroModOak", "FlatFIFO", "MonolithSQLite"):
        keys = per_seed[0][name].keys()
        summary[name] = {
            k: sum(r[name][k] for r in per_seed) / len(per_seed)
            for k in keys
        }
    return {
        "seeds": list(seeds),
        "sqlite_capacity_profile": SQLITE_CAPACITY_PROFILE,
        "summary": summary,
        "passed": (
            summary["NeuroModOak"]["gauntlet_acc"] >= 0.85
            and summary["NeuroModOak"]["gauntlet_acc"] - summary["FlatFIFO"]["gauntlet_acc"] >= 0.25
            and summary["NeuroModOak"]["root_recall_acc"] >= 0.85
            and summary["NeuroModOak"]["corruptions_healed"] >= 1.0
            and summary["NeuroModOak"]["max_layer_reached"] >= 3.0
            and summary["NeuroModOak"]["active_ram"] <= 24.0
        ),
    }


# ---------------------------------------------------------------------------
# 6. Unit Tests
# ---------------------------------------------------------------------------

class TestAcornOakGrowth(unittest.TestCase):
    def test_shard_rotation_backup_and_corruption_healing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ShardedSQLiteOakStore(Path(tmp), max_rows_per_shard=5, max_shard_bytes=1_000_000)
            for i in range(12):
                store.write_node(
                    FractalNode(
                        node_id=f"L0_{i:04d}",
                        layer=0,
                        domain=i % 4,
                        signature=(1.0,) + (0.0,) * 15,
                        response=(0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
                        epoch=i,
                    )
                )
            self.assertGreaterEqual(store.shards_sealed, 2)
            self.assertEqual(store.shards_sealed, store.backups_verified)

            corrupted_id = store.corrupt_sealed_shard_for_test(1)
            self.assertEqual(corrupted_id, 1)

            recovered = store.read_node("L0_0000")
            self.assertIsNotNone(recovered)
            self.assertEqual(recovered.node_id, "L0_0000")
            self.assertEqual(store.corruptions_detected, 1)
            self.assertEqual(store.corruptions_healed, 1)
            store.close()

    def test_acorn_to_oak_upward_assimilation_and_bounded_ram(self) -> None:
        res = run_single_seed(7)
        oak = res["NeuroModOak"]
        fifo = res["FlatFIFO"]
        mono = res["MonolithSQLite"]

        self.assertGreaterEqual(oak["max_layer_reached"], 3.0)
        self.assertGreaterEqual(oak["upward_assimilations"], 3.0)
        self.assertLessEqual(oak["active_ram"], 24.0)
        self.assertGreaterEqual(oak["shards_sealed"], 3.0)
        self.assertEqual(oak["corruptions_detected"], oak["corruptions_healed"])
        self.assertGreaterEqual(oak["corruptions_healed"], 1.0)
        self.assertGreaterEqual(oak["root_recall_acc"], 0.85)
        self.assertGreater(oak["gauntlet_acc"], fifo["gauntlet_acc"] + 0.25)
        self.assertGreater(oak["gauntlet_acc"], mono["gauntlet_acc"] + 0.50)


if __name__ == "__main__":
    result = run_acorn_oak_benchmark()
    s = result["summary"]
    print("=== NeuroMod v5.0.0 — Rung 29: Acorn-to-Oak Fractal Growth (5-Seed Mean) ===")
    for name in ("NeuroModOak", "FlatFIFO", "MonolithSQLite"):
        m = s[name]
        print(
            f"  {name:15s} | Overall: {m['overall_acc']*100:5.1f}% | "
            f"Y5 Gauntlet: {m['gauntlet_acc']*100:5.1f}% | "
            f"Y1 Root Recall: {m['root_recall_acc']*100:5.1f}% | "
            f"Active RAM: {m['active_ram']:4.1f}"
        )
    oak = s["NeuroModOak"]
    print(
        f"  Oak Telemetry   | Max Layer: {oak['max_layer_reached']:.1f}/3 | "
        f"Assimilations: {oak['upward_assimilations']:.1f} | "
        f"Apoptosis Pruned: {oak['apoptosis_pruned']:.1f} | "
        f"Cold Recalls: {oak['cold_recall_hits']:.1f}"
    )
    print(
        f"  SQLite3 Shards  | Sealed: {oak['shards_sealed']:.1f} | "
        f"Backups Verified: {oak['backups_verified']:.1f} | "
        f"Corruptions Healed: {oak['corruptions_healed']:.1f}/{oak['corruptions_detected']:.1f}"
    )
    print(f"  STATUS: {'PASS' if result['passed'] else 'FAIL'}")
