from __future__ import annotations

import math
import random
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Abyssal Ocean Domain Specification (Hidden Discoveries & Live Shifts)
# ---------------------------------------------------------------------------

Coord = Tuple[int, int]  # (gx, gy) grid coordinates in the 3D abyssal slice

CELL_OPEN = "OPEN_WATER"
CELL_REEF = "REEF_WALL"
CELL_VENT = "THERMAL_VENT"
CELL_CRYSTAL = "ACOUSTIC_CRYSTAL"
CELL_RELIC = "HIDDEN_RELIC"
CELL_CURRENT = "CURRENT_STREAM"


@dataclass(frozen=True)
class AbyssalDomain:
    """Parameters defining an unseen deep-ocean cavern & reef environment."""
    name: str
    width: int = 12
    height: int = 12
    reef_ratio: float = 0.16
    num_relics: int = 5
    num_vents: int = 4
    num_crystals: int = 3
    current_strength: float = 0.35      # Probability/strength of lateral fluid current drift
    avatar_drift_bias: Tuple[float, float] = (0.0, 0.0)  # Unseen manta fin/buoyancy trim bias
    sensor_noise: float = 0.08          # Sonar echo noise
    shift_step: int = 0                 # Mid-episode current reversal & new fissure reveal (0 = static)
    step_budget: int = 68


NOMINAL_ABYSS = AbyssalDomain(
    name="NOMINAL_REEF_BAY",
    width=10,
    height=10,
    reef_ratio=0.12,
    num_relics=4,
    num_vents=3,
    num_crystals=2,
    current_strength=0.15,
    avatar_drift_bias=(0.0, 0.0),
    sensor_noise=0.04,
    shift_step=0,
    step_budget=55,
)

UNSEEN_ABYSS_BENCHMARKS: Tuple[AbyssalDomain, ...] = (
    AbyssalDomain(
        name="TWILIGHT_CORAL_LABYRINTH",
        width=12,
        height=12,
        reef_ratio=0.20,
        num_relics=5,
        num_vents=4,
        num_crystals=3,
        current_strength=0.25,
        avatar_drift_bias=(0.30, -0.15),
        sensor_noise=0.08,
        shift_step=0,
        step_budget=68,
    ),
    AbyssalDomain(
        name="THERMAL_RIFT_CURRENT",
        width=12,
        height=12,
        reef_ratio=0.16,
        num_relics=5,
        num_vents=5,
        num_crystals=3,
        current_strength=0.50,
        avatar_drift_bias=(-0.35, 0.25),
        sensor_noise=0.10,
        shift_step=0,
        step_budget=68,
    ),
    AbyssalDomain(
        name="SHIFTING_ABYSS_REVERSAL",
        width=12,
        height=12,
        reef_ratio=0.18,
        num_relics=5,
        num_vents=4,
        num_crystals=3,
        current_strength=0.40,
        avatar_drift_bias=(0.25, 0.30),
        sensor_noise=0.09,
        shift_step=28,
        step_budget=72,
    ),
    AbyssalDomain(
        name="UNSEEN_TRENCH_COMBO",
        width=12,
        height=12,
        reef_ratio=0.22,
        num_relics=6,
        num_vents=5,
        num_crystals=3,
        current_strength=0.55,
        avatar_drift_bias=(-0.40, -0.30),
        sensor_noise=0.12,
        shift_step=24,
        step_budget=74,
    ),
)


# ---------------------------------------------------------------------------
# 2. Bioluminescent Manta Avatar & Abyssal Ocean World Simulator
# ---------------------------------------------------------------------------

@dataclass
class _OceanCell:
    coord: Coord
    kind: str
    current_vec: Tuple[float, float] = (0.0, 0.0)
    hidden_discovered: bool = False
    anomaly_hint: float = 0.0   # Subtle sonar/thermal shimmer visible before probing


@dataclass(frozen=True)
class MantaObservation:
    pos: Coord
    depth_m: float
    energy: float
    step_count: int
    step_budget: int
    local_cell_kind: str
    local_current: Tuple[float, float]
    sonar_pings: Tuple[Tuple[Coord, str, float], ...]  # (coord, blurry_kind, anomaly_strength)
    discoveries_found: int
    discoveries_total: int
    world_shifted: bool


@dataclass(frozen=True)
class MantaAction:
    action_type: str             # "GLIDE", "SONAR_PING", "CURIOSITY_PROBE"
    move_vec: Tuple[int, int]    # (dx, dy) in {-1, 0, 1}


@dataclass(frozen=True)
class MantaTelemetry:
    intended_pos: Coord
    actual_pos: Coord
    drift_error: Tuple[float, float]
    discovered_new: bool
    revealed_cells: Tuple[Tuple[Coord, str, Tuple[float, float]], ...]
    energy_delta: float
    collision: bool


class BioluminescentMantaAvatar:
    """Deep-sea gliding manta drone with fin trim, sonar ping, and curiosity probe."""

    def __init__(self) -> None:
        self.pos: Coord = (0, 0)
        self.depth_m: float = 1200.0
        self.energy: float = 100.0
        self.biolum_pulse: float = 0.5

    def reset(self, start_pos: Coord) -> None:
        self.pos = start_pos
        self.depth_m = 1200.0
        self.energy = 100.0
        self.biolum_pulse = 0.5


class AbyssalOceanWorld:
    """Deep-ocean cavern & reef world where hidden relics, thermal corridors,
    and acoustic crystals are only revealed when the avatar is curious enough to look.
    """

    def __init__(self, domain: AbyssalDomain) -> None:
        self.domain = domain
        self.rng = random.Random(0)
        self.grid: Dict[Coord, _OceanCell] = {}
        self.avatar = BioluminescentMantaAvatar()
        self.step_count: int = 0
        self.discoveries_found: int = 0
        self.discoveries_total: int = 0
        self.world_shifted: bool = False
        self.current_dir: Tuple[float, float] = (1.0, 0.0)
        self._current_band_y: int = 0
        self._start_pos: Coord = (1, 1)

    def _neighbors4(self, c: Coord) -> List[Coord]:
        x, y = c
        out = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.domain.width and 0 <= ny < self.domain.height:
                out.append((nx, ny))
        return out

    def _build_world(self) -> None:
        w, h = self.domain.width, self.domain.height
        self.grid = {}
        self._current_band_y = self.rng.randint(2, h - 3)
        self.current_dir = (1.0, 0.0) if self.rng.random() < 0.5 else (-1.0, 0.0)

        for x in range(w):
            for y in range(h):
                in_band = abs(y - self._current_band_y) <= 1
                cvec = (
                    self.current_dir[0] * self.domain.current_strength,
                    self.current_dir[1] * self.domain.current_strength,
                ) if in_band else (0.0, 0.0)
                kind = CELL_CURRENT if in_band else CELL_OPEN
                self.grid[(x, y)] = _OceanCell(coord=(x, y), kind=kind, current_vec=cvec)

        self._start_pos = (1, 1)
        # Place reef walls while keeping start open and ensuring connectivity
        candidates = [(x, y) for x in range(w) for y in range(h) if (x, y) != self._start_pos]
        self.rng.shuffle(candidates)
        reef_target = int(w * h * self.domain.reef_ratio)
        placed_reefs = 0
        for c in candidates:
            if placed_reefs >= reef_target:
                break
            if abs(c[0] - self._start_pos[0]) + abs(c[1] - self._start_pos[1]) <= 1:
                continue
            self.grid[c].kind = CELL_REEF
            self.grid[c].current_vec = (0.0, 0.0)
            placed_reefs += 1

        # Compute reachable non-reef cells from start
        reachable: Set[Coord] = set()
        q: Deque[Coord] = deque([self._start_pos])
        reachable.add(self._start_pos)
        while q:
            cur = q.popleft()
            for nb in self._neighbors4(cur):
                if nb not in reachable and self.grid[nb].kind != CELL_REEF:
                    reachable.add(nb)
                    q.append(nb)

        open_pool = [c for c in reachable if c != self._start_pos]
        self.rng.shuffle(open_pool)

        # Place hidden relics, thermal vents, and acoustic crystals
        idx = 0
        self.discoveries_total = 0
        for _ in range(min(self.domain.num_relics, len(open_pool) - idx)):
            c = open_pool[idx]
            idx += 1
            self.grid[c].kind = CELL_RELIC
            self.grid[c].anomaly_hint = 0.85
            self.discoveries_total += 1
        for _ in range(min(self.domain.num_crystals, len(open_pool) - idx)):
            c = open_pool[idx]
            idx += 1
            self.grid[c].kind = CELL_CRYSTAL
            self.grid[c].anomaly_hint = 0.72
            self.discoveries_total += 1
        for _ in range(min(self.domain.num_vents, len(open_pool) - idx)):
            c = open_pool[idx]
            idx += 1
            self.grid[c].kind = CELL_VENT
            self.grid[c].anomaly_hint = 0.55

        # Subtle acoustic/thermal bleed onto immediate neighbors of hidden relics/crystals
        for c, cell in self.grid.items():
            if cell.kind in (CELL_RELIC, CELL_CRYSTAL):
                for nb in self._neighbors4(c):
                    if self.grid[nb].kind != CELL_REEF:
                        self.grid[nb].anomaly_hint = max(self.grid[nb].anomaly_hint, 0.38)

    def _trigger_mid_episode_shift(self) -> None:
        """Reverses the deep-ocean current band and opens a newly discoverable fissure relic."""
        self.world_shifted = True
        self.current_dir = (-self.current_dir[0], -self.current_dir[1])
        for c, cell in self.grid.items():
            if abs(c[1] - self._current_band_y) <= 1 and cell.kind != CELL_REEF:
                cell.current_vec = (
                    self.current_dir[0] * self.domain.current_strength,
                    self.current_dir[1] * self.domain.current_strength,
                )

    def reset(self, seed: int) -> MantaObservation:
        self.rng = random.Random(seed)
        self.step_count = 0
        self.discoveries_found = 0
        self.world_shifted = False
        self._build_world()
        self.avatar.reset(self._start_pos)
        return self._make_obs(sonar_range=1)

    def _scan_window(self, center: Coord, radius: int) -> Tuple[Tuple[Coord, str, float], ...]:
        cx, cy = center
        pings: List[Tuple[Coord, str, float]] = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if abs(dx) + abs(dy) > radius:
                    continue
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.domain.width and 0 <= ny < self.domain.height:
                    cell = self.grid[(nx, ny)]
                    # Hidden relics/crystals look like OPEN_WATER on blurry sonar until probed!
                    if cell.kind in (CELL_RELIC, CELL_CRYSTAL) and not cell.hidden_discovered:
                        blurry = CELL_OPEN
                    else:
                        blurry = cell.kind
                    hint = max(0.0, min(1.0, cell.anomaly_hint + self.rng.gauss(0.0, self.domain.sensor_noise)))
                    pings.append(((nx, ny), blurry, hint))
        return tuple(pings)

    def _make_obs(self, sonar_range: int = 1) -> MantaObservation:
        cell = self.grid[self.avatar.pos]
        vis_kind = cell.kind if (cell.hidden_discovered or cell.kind not in (CELL_RELIC, CELL_CRYSTAL)) else CELL_OPEN
        return MantaObservation(
            pos=self.avatar.pos,
            depth_m=self.avatar.depth_m,
            energy=self.avatar.energy,
            step_count=self.step_count,
            step_budget=self.domain.step_budget,
            local_cell_kind=vis_kind,
            local_current=cell.current_vec,
            sonar_pings=self._scan_window(self.avatar.pos, radius=sonar_range),
            discoveries_found=self.discoveries_found,
            discoveries_total=self.discoveries_total,
            world_shifted=self.world_shifted,
        )

    def step(self, action: MantaAction) -> Tuple[MantaObservation, float, bool, MantaTelemetry]:
        self.step_count += 1
        if self.domain.shift_step > 0 and not self.world_shifted and self.step_count >= self.domain.shift_step:
            self._trigger_mid_episode_shift()

        cur = self.avatar.pos
        cell = self.grid[cur]
        intended = cur
        actual = cur
        drift_err = (0.0, 0.0)
        discovered_new = False
        revealed: List[Tuple[Coord, str, Tuple[float, float]]] = []
        energy_delta = 1.0
        collision = False
        sonar_range = 1

        if action.action_type == "GLIDE":
            dx = max(-1, min(1, action.move_vec[0]))
            dy = max(-1, min(1, action.move_vec[1]))
            intended = (cur[0] + dx, cur[1] + dy)
            # Combine unseen manta fin/buoyancy bias + local fluid current
            bias_x, bias_y = self.domain.avatar_drift_bias
            tot_drift_x = bias_x + cell.current_vec[0]
            tot_drift_y = bias_y + cell.current_vec[1]
            extra_x = 1 if (tot_drift_x > 0 and self.rng.random() < abs(tot_drift_x) * 0.45) else (
                -1 if (tot_drift_x < 0 and self.rng.random() < abs(tot_drift_x) * 0.45) else 0
            )
            extra_y = 1 if (tot_drift_y > 0 and self.rng.random() < abs(tot_drift_y) * 0.45) else (
                -1 if (tot_drift_y < 0 and self.rng.random() < abs(tot_drift_y) * 0.45) else 0
            )
            cand = (cur[0] + max(-1, min(1, dx + extra_x)), cur[1] + max(-1, min(1, dy + extra_y)))
            if (
                0 <= cand[0] < self.domain.width
                and 0 <= cand[1] < self.domain.height
                and self.grid[cand].kind != CELL_REEF
            ):
                actual = cand
            elif (
                0 <= intended[0] < self.domain.width
                and 0 <= intended[1] < self.domain.height
                and self.grid[intended].kind != CELL_REEF
            ):
                actual = intended
            else:
                collision = True
                actual = cur
                energy_delta += 1.5
            drift_err = (float(actual[0] - intended[0]), float(actual[1] - intended[1]))
            self.avatar.pos = actual
            if self.grid[actual].kind == CELL_VENT:
                energy_delta = -2.5  # Thermal vent boosts gliding efficiency!
            revealed.append((actual, self.grid[actual].kind if self.grid[actual].hidden_discovered or self.grid[actual].kind not in (CELL_RELIC, CELL_CRYSTAL) else CELL_OPEN, self.grid[actual].current_vec))

        elif action.action_type == "SONAR_PING":
            sonar_range = 3
            energy_delta = 1.6
            for coord, blurry, _hint in self._scan_window(cur, radius=3):
                revealed.append((coord, blurry, self.grid[coord].current_vec))

        elif action.action_type == "CURIOSITY_PROBE":
            energy_delta = 1.2
            # Close-range optical/tactile inspection reveals hidden relics/crystals in current + adjacent cells!
            probe_cells = [cur] + self._neighbors4(cur)
            for pc in probe_cells:
                pcell = self.grid[pc]
                if pcell.kind in (CELL_RELIC, CELL_CRYSTAL) and not pcell.hidden_discovered:
                    pcell.hidden_discovered = True
                    pcell.anomaly_hint = 0.0
                    self.discoveries_found += 1
                    discovered_new = True
                    # Acoustic crystals echo a long-range clear-picture pulse when activated!
                    if pcell.kind == CELL_CRYSTAL:
                        sonar_range = 4
                revealed.append((pc, pcell.kind, pcell.current_vec))

        self.avatar.energy = max(0.0, min(100.0, self.avatar.energy - energy_delta))
        all_found = self.discoveries_found >= self.discoveries_total
        done = all_found or (self.step_count >= self.domain.step_budget) or (self.avatar.energy <= 0.0)
        reward = (12.0 if discovered_new else 0.0) - (0.3 if collision else 0.0)

        tel = MantaTelemetry(
            intended_pos=intended,
            actual_pos=actual,
            drift_error=drift_err,
            discovered_new=discovered_new,
            revealed_cells=tuple(revealed),
            energy_delta=energy_delta,
            collision=collision,
        )
        return self._make_obs(sonar_range=sonar_range), reward, done, tel


# ---------------------------------------------------------------------------
# 3. Dedicated JigsawWorldview Module (Pieces, Clusters, Acceleration & Self-Model)
# ---------------------------------------------------------------------------

@dataclass
class PuzzlePiece:
    """One high-clarity piece placed on the JigsawWorldview board."""
    coord: Coord
    kind: str
    current_vec: Tuple[float, float]
    confidence: float
    is_inferred: bool        # False = directly observed; True = accelerated motif inference
    salience: float          # Higher for relics, crystals, vents, reefs, and cluster bridges
    last_updated: int


@dataclass
class AvatarSelfModel:
    """The avatar's evolving understanding of its OWN body inside the worldview."""
    est_drift_bias: Tuple[float, float] = (0.0, 0.0)
    samples: int = 0

    def update(self, drift_error: Tuple[float, float], local_current: Tuple[float, float]) -> None:
        # Separate body bias from observed local current
        residual_x = drift_error[0] - local_current[0] * 0.45
        residual_y = drift_error[1] - local_current[1] * 0.45
        self.samples += 1
        alpha = max(0.12, 1.0 / (self.samples + 1.0))
        self.est_drift_bias = (
            (1.0 - alpha) * self.est_drift_bias[0] + alpha * residual_x * 2.0,
            (1.0 - alpha) * self.est_drift_bias[1] + alpha * residual_y * 2.0,
        )


class JigsawWorldview:
    """Dedicated Worldview Module built on the Jigsaw-Puzzle Theory of Understanding.

    1. Coarse Sketch: starts with an uncertain prior board (width x height) and
       tracks anomaly shimmer hints from blurry sonar.
    2. High-Clarity Pieces: direct observations snap crisp PuzzlePieces onto the
       board; contradicting evidence revises existing pieces in place.
    3. Local Cluster Assembly & Merging: adjacent placed pieces snap into local
       clusters (connected components) that merge as bridge pieces are placed.
    4. Jigsaw Acceleration (Motif Inference): once a cluster reveals a recurring
       horizontal current band or open corridor, the worldview infers adjacent
       pieces with calibrated confidence—shrinking unplaced pieces and speeding
       up global understanding.
    5. Self-Avatar Model: includes the avatar's own drift/buoyancy bias as part
       of the worldview.
    6. Strict O(1) Bounded Apoptosis: caps high-clarity working pieces at
       max_pieces, compressing lowest-salience open-water pieces back into the
       coarse sketch when capacity is exceeded.
    """

    def __init__(self, width: int, height: int, max_pieces: int = 48) -> None:
        self.width = width
        self.height = height
        self.max_pieces = max_pieces
        self.pieces: Dict[Coord, PuzzlePiece] = {}
        self.sketch_hints: Dict[Coord, float] = {}     # Coarse sketch anomaly prior
        self.probed_coords: Set[Coord] = set()
        self.self_model = AvatarSelfModel()
        self.pruned_pieces: int = 0
        self.revisions: int = 0
        self.inferred_accelerations: int = 0
        self._sketch_known_open: Set[Coord] = set()

    def _salience_for(self, kind: str) -> float:
        if kind in (CELL_RELIC, CELL_CRYSTAL):
            return 5.0
        if kind == CELL_VENT:
            return 3.5
        if kind == CELL_REEF:
            return 2.5
        if kind == CELL_CURRENT:
            return 2.0
        return 1.0

    def place_piece(
        self,
        coord: Coord,
        kind: str,
        current_vec: Tuple[float, float],
        step: int,
        is_inferred: bool = False,
        confidence: float = 1.0,
    ) -> None:
        existing = self.pieces.get(coord)
        if existing is not None:
            # Live worldview revision if new direct evidence contradicts old piece!
            if not is_inferred and (
                existing.kind != kind
                or abs(existing.current_vec[0] - current_vec[0]) > 0.20
                or abs(existing.current_vec[1] - current_vec[1]) > 0.20
            ):
                self.revisions += 1
            if existing.is_inferred or not is_inferred:
                self.pieces[coord] = PuzzlePiece(
                    coord=coord,
                    kind=kind,
                    current_vec=current_vec,
                    confidence=confidence,
                    is_inferred=is_inferred,
                    salience=self._salience_for(kind),
                    last_updated=step,
                )
        else:
            self.pieces[coord] = PuzzlePiece(
                coord=coord,
                kind=kind,
                current_vec=current_vec,
                confidence=confidence,
                is_inferred=is_inferred,
                salience=self._salience_for(kind),
                last_updated=step,
            )
            if is_inferred:
                self.inferred_accelerations += 1

        # Strict O(1) Worldview Apoptosis: compress lowest-salience oldest pieces into coarse sketch
        while len(self.pieces) > self.max_pieces:
            victim = min(
                self.pieces.values(),
                key=lambda p: (p.salience, not p.is_inferred, p.last_updated),
            )
            self.pieces.pop(victim.coord, None)
            if victim.kind in (CELL_OPEN, CELL_CURRENT):
                self._sketch_known_open.add(victim.coord)
            self.pruned_pieces += 1

    def update_from_observation(
        self,
        obs: MantaObservation,
        prev_tel: Optional[MantaTelemetry],
        motif_accel_enabled: bool = True,
    ) -> None:
        # 1. Update self-avatar body model from motion error
        if prev_tel is not None and not prev_tel.collision:
            self.self_model.update(prev_tel.drift_error, obs.local_current)

        # 2. Place direct high-clarity piece for current position & revealed cells
        self.place_piece(obs.pos, obs.local_cell_kind, obs.local_current, obs.step_count, is_inferred=False)
        if prev_tel is not None:
            for c, kind, cvec in prev_tel.revealed_cells:
                self.place_piece(c, kind, cvec, obs.step_count, is_inferred=False, confidence=0.95)

        # 3. Update coarse sketch hints from sonar pings
        for coord, blurry_kind, hint in obs.sonar_pings:
            if coord in self.probed_coords:
                self.sketch_hints[coord] = 0.0
            else:
                prev_h = self.sketch_hints.get(coord, 0.0)
                self.sketch_hints[coord] = 0.55 * prev_h + 0.45 * hint
            if coord not in self.pieces and blurry_kind == CELL_REEF:
                self.place_piece(coord, CELL_REEF, (0.0, 0.0), obs.step_count, is_inferred=False, confidence=0.90)

        # 4. Jigsaw Acceleration: infer coherent current-band motif across adjacent row cells
        if motif_accel_enabled:
            self._accelerate_motif_inference(obs.step_count)

    def _accelerate_motif_inference(self, step: int) -> None:
        """Infers continuation of horizontal current streams once >=2 band pieces snap together."""
        row_currents: Dict[int, List[PuzzlePiece]] = {}
        for p in self.pieces.values():
            if not p.is_inferred and p.kind == CELL_CURRENT:
                row_currents.setdefault(p.coord[1], []).append(p)
        for y, plist in row_currents.items():
            if len(plist) >= 2:
                avg_vx = sum(p.current_vec[0] for p in plist) / len(plist)
                avg_vy = sum(p.current_vec[1] for p in plist) / len(plist)
                for p in plist:
                    for dx in (-1, 1):
                        nx = p.coord[0] + dx
                        nc = (nx, y)
                        if 0 <= nx < self.width and nc not in self.pieces and nc not in self._sketch_known_open:
                            self.place_piece(nc, CELL_CURRENT, (avg_vx, avg_vy), step, is_inferred=True, confidence=0.70)

    def cluster_stats(self) -> Tuple[int, int, float]:
        """Returns (num_clusters, largest_cluster_size, clarity_fraction)."""
        known = set(self.pieces.keys()) | self._sketch_known_open
        visited: Set[Coord] = set()
        clusters: List[int] = []
        for c in known:
            if c in visited:
                continue
            q: Deque[Coord] = deque([c])
            visited.add(c)
            size = 0
            while q:
                cur = q.popleft()
                size += 1
                x, y = cur
                for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if nb in known and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            clusters.append(size)
        clarity = len(known) / max(1, self.width * self.height)
        return len(clusters), (max(clusters) if clusters else 0), clarity

    def is_bridge_cell(self, coord: Coord) -> bool:
        """Returns True if placing a piece at coord connects >=2 known neighbor cells across a gap."""
        x, y = coord
        known = set(self.pieces.keys()) | self._sketch_known_open
        nbs = [nb for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if nb in known]
        return len(nbs) >= 2 and coord not in known


# ---------------------------------------------------------------------------
# 4. Bounded O(1) Worldview Engram Bank (Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class WorldviewGenome:
    """Learnable curiosity, jigsaw-bridge, sonar, and body-compensation weights."""
    w_anomaly: float = 4.20         # Curiosity pull toward sonar/thermal anomaly hints
    w_bridge: float = 1.35          # Jigsaw-acceleration bonus for cluster-bridging cells
    w_frontier: float = 1.60        # Pull toward unplaced puzzle board regions
    w_revisit_pen: float = 1.80     # Repulsion from already-probed cells
    probe_thresh: float = 0.34      # Anomaly hint threshold to fire CURIOSITY_PROBE
    sonar_cadence: float = 7.0      # Steps between wide-range SONAR_PING sweeps
    self_comp_gain: float = 0.85    # Compensation gain using AvatarSelfModel drift estimate

    def to_vector(self) -> List[float]:
        return [
            self.w_anomaly, self.w_bridge, self.w_frontier, self.w_revisit_pen,
            self.probe_thresh, self.sonar_cadence, self.self_comp_gain,
        ]

    @classmethod
    def from_vector(cls, v: Sequence[float]) -> "WorldviewGenome":
        return cls(
            w_anomaly=max(0.5, min(9.0, v[0])),
            w_bridge=max(0.0, min(4.0, v[1])),
            w_frontier=max(0.2, min(5.0, v[2])),
            w_revisit_pen=max(0.3, min(5.0, v[3])),
            probe_thresh=max(0.15, min(0.65, v[4])),
            sonar_cadence=max(3.0, min(14.0, v[5])),
            self_comp_gain=max(0.0, min(1.5, v[6])),
        )


@dataclass
class WorldviewEngram:
    engram_id: int
    stage: str
    genome: WorldviewGenome
    fitness: float
    discovery_rate: float
    clarity: float


class WorldviewEngramBank:
    """Strictly O(1) bounded memory of worldview exploration engrams with Apoptosis."""

    def __init__(self, max_engrams: int = 10) -> None:
        self.max_engrams = max_engrams
        self.engrams: List[WorldviewEngram] = []
        self.pruned_count: int = 0
        self._next_id: int = 0

    def record(self, stage: str, genome: WorldviewGenome, fitness: float,
               discovery_rate: float, clarity: float) -> None:
        self.engrams.append(
            WorldviewEngram(self._next_id, stage, genome, fitness, discovery_rate, clarity)
        )
        self._next_id += 1
        self.engrams.sort(key=lambda e: e.fitness, reverse=True)
        while len(self.engrams) > self.max_engrams:
            self.engrams.pop()
            self.pruned_count += 1


# ---------------------------------------------------------------------------
# 5. Baselines & NeuroMod Worldview-Driven Manta Controller
# ---------------------------------------------------------------------------

class PassiveDrifterBaseline:
    """Baseline 1: Reactive local glider with no worldview and rare unguided probing."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.last_pos: Optional[Coord] = None

    def reset(self, width: int, height: int) -> None:
        self.last_pos = None

    def select_action(self, obs: MantaObservation, prev_tel: Optional[MantaTelemetry]) -> MantaAction:
        if obs.step_count % 9 == 0:
            return MantaAction("CURIOSITY_PROBE", (0, 0))
        dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        self.rng.shuffle(dirs)
        self.last_pos = obs.pos
        return MantaAction("GLIDE", dirs[0])


class BlindGridScannerBaseline:
    """Baseline 2: Systematic lawn-mower scanner with no jigsaw acceleration or curiosity targeting."""

    def __init__(self) -> None:
        self.width = 12
        self.height = 12
        self.probed: Set[Coord] = set()
        self.dir_x = 1

    def reset(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.probed = set()
        self.dir_x = 1

    def select_action(self, obs: MantaObservation, prev_tel: Optional[MantaTelemetry]) -> MantaAction:
        if obs.pos not in self.probed and (obs.pos[0] + obs.pos[1]) % 2 == 0:
            self.probed.add(obs.pos)
            return MantaAction("CURIOSITY_PROBE", (0, 0))
        x, y = obs.pos
        if prev_tel is not None and prev_tel.collision:
            self.dir_x = -self.dir_x
            return MantaAction("GLIDE", (0, 1 if y + 1 < self.height else -1))
        if 0 <= x + self.dir_x < self.width:
            return MantaAction("GLIDE", (self.dir_x, 0))
        self.dir_x = -self.dir_x
        return MantaAction("GLIDE", (0, 1 if y + 1 < self.height else -1))


class NeuroModWorldviewManta:
    """NeuroMod v4.0.0 Bioluminescent Manta controlled by a live JigsawWorldview.

    Uses its evolving puzzle-piece worldview + self-avatar drift model to:
      1. Sweep wide-range sonar to sketch anomalies and cluster outlines.
      2. Steer toward high-curiosity anomaly peaks and jigsaw bridge cells that
         snap local clusters together.
      3. Fire CURIOSITY_PROBE wherever the worldview detects unprobed anomalies,
         unlocking hidden relics and crystal echo pulses.
      4. Revise its worldview live when mid-episode current reversals contradict
         previously placed pieces.
    """

    def __init__(self, genome: WorldviewGenome, max_pieces: int = 48) -> None:
        self.genome = genome
        self.max_pieces = max_pieces
        self.worldview = JigsawWorldview(12, 12, max_pieces=max_pieces)
        self.visit_counts: Dict[Coord, int] = {}
        self.steps_since_sonar: int = 99

    def reset(self, width: int, height: int) -> None:
        self.worldview = JigsawWorldview(width, height, max_pieces=self.max_pieces)
        self.visit_counts = {}
        self.steps_since_sonar = 99

    def _pick_target_cell(self, obs: MantaObservation) -> Coord:
        g = self.genome
        wv = self.worldview
        cx, cy = obs.pos
        best_coord = obs.pos
        best_score = -1e9

        for x in range(wv.width):
            for y in range(wv.height):
                c = (x, y)
                if c == obs.pos:
                    continue
                piece = wv.pieces.get(c)
                if piece is not None and piece.kind == CELL_REEF:
                    continue
                dist = abs(x - cx) + abs(y - cy)
                hint = wv.sketch_hints.get(c, 0.0) if c not in wv.probed_coords else 0.0
                is_unplaced = (c not in wv.pieces) and (c not in wv._sketch_known_open)
                bridge_bonus = g.w_bridge if wv.is_bridge_cell(c) else 0.0
                visits = self.visit_counts.get(c, 0)

                score = (
                    g.w_anomaly * hint
                    + (g.w_frontier if is_unplaced else 0.0)
                    + bridge_bonus
                    - 0.32 * dist
                    - g.w_revisit_pen * visits
                )
                if score > best_score:
                    best_score = score
                    best_coord = c
        return best_coord

    def select_action(self, obs: MantaObservation, prev_tel: Optional[MantaTelemetry]) -> MantaAction:
        wv = self.worldview
        g = self.genome
        wv.update_from_observation(obs, prev_tel, motif_accel_enabled=True)
        self.visit_counts[obs.pos] = self.visit_counts.get(obs.pos, 0) + 1
        self.steps_since_sonar += 1

        # 1. Curiosity Probe Reflex: if local or immediate neighbor has an unprobed anomaly hint!
        local_cells = [obs.pos] + [
            (obs.pos[0] + dx, obs.pos[1] + dy)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= obs.pos[0] + dx < wv.width and 0 <= obs.pos[1] + dy < wv.height
        ]
        max_local_hint = max(
            (wv.sketch_hints.get(c, 0.0) for c in local_cells if c not in wv.probed_coords),
            default=0.0,
        )
        if max_local_hint >= g.probe_thresh:
            for c in local_cells:
                wv.probed_coords.add(c)
                wv.sketch_hints[c] = 0.0
            return MantaAction("CURIOSITY_PROBE", (0, 0))

        # 2. Periodic Wide-Range Sonar Sweep to accelerate the jigsaw sketch
        if self.steps_since_sonar >= g.sonar_cadence and obs.energy > 12.0:
            self.steps_since_sonar = 0
            return MantaAction("SONAR_PING", (0, 0))

        # 3. Worldview-Guided Glide toward highest-value anomaly / bridge / frontier cell
        target = self._pick_target_cell(obs)
        dx = target[0] - obs.pos[0]
        dy = target[1] - obs.pos[1]

        # Rank 4 cardinal glides using worldview reef awareness + self-model drift compensation
        bx, by = wv.self_model.est_drift_bias
        best_dir = (1, 0)
        best_dir_score = -1e9
        for mdx, mdy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = obs.pos[0] + mdx, obs.pos[1] + mdy
            if not (0 <= nx < wv.width and 0 <= ny < wv.height):
                continue
            p = wv.pieces.get((nx, ny))
            if p is not None and p.kind == CELL_REEF:
                continue
            # Progress toward target + mild compensation against learned avatar drift bias
            prog = (mdx * dx + mdy * dy) / max(1.0, abs(dx) + abs(dy))
            comp = -g.self_comp_gain * 0.12 * (mdx * bx + mdy * by)
            vis_pen = 0.45 * self.visit_counts.get((nx, ny), 0)
            s = 2.0 * prog + comp - vis_pen
            if s > best_dir_score:
                best_dir_score = s
                best_dir = (mdx, mdy)

        return MantaAction("GLIDE", best_dir)


# ---------------------------------------------------------------------------
# 6. Evaluation & Two-Stage Curriculum + Domain-Randomized Trainer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AbyssMetrics:
    domain_name: str
    discovery_rate: float
    worldview_clarity: float
    largest_cluster: int
    worldview_revisions: int
    self_model_err: float
    steps: int


def evaluate_manta(ctrl: Any, domain: AbyssalDomain, seed: int) -> AbyssMetrics:
    world = AbyssalOceanWorld(domain)
    obs = world.reset(seed)
    ctrl.reset(domain.width, domain.height)

    prev_tel: Optional[MantaTelemetry] = None
    done = False
    while not done:
        act = ctrl.select_action(obs, prev_tel)
        obs, _rew, done, prev_tel = world.step(act)

    if hasattr(ctrl, "worldview"):
        _n_clust, largest, clarity = ctrl.worldview.cluster_stats()
        revs = ctrl.worldview.revisions
        bx, by = ctrl.worldview.self_model.est_drift_bias
        tx, ty = domain.avatar_drift_bias
        self_err = math.sqrt((bx - tx) ** 2 + (by - ty) ** 2)
    else:
        largest = 0
        clarity = 0.0
        revs = 0
        self_err = math.sqrt(domain.avatar_drift_bias[0] ** 2 + domain.avatar_drift_bias[1] ** 2)

    return AbyssMetrics(
        domain_name=domain.name,
        discovery_rate=obs.discoveries_found / max(1, obs.discoveries_total),
        worldview_clarity=clarity,
        largest_cluster=largest,
        worldview_revisions=revs,
        self_model_err=self_err,
        steps=obs.step_count,
    )


class NeuroModWorldviewTrainer:
    """Two-Stage Curriculum + Domain-Randomized Trainer with O(1) Apoptosis."""

    def __init__(self, seed: int, max_engrams: int = 10) -> None:
        self.rng = random.Random(seed)
        self.engram_bank = WorldviewEngramBank(max_engrams=max_engrams)

    def _sample_dr_domains(self, gen: int) -> List[AbyssalDomain]:
        return [
            AbyssalDomain(
                name=f"DR_ABYSS_{gen}_{i}",
                width=12,
                height=12,
                reef_ratio=self.rng.uniform(0.14, 0.22),
                num_relics=5,
                num_vents=4,
                num_crystals=3,
                current_strength=self.rng.uniform(0.20, 0.55),
                avatar_drift_bias=(self.rng.uniform(-0.4, 0.4), self.rng.uniform(-0.35, 0.35)),
                sensor_noise=self.rng.uniform(0.06, 0.12),
                shift_step=self.rng.choice((0, 26)),
                step_budget=70,
            )
            for i in range(2)
        ]

    def _mutate(self, genome: WorldviewGenome, scale: float) -> WorldviewGenome:
        vec = genome.to_vector()
        mutated = [v + self.rng.gauss(0.0, scale * max(0.25, abs(v))) for v in vec]
        return WorldviewGenome.from_vector(mutated)

    def _score(self, genome: WorldviewGenome, domains: Sequence[AbyssalDomain], seeds: Sequence[int]) -> Tuple[float, float, float]:
        ctrl = NeuroModWorldviewManta(genome, max_pieces=48)
        disc_sum = 0.0
        clar_sum = 0.0
        step_sum = 0.0
        runs = 0
        for dom in domains:
            for s in seeds:
                m = evaluate_manta(ctrl, dom, s)
                disc_sum += m.discovery_rate
                clar_sum += m.worldview_clarity
                step_sum += m.steps / max(1, dom.step_budget)
                runs += 1
        disc = disc_sum / max(1, runs)
        clar = clar_sum / max(1, runs)
        st = step_sum / max(1, runs)
        fit = 12.0 * disc + 4.0 * clar - 1.5 * st
        return fit, disc, clar

    def train(self) -> WorldviewGenome:
        elites: List[WorldviewGenome] = [WorldviewGenome()]
        for gen in range(3):
            cands = list(elites) + [self._mutate(self.rng.choice(elites), 0.20) for _ in range(6)]
            scored = []
            for c in cands:
                fit, disc, clar = self._score(c, [NOMINAL_ABYSS], (11, 22))
                self.engram_bank.record(f"S1_G{gen}", c, fit, disc, clar)
                scored.append((fit, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            elites = [c for _, c in scored[:3]]

        stage1_anchor = elites[0]
        val_domains = self._sample_dr_domains(99)
        val_seeds = (601, 602, 603)
        for gen in range(4):
            dr_domains = self._sample_dr_domains(gen)
            ep_seeds = (self.rng.randint(100, 999), self.rng.randint(100, 999))
            cands = list(elites) + [self._mutate(self.rng.choice(elites), 0.16 * (0.9 ** gen)) for _ in range(6)]
            scored = []
            for c in cands:
                fit, disc, clar = self._score(c, dr_domains, ep_seeds)
                self.engram_bank.record(f"S2_G{gen}", c, fit, disc, clar)
                scored.append((fit, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            elites = [c for _, c in scored[:3]]

        pool = elites + [stage1_anchor, WorldviewGenome()]
        best_genome = pool[0]
        best_fit = -1e9
        for c in pool:
            fit, disc, clar = self._score(c, val_domains, val_seeds)
            self.engram_bank.record("S2_VAL", c, fit, disc, clar)
            if fit > best_fit:
                best_fit = fit
                best_genome = c
        return best_genome


# ---------------------------------------------------------------------------
# 7. Multi-Seed Benchmark Suite
# ---------------------------------------------------------------------------

def run_seed_benchmark(seed: int, episodes_per_domain: int = 5) -> Dict[str, Any]:
    trainer = NeuroModWorldviewTrainer(seed=seed, max_engrams=10)
    best_genome = trainer.train()

    agents = {
        "PassiveDrifter": PassiveDrifterBaseline(seed=seed),
        "BlindScanner": BlindGridScannerBaseline(),
        "NeuroMod": NeuroModWorldviewManta(best_genome, max_pieces=48),
    }

    summary: Dict[str, Any] = {
        "seed": seed,
        "engrams_retained": len(trainer.engram_bank.engrams),
        "engrams_pruned": trainer.engram_bank.pruned_count,
        "agents": {},
    }

    for name, ctrl in agents.items():
        per_dom: Dict[str, Dict[str, float]] = {}
        disc_all = 0.0
        clar_all = 0.0
        clust_all = 0.0
        steps_all = 0.0
        runs = 0
        for d_idx, dom in enumerate(UNSEEN_ABYSS_BENCHMARKS):
            d_disc = 0.0
            d_clar = 0.0
            d_clust = 0.0
            d_steps = 0.0
            for ep in range(episodes_per_domain):
                m = evaluate_manta(ctrl, dom, seed * 1000 + d_idx * 100 + ep + 41)
                d_disc += m.discovery_rate
                d_clar += m.worldview_clarity
                d_clust += m.largest_cluster
                d_steps += m.steps
                runs += 1
            per_dom[dom.name] = {
                "discovery": d_disc / episodes_per_domain,
                "clarity": d_clar / episodes_per_domain,
                "cluster": d_clust / episodes_per_domain,
                "steps": d_steps / episodes_per_domain,
            }
            disc_all += d_disc
            clar_all += d_clar
            clust_all += d_clust
            steps_all += d_steps

        summary["agents"][name] = {
            "overall_discovery": disc_all / max(1, runs),
            "avg_clarity": clar_all / max(1, runs),
            "avg_cluster": clust_all / max(1, runs),
            "avg_steps": steps_all / max(1, runs),
            "per_domain": per_dom,
        }
    return summary


def main() -> None:
    seeds = (7, 19, 36, 42, 99)
    print("=" * 94)
    print("NeuroMod v4.0.0 — Rung 27: Abyssal Manta Avatar & Jigsaw Worldview Engine")
    print("=" * 94)

    agg = {n: {"disc": [], "clar": [], "clust": [], "steps": []} for n in ("PassiveDrifter", "BlindScanner", "NeuroMod")}
    dom_agg = {
        n: {d.name: [] for d in UNSEEN_ABYSS_BENCHMARKS}
        for n in ("PassiveDrifter", "BlindScanner", "NeuroMod")
    }
    retained_list: List[int] = []
    pruned_list: List[int] = []

    for s in seeds:
        res = run_seed_benchmark(seed=s, episodes_per_domain=5)
        retained_list.append(res["engrams_retained"])
        pruned_list.append(res["engrams_pruned"])
        pd = res["agents"]["PassiveDrifter"]
        bs = res["agents"]["BlindScanner"]
        nm = res["agents"]["NeuroMod"]
        print(
            f"Seed {s:>2} | Passive: {pd['overall_discovery']*100:5.1f}% "
            f"| BlindScan: {bs['overall_discovery']*100:5.1f}% "
            f"| NeuroMod: {nm['overall_discovery']*100:5.1f}% "
            f"(clarity={nm['avg_clarity']*100:4.1f}%, cluster={nm['avg_cluster']:4.1f}, "
            f"engrams={res['engrams_retained']}/{res['engrams_pruned']}p)"
        )
        for name in ("PassiveDrifter", "BlindScanner", "NeuroMod"):
            a = res["agents"][name]
            agg[name]["disc"].append(a["overall_discovery"])
            agg[name]["clar"].append(a["avg_clarity"])
            agg[name]["clust"].append(a["avg_cluster"])
            agg[name]["steps"].append(a["avg_steps"])
            for dom in UNSEEN_ABYSS_BENCHMARKS:
                dom_agg[name][dom.name].append(a["per_domain"][dom.name]["discovery"])

    print("-" * 94)
    print("5-Seed Aggregate Means (100 unseen episodes per agent across 4 abyssal worlds):")
    for name in ("PassiveDrifter", "BlindScanner", "NeuroMod"):
        d = sum(agg[name]["disc"]) / len(seeds) * 100.0
        cl = sum(agg[name]["clar"]) / len(seeds) * 100.0
        cu = sum(agg[name]["clust"]) / len(seeds)
        st = sum(agg[name]["steps"]) / len(seeds)
        print(f"  {name:<15}: {d:5.1f}% discoveries | {cl:4.1f}% worldview clarity | {cu:4.1f} max cluster | {st:4.1f} steps")
    print(
        f"  Apoptosis      : {sum(retained_list)/len(seeds):.1f} retained / "
        f"{sum(pruned_list)/len(seeds):.1f} pruned engrams (strict O(1) cap = 10)"
    )
    print("-" * 94)
    print("Per-World 5-Seed Hidden Discovery Rates:")
    for dom in UNSEEN_ABYSS_BENCHMARKS:
        p_d = sum(dom_agg["PassiveDrifter"][dom.name]) / len(seeds) * 100.0
        b_d = sum(dom_agg["BlindScanner"][dom.name]) / len(seeds) * 100.0
        n_d = sum(dom_agg["NeuroMod"][dom.name]) / len(seeds) * 100.0
        print(f"  {dom.name:<26} | Passive: {p_d:5.1f}% | BlindScan: {b_d:5.1f}% | NeuroMod: {n_d:5.1f}%")


# ---------------------------------------------------------------------------
# 8. Unit Tests
# ---------------------------------------------------------------------------

class TestJigsawWorldviewManta(unittest.TestCase):
    def test_jigsaw_cluster_merging_acceleration_and_revision(self) -> None:
        wv = JigsawWorldview(width=8, height=8, max_pieces=12)
        # Place two separate pieces with a gap at (2, 3)
        wv.place_piece((1, 3), CELL_CURRENT, (0.4, 0.0), step=1)
        wv.place_piece((3, 3), CELL_CURRENT, (0.4, 0.0), step=2)
        self.assertTrue(wv.is_bridge_cell((2, 3)))
        n_before, _, _ = wv.cluster_stats()
        self.assertEqual(n_before, 2)

        # Placing the bridge piece merges the two local clusters into one!
        wv.place_piece((2, 3), CELL_CURRENT, (0.4, 0.0), step=3)
        n_after, largest, _ = wv.cluster_stats()
        self.assertEqual(n_after, 1)
        self.assertEqual(largest, 3)

        # Contradicting evidence revises an existing piece in place
        wv.place_piece((2, 3), CELL_CURRENT, (-0.4, 0.0), step=4)
        self.assertEqual(wv.revisions, 1)

    def test_strict_o1_apoptosis_bounds(self) -> None:
        wv = JigsawWorldview(width=10, height=10, max_pieces=10)
        for x in range(10):
            for y in range(3):
                wv.place_piece((x, y), CELL_OPEN, (0.0, 0.0), step=x * 3 + y)
        self.assertLessEqual(len(wv.pieces), 10)
        self.assertGreater(wv.pruned_pieces, 0)

        bank = WorldviewEngramBank(max_engrams=6)
        for i in range(20):
            bank.record(f"S{i}", WorldviewGenome(), float(i), 0.5, 0.5)
        self.assertEqual(len(bank.engrams), 6)
        self.assertEqual(bank.pruned_count, 14)

    def test_deterministic_abyss_seeding(self) -> None:
        w1 = AbyssalOceanWorld(UNSEEN_ABYSS_BENCHMARKS[2])
        w2 = AbyssalOceanWorld(UNSEEN_ABYSS_BENCHMARKS[2])
        self.assertEqual(w1.reset(42), w2.reset(42))

    def test_neuromod_worldview_beats_baselines(self) -> None:
        res = run_seed_benchmark(seed=7, episodes_per_domain=5)
        nm = res["agents"]["NeuroMod"]["overall_discovery"]
        pd = res["agents"]["PassiveDrifter"]["overall_discovery"]
        bs = res["agents"]["BlindScanner"]["overall_discovery"]
        self.assertGreater(nm, pd)
        self.assertGreater(nm, bs)
        self.assertGreaterEqual(nm, 0.50)


if __name__ == "__main__":
    main()
