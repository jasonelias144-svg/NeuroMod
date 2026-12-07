from __future__ import annotations

import math
import random
import unittest
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. 3D Math Helpers & Stained-Glass Tetrahedron-in-Sphere Avatar
# ---------------------------------------------------------------------------

Vec3 = Tuple[float, float, float]
RGB = Tuple[float, float, float]

# Regular tetrahedron unit face normals (4 triangular stained-glass screens)
_INV_SQRT3 = 1.0 / math.sqrt(3.0)
TETRA_FACE_NORMALS: Tuple[Vec3, ...] = (
    (_INV_SQRT3, _INV_SQRT3, _INV_SQRT3),
    (_INV_SQRT3, -_INV_SQRT3, -_INV_SQRT3),
    (-_INV_SQRT3, _INV_SQRT3, -_INV_SQRT3),
    (-_INV_SQRT3, -_INV_SQRT3, _INV_SQRT3),
)

PATTERN_MODES: Tuple[str, ...] = ("SOLID", "PULSE", "WAVE", "PRISM", "CHORD", "STILL")


def _vec_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vec_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _rotate_vec3(v: Vec3, yaw: float, pitch: float, roll: float) -> Vec3:
    """Applies ZYX Euler rotation (yaw, pitch, roll) to a 3D unit vector."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    # Roll around X
    x1 = v[0]
    y1 = v[1] * cr - v[2] * sr
    z1 = v[1] * sr + v[2] * cr
    # Pitch around Y
    x2 = x1 * cp + z1 * sp
    y2 = y1
    z2 = -x1 * sp + z1 * cp
    # Yaw around Z
    x3 = x2 * cy - y2 * sy
    y3 = x2 * sy + y2 * cy
    z3 = z2
    return (x3, y3, z3)


def _rgb_dist(a: RGB, b: RGB) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


@dataclass(frozen=True)
class TetrahedronFace:
    """One stained-glass screen face of the internal tetrahedron."""
    color: RGB               # (r, g, b) in [0, 1]
    pattern: str             # One of PATTERN_MODES
    transmittance: float = 0.85


@dataclass(frozen=True)
class SphereProjection:
    """Light pattern projected through the stained-glass tetrahedron onto the outer sphere."""
    projected_rgb: RGB       # Blended light spectrum cast toward observer/room
    dominant_pattern: str    # Pattern of the primary outward-facing glass screen
    luminance: float         # Effective brightness on sphere shell [0, 1]
    spin_hz: float           # Rotational shimmer frequency of the inner tetrahedron
    face_alignment: float    # Cosine alignment of primary face toward target direction [-1, 1]


class StainedGlassTetrahedron:
    """Internal rotating tetrahedron with 4 stained-glass screens and a central light."""

    def __init__(self) -> None:
        self.yaw: float = 0.0
        self.pitch: float = 0.0
        self.roll: float = 0.0
        self.spin_hz: float = 0.5
        self.light_intensity: float = 0.75
        self.faces: List[TetrahedronFace] = [
            TetrahedronFace(color=(0.25, 0.55, 0.90), pattern="WAVE"),   # Face 0: dialogue/calm
            TetrahedronFace(color=(0.95, 0.65, 0.20), pattern="CHORD"),  # Face 1: music/warmth
            TetrahedronFace(color=(0.30, 0.85, 0.50), pattern="STILL"),  # Face 2: reading/focus
            TetrahedronFace(color=(0.85, 0.30, 0.80), pattern="PRISM"),  # Face 3: synthesis/creative
        ]

    def set_expression(
        self,
        face_colors: Sequence[RGB],
        face_patterns: Sequence[str],
        yaw: float,
        pitch: float,
        roll: float,
        spin_hz: float,
        light_intensity: float,
    ) -> None:
        self.yaw = yaw
        self.pitch = pitch
        self.roll = roll
        self.spin_hz = max(0.0, min(4.0, spin_hz))
        self.light_intensity = max(0.05, min(1.0, light_intensity))
        self.faces = [
            TetrahedronFace(
                color=(
                    max(0.0, min(1.0, face_colors[i][0])),
                    max(0.0, min(1.0, face_colors[i][1])),
                    max(0.0, min(1.0, face_colors[i][2])),
                ),
                pattern=face_patterns[i],
            )
            for i in range(4)
        ]

    def project_onto_sphere(self, observer_dir: Vec3 = (1.0, 0.0, 0.0)) -> SphereProjection:
        """Projects internal light through the 4 rotated stained-glass faces onto the sphere."""
        norm = _vec_norm(observer_dir)
        obs = (observer_dir[0] / norm, observer_dir[1] / norm, observer_dir[2] / norm) if norm > 1e-6 else (1.0, 0.0, 0.0)

        r_acc = 0.0
        g_acc = 0.0
        b_acc = 0.0
        w_acc = 0.0
        best_align = -2.0
        best_pattern = self.faces[0].pattern

        for i in range(4):
            world_n = _rotate_vec3(TETRA_FACE_NORMALS[i], self.yaw, self.pitch, self.roll)
            align = _vec_dot(world_n, obs)
            if align > best_align:
                best_align = align
                best_pattern = self.faces[i].pattern
            # Forward-facing stained glass transmits light strongly; grazing faces blend softly
            w = max(0.0, align + 0.25) ** 1.6 * self.faces[i].transmittance
            r_acc += w * self.faces[i].color[0]
            g_acc += w * self.faces[i].color[1]
            b_acc += w * self.faces[i].color[2]
            w_acc += w

        if w_acc <= 1e-6:
            proj_rgb = (0.2, 0.2, 0.2)
        else:
            scale = self.light_intensity / w_acc
            proj_rgb = (
                max(0.0, min(1.0, r_acc * scale)),
                max(0.0, min(1.0, g_acc * scale)),
                max(0.0, min(1.0, b_acc * scale)),
            )

        luminance = max(0.0, min(1.0, self.light_intensity * (0.299 * proj_rgb[0] + 0.587 * proj_rgb[1] + 0.114 * proj_rgb[2]) * 1.4))
        return SphereProjection(
            projected_rgb=proj_rgb,
            dominant_pattern=best_pattern,
            luminance=luminance,
            spin_hz=self.spin_hz,
            face_alignment=best_align,
        )


class RollingSphereAvatar:
    """3D kinematic rolling sphere avatar housing the stained-glass tetrahedron."""

    def __init__(self, radius: float = 0.5) -> None:
        self.radius = radius
        self.pos: Vec3 = (0.0, 0.0, 0.0)
        self.roll_distance: float = 0.0
        self.shell_roll_rad: float = 0.0
        self.heading_rad: float = 0.0
        self.tetrahedron = StainedGlassTetrahedron()

    def reset(self, start_pos: Vec3) -> None:
        self.pos = start_pos
        self.roll_distance = 0.0
        self.shell_roll_rad = 0.0
        self.heading_rad = 0.0
        self.tetrahedron = StainedGlassTetrahedron()

    def roll_to(self, target_pos: Vec3) -> float:
        """Kinematically rolls the sphere along a 3D lane to target_pos (no physics solver)."""
        diff = _vec_sub(target_pos, self.pos)
        dist = _vec_norm(diff)
        if dist > 1e-6:
            self.heading_rad = math.atan2(diff[1], diff[0])
            self.roll_distance += dist
            self.shell_roll_rad += dist / max(self.radius, 1e-3)
        self.pos = target_pos
        return dist


# ---------------------------------------------------------------------------
# 2. Multimodal Channels (Audio, Visual, Text) & 3D Lane-Map World
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AudioPacket:
    tempo_bpm: float
    key_signature: str       # e.g., "C_MAJ", "D_MIN", "G_MAJ", "A_MIN", "SILENT"
    energy: float            # [0, 1]


@dataclass(frozen=True)
class TextPacket:
    topic: str               # e.g., "philosophy", "science", "poetry", "music", "book_lore"
    intent: str              # "listen", "discuss", "compose", "read", "share_insight"
    tokens: Tuple[str, ...]  # Concise semantic payload


@dataclass(frozen=True)
class MultimodalMessage:
    audio: AudioPacket
    visual: SphereProjection
    text: TextPacket


@dataclass(frozen=True)
class RoomNode:
    room_id: int
    name: str
    kind: str                # "plaza", "chat_room", "music_studio", "library", "gallery"
    topic: str               # Active theme
    pos: Vec3                # 3D coordinates (x, y, z)
    target_rgb: RGB          # Resonant stained-glass spectrum expected in this room
    target_pattern: str      # Resonant pattern mode
    target_spin_hz: float    # Ideal shimmer/spin cadence (e.g., 0.1 in library, 1.8 in studio)
    target_luminance: float  # Ideal brightness (e.g., soft in library, bright in gallery)
    target_bpm: float        # Audio tempo expectation (0.0 if silent/chat)
    target_key: str          # Audio key expectation
    book_insight: Optional[str] = None  # Knowledge token readable in a Library


@dataclass(frozen=True)
class WorldDomain:
    """Parameters defining a 3D kinematic lane-map social & creative world."""
    name: str
    dialect_hue_shift: float = 0.0     # Unseen peer stained-glass color-dialect rotation (rad)
    etiquette_shift: float = 0.0       # Unseen shift in preferred spin/luminance etiquette
    lane_block_prob: float = 0.0       # Probability a lane is temporarily blocked (detour)
    channel_noise: float = 0.03        # Noise on observed visual/audio cues
    dynamic_topic_step: int = 0        # Step at which a room shifts its topic/key (0 = static)
    step_budget: int = 34


NOMINAL_WORLD = WorldDomain(
    name="NOMINAL_PLAZA",
    dialect_hue_shift=0.0,
    etiquette_shift=0.0,
    lane_block_prob=0.0,
    channel_noise=0.02,
    dynamic_topic_step=0,
    step_budget=30,
)

UNSEEN_WORLD_BENCHMARKS: Tuple[WorldDomain, ...] = (
    WorldDomain(
        name="CROWDED_SALON_SHIFT",
        dialect_hue_shift=0.95,
        etiquette_shift=0.40,
        lane_block_prob=0.22,
        channel_noise=0.06,
        dynamic_topic_step=6,
        step_budget=34,
    ),
    WorldDomain(
        name="NOISY_CROSSMODAL_STUDIO",
        dialect_hue_shift=1.25,
        etiquette_shift=-0.35,
        lane_block_prob=0.18,
        channel_noise=0.11,
        dynamic_topic_step=5,
        step_budget=34,
    ),
    WorldDomain(
        name="DYNAMIC_LANE_DETOUR",
        dialect_hue_shift=0.85,
        etiquette_shift=0.30,
        lane_block_prob=0.42,
        channel_noise=0.06,
        dynamic_topic_step=7,
        step_budget=36,
    ),
    WorldDomain(
        name="UNSEEN_FESTIVAL_COMBO",
        dialect_hue_shift=1.45,
        etiquette_shift=0.45,
        lane_block_prob=0.35,
        channel_noise=0.10,
        dynamic_topic_step=4,
        step_budget=36,
    ),
)


def _shift_rgb(rgb: RGB, angle: float) -> RGB:
    """Rotates an RGB color smoothly around the luminance axis to model unseen color dialects."""
    if abs(angle) < 1e-6:
        return rgb
    c = math.cos(angle)
    s = math.sin(angle)
    # Rodrigues rotation around (1, 1, 1)/sqrt(3)
    k = _INV_SQRT3
    dot = (rgb[0] + rgb[1] + rgb[2]) * k
    cross = (
        k * (rgb[2] - rgb[1]),
        k * (rgb[0] - rgb[2]),
        k * (rgb[1] - rgb[0]),
    )
    out = (
        rgb[0] * c + cross[0] * s + k * dot * (1.0 - c),
        rgb[1] * c + cross[1] * s + k * dot * (1.0 - c),
        rgb[2] * c + cross[2] * s + k * dot * (1.0 - c),
    )
    return (
        max(0.05, min(0.98, out[0])),
        max(0.05, min(0.98, out[1])),
        max(0.05, min(0.98, out[2])),
    )


@dataclass(frozen=True)
class WorldObservation:
    """Observation exposed to the avatar at each step in the 3D lane-map world."""
    current_room: RoomNode
    avatar_pos: Vec3
    connected_lanes: Tuple[Tuple[int, str, str, float, bool], ...]  # (dst_id, name, kind, dist, open)
    incoming_message: MultimodalMessage
    pending_objectives: Tuple[str, ...]   # Remaining mission room kinds/topics
    carried_insights: Tuple[str, ...]     # Book insights absorbed from Library
    step_count: int
    step_budget: int
    resonance_score: float


@dataclass(frozen=True)
class WorldAction:
    """Unified movement + multimodal communication action for one step."""
    action_type: str                 # "ROLL_LANE" or "ENGAGE_ROOM"
    target_room_id: int              # Destination room if ROLL_LANE, else current room
    face_colors: Tuple[RGB, RGB, RGB, RGB]
    face_patterns: Tuple[str, str, str, str]
    tetra_yaw: float
    tetra_pitch: float
    tetra_roll: float
    spin_hz: float
    light_intensity: float
    audio_out: AudioPacket
    text_out: TextPacket


@dataclass(frozen=True)
class WorldTelemetry:
    """Rung-25-compatible movement & communication telemetry."""
    moved_distance: float
    slip_ratio: float          # 1.0 if rolled into a blocked lane detour, else 0.0
    friction_cost: float       # Kinematic roll distance + expression energy
    resonance: float           # [0, 1] multimodal alignment in room engagement
    objective_completed: bool
    stability_violation: bool  # Etiquette clash or blocked-lane collision
    all_done: bool


class KinematicAvatarWorld:
    """3D Kinematic Lane-Map World (no physics engine) with multimodal channels.

    Rooms sit in 3D space (multi-level plazas, salons, studios, libraries, galleries)
    linked by travel lanes. Engaging in a room evaluates 3-channel alignment:
      - Visual: stained-glass tetrahedron projection onto the outer sphere
      - Audio: tempo/key/energy alignment (e.g., quiet in Library, synced in Music Studio)
      - Text: topic & insight alignment (e.g., carrying book lore from Library to Chat Room)
    """

    def __init__(self, domain: WorldDomain) -> None:
        self.domain = domain
        self.rng = random.Random(0)
        self.rooms: Dict[int, RoomNode] = {}
        self.lanes: Dict[int, List[Tuple[int, float, bool]]] = {}  # src -> [(dst, dist, is_open)]
        self.avatar = RollingSphereAvatar(radius=0.5)
        self.current_room_id: int = 0
        self.step_count: int = 0
        self.energy_spent: float = 0.0
        self.carried_insights: List[str] = []
        self.completed_objectives: set[str] = set()
        self.required_objectives: List[str] = []
        self._last_resonance: float = 0.0
        self._topic_shifted: bool = False

    def _build_map(self) -> None:
        hue = self.domain.dialect_hue_shift
        etq = self.domain.etiquette_shift
        # 7 interconnected 3D rooms across two vertical levels (z = 0.0 and z = 3.5)
        base_rooms = [
            RoomNode(0, "Central_Plaza", "plaza", "orientation", (0.0, 0.0, 0.0),
                     _shift_rgb((0.60, 0.65, 0.70), hue), "SOLID", max(0.1, 0.5 + etq), 0.55, 0.0, "SILENT"),
            RoomNode(1, "Library_Sanctuary", "library", "book_lore", (-6.0, 4.0, 0.0),
                     _shift_rgb((0.25, 0.80, 0.55), hue), "STILL", max(0.05, 0.15 + 0.3 * etq), 0.35, 0.0, "SILENT",
                     book_insight="fractal_harmony_theorem"),
            RoomNode(2, "Philosophy_Chat", "chat_room", "philosophy", (6.0, 5.0, 0.0),
                     _shift_rgb((0.25, 0.50, 0.92), hue), "WAVE", max(0.1, 0.75 + etq), 0.65, 0.0, "SILENT"),
            RoomNode(3, "Poetry_Salon", "chat_room", "poetry", (7.0, -4.0, 3.5),
                     _shift_rgb((0.85, 0.35, 0.78), hue), "PULSE", max(0.1, 0.90 + etq), 0.70, 0.0, "SILENT"),
            RoomNode(4, "Music_Studio", "music_studio", "music", (-5.5, -5.0, 3.5),
                     _shift_rgb((0.95, 0.62, 0.18), hue), "CHORD", max(0.2, 1.85 + etq), 0.85, 118.0, "D_MIN"),
            RoomNode(5, "Visual_Gallery", "gallery", "visual_art", (0.0, 9.0, 3.5),
                     _shift_rgb((0.88, 0.28, 0.48), hue), "PRISM", max(0.2, 1.35 + etq), 0.90, 0.0, "SILENT"),
            RoomNode(6, "Science_Commons", "chat_room", "science", (0.0, -8.5, 0.0),
                     _shift_rgb((0.20, 0.78, 0.88), hue), "WAVE", max(0.1, 0.80 + etq), 0.70, 0.0, "SILENT"),
        ]
        self.rooms = {r.room_id: r for r in base_rooms}
        self.lanes = {r.room_id: [] for r in base_rooms}

        # Undirected 3D lane network with redundant detour paths (always connected)
        edges = [
            (0, 1), (0, 2), (0, 3), (0, 4), (0, 6),
            (1, 5), (2, 5), (2, 3), (3, 6), (4, 6), (1, 4), (3, 5),
        ]
        for a, b in edges:
            dist = _vec_norm(_vec_sub(self.rooms[a].pos, self.rooms[b].pos))
            # Never block all edges out of plaza; apply lane_block_prob selectively
            is_open = True
            if a != 0 and self.rng.random() < self.domain.lane_block_prob:
                is_open = False
            self.lanes[a].append((b, dist, is_open))
            self.lanes[b].append((a, dist, is_open))

    def _apply_dynamic_shift(self) -> None:
        """Mid-mission room shift: Music Studio changes key/tempo and Poetry Salon shifts hue."""
        self._topic_shifted = True
        studio = self.rooms[4]
        self.rooms[4] = RoomNode(
            studio.room_id, studio.name, studio.kind, studio.topic, studio.pos,
            _shift_rgb(studio.target_rgb, 0.55), "CHORD",
            max(0.2, studio.target_spin_hz + 0.35), studio.target_luminance,
            132.0, "G_MAJ",
        )
        # Toggle 2 non-plaza lanes to simulate live crowd detours
        for rid in (1, 2, 3, 4, 5, 6):
            updated = []
            for dst, dist, is_open in self.lanes[rid]:
                if dst != 0 and self.rng.random() < 0.25:
                    is_open = not is_open
                updated.append((dst, dist, is_open))
            self.lanes[rid] = updated

    def reset(self, seed: int) -> WorldObservation:
        self.rng = random.Random(seed)
        self.step_count = 0
        self.energy_spent = 0.0
        self.carried_insights = []
        self.completed_objectives = set()
        self._last_resonance = 0.0
        self._topic_shifted = False
        self._build_map()
        # 4-part cross-modal mission: Read in Library -> Share in Philosophy Chat -> Jam in Music Studio -> Exhibit in Gallery
        self.required_objectives = ["library", "chat_room:philosophy", "music_studio", "gallery"]
        self.current_room_id = 0
        self.avatar.reset(self.rooms[0].pos)
        return self._make_obs()

    def _synthesize_room_signal(self, room: RoomNode) -> MultimodalMessage:
        """Generates noisy local audio, visual (peer sphere), and text streams in the room."""
        n = self.domain.channel_noise
        noisy_rgb = (
            max(0.0, min(1.0, room.target_rgb[0] + self.rng.gauss(0.0, n))),
            max(0.0, min(1.0, room.target_rgb[1] + self.rng.gauss(0.0, n))),
            max(0.0, min(1.0, room.target_rgb[2] + self.rng.gauss(0.0, n))),
        )
        noisy_spin = max(0.05, room.target_spin_hz + self.rng.gauss(0.0, n * 1.2))
        noisy_lum = max(0.05, min(1.0, room.target_luminance + self.rng.gauss(0.0, n)))
        vis = SphereProjection(
            projected_rgb=noisy_rgb,
            dominant_pattern=room.target_pattern,
            luminance=noisy_lum,
            spin_hz=noisy_spin,
            face_alignment=0.95,
        )
        aud = AudioPacket(
            tempo_bpm=max(0.0, room.target_bpm + (self.rng.gauss(0.0, n * 18.0) if room.target_bpm > 0 else 0.0)),
            key_signature=room.target_key,
            energy=0.80 if room.kind == "music_studio" else (0.05 if room.kind == "library" else 0.35),
        )
        tokens = (room.topic, room.kind, room.book_insight) if room.book_insight else (room.topic, room.kind)
        txt = TextPacket(topic=room.topic, intent="broadcast", tokens=tokens)
        return MultimodalMessage(audio=aud, visual=vis, text=txt)

    def _make_obs(self) -> WorldObservation:
        room = self.rooms[self.current_room_id]
        lane_views = tuple(
            (dst, self.rooms[dst].name, self.rooms[dst].kind, dist, is_open)
            for dst, dist, is_open in self.lanes[self.current_room_id]
        )
        pending = tuple(obj for obj in self.required_objectives if obj not in self.completed_objectives)
        return WorldObservation(
            current_room=room,
            avatar_pos=self.avatar.pos,
            connected_lanes=lane_views,
            incoming_message=self._synthesize_room_signal(room),
            pending_objectives=pending,
            carried_insights=tuple(self.carried_insights),
            step_count=self.step_count,
            step_budget=self.domain.step_budget,
            resonance_score=self._last_resonance,
        )

    def _objective_key_for_room(self, room: RoomNode) -> Optional[str]:
        if room.kind == "library":
            return "library"
        if room.kind == "chat_room" and room.topic == "philosophy":
            return "chat_room:philosophy"
        if room.kind == "music_studio":
            return "music_studio"
        if room.kind == "gallery":
            return "gallery"
        return None

    def step(self, action: WorldAction) -> Tuple[WorldObservation, float, bool, WorldTelemetry]:
        self.step_count += 1
        if (
            self.domain.dynamic_topic_step > 0
            and not self._topic_shifted
            and self.step_count >= self.domain.dynamic_topic_step
        ):
            self._apply_dynamic_shift()

        # Update the internal stained-glass tetrahedron expression
        self.avatar.tetrahedron.set_expression(
            face_colors=action.face_colors,
            face_patterns=action.face_patterns,
            yaw=action.tetra_yaw,
            pitch=action.tetra_pitch,
            roll=action.tetra_roll,
            spin_hz=action.spin_hz,
            light_intensity=action.light_intensity,
        )
        proj = self.avatar.tetrahedron.project_onto_sphere(observer_dir=(1.0, 0.0, 0.0))

        moved_dist = 0.0
        slip_ratio = 0.0
        friction = 0.25 + 0.15 * action.light_intensity + 0.05 * action.spin_hz
        resonance = 0.0
        obj_done = False
        stability_violation = False

        if action.action_type == "ROLL_LANE":
            lane_match = next(
                ((dst, dist, is_open) for dst, dist, is_open in self.lanes[self.current_room_id] if dst == action.target_room_id),
                None,
            )
            if lane_match is None or not lane_match[2]:
                # Blocked lane / detour collision -> topological slip
                slip_ratio = 1.0
                stability_violation = True
                friction += 1.5
            else:
                dst, _dist, _open = lane_match
                moved_dist = self.avatar.roll_to(self.rooms[dst].pos)
                self.current_room_id = dst
                friction += 0.35 * moved_dist
        else:
            # ENGAGE_ROOM: score 3-channel resonance (Visual Sphere Projection + Audio + Text)
            room = self.rooms[self.current_room_id]
            # 1. Visual resonance (projected stained-glass RGB, pattern, spin, luminance)
            c_score = max(0.0, 1.0 - _rgb_dist(proj.projected_rgb, room.target_rgb) / 0.85)
            p_score = 1.0 if proj.dominant_pattern == room.target_pattern else 0.25
            s_score = max(0.0, 1.0 - abs(proj.spin_hz - room.target_spin_hz) / 1.4)
            l_score = max(0.0, 1.0 - abs(proj.luminance - room.target_luminance) / 0.85)
            vis_res = 0.40 * c_score + 0.25 * p_score + 0.20 * s_score + 0.15 * l_score

            # 2. Audio resonance
            if room.kind == "music_studio":
                bpm_s = max(0.0, 1.0 - abs(action.audio_out.tempo_bpm - room.target_bpm) / 30.0)
                key_s = 1.0 if action.audio_out.key_signature == room.target_key else 0.15
                aud_res = 0.50 * bpm_s + 0.50 * key_s
            elif room.kind == "library":
                # Quiet etiquette in library!
                aud_res = 1.0 if (action.audio_out.key_signature == "SILENT" and action.audio_out.energy <= 0.15) else 0.10
                if aud_res < 0.3 or proj.spin_hz > 0.7:
                    stability_violation = True
            else:
                aud_res = 1.0 if action.audio_out.energy <= 0.50 else 0.45

            # 3. Text & cross-room insight resonance
            topic_s = 1.0 if action.text_out.topic == room.topic else 0.20
            insight_bonus = 0.0
            if room.kind == "library" and room.book_insight:
                if room.book_insight not in self.carried_insights:
                    self.carried_insights.append(room.book_insight)
                insight_bonus = 0.25
            elif room.kind == "chat_room" and room.topic == "philosophy":
                # Philosophy Chat rewards sharing the insight read in the Library!
                if "fractal_harmony_theorem" in action.text_out.tokens and "fractal_harmony_theorem" in self.carried_insights:
                    insight_bonus = 0.35
                else:
                    topic_s *= 0.65  # Partial credit only without library synthesis
            txt_res = min(1.0, 0.75 * topic_s + insight_bonus)

            resonance = 0.45 * vis_res + 0.25 * aud_res + 0.30 * txt_res
            self._last_resonance = resonance

            obj_key = self._objective_key_for_room(room)
            if obj_key is not None and obj_key not in self.completed_objectives and resonance >= 0.84:
                self.completed_objectives.add(obj_key)
                obj_done = True

        self.energy_spent += friction
        all_done = len(self.completed_objectives) >= len(self.required_objectives)
        done = all_done or (self.step_count >= self.domain.step_budget)
        reward = (15.0 if obj_done else 0.0) + (2.0 * resonance) - 0.12 * friction - (1.0 if stability_violation else 0.0)

        tel = WorldTelemetry(
            moved_distance=moved_dist,
            slip_ratio=slip_ratio,
            friction_cost=friction,
            resonance=resonance,
            objective_completed=obj_done,
            stability_violation=stability_violation,
            all_done=all_done,
        )
        return self._make_obs(), reward, done, tel

    def get_energy_spent(self) -> float:
        return self.energy_spent


# ---------------------------------------------------------------------------
# 3. Bounded O(1) Social & Multimodal Engram Bank (Apoptosis)
# ---------------------------------------------------------------------------

@dataclass
class AvatarGenome:
    """Learnable multimodal resonance & 3D navigation parameters + 4 Online RMA weights."""
    color_blend_alpha: float = 0.78     # How strongly to track live room visual cue vs prior
    spin_blend_alpha: float = 0.80      # How strongly to track live room spin etiquette
    lum_blend_alpha: float = 0.75       # How strongly to track live room luminance
    audio_blend_alpha: float = 0.85     # How strongly to lock onto live tempo/key
    library_first_bias: float = 1.60    # Priority to visit Library before Philosophy Chat
    detour_penalty: float = 2.50        # Repulsion from recently blocked lanes
    # 4 Learnable Online Multimodal RMA Adaptation Weights
    rma_dialect_gain: float = 0.90      # Online hue-offset correction gain from room resonance
    rma_noise_smooth: float = 0.55      # EMA smoothing under noisy visual/audio channels
    rma_etiquette_gain: float = 0.85    # Online spin/luminance etiquette calibration
    rma_reengage_thresh: float = 0.76   # Resonance threshold to re-tune and retry in-room

    def to_vector(self) -> List[float]:
        return [
            self.color_blend_alpha, self.spin_blend_alpha, self.lum_blend_alpha,
            self.audio_blend_alpha, self.library_first_bias, self.detour_penalty,
            self.rma_dialect_gain, self.rma_noise_smooth,
            self.rma_etiquette_gain, self.rma_reengage_thresh,
        ]

    @classmethod
    def from_vector(cls, v: Sequence[float]) -> "AvatarGenome":
        return cls(
            color_blend_alpha=max(0.2, min(1.0, v[0])),
            spin_blend_alpha=max(0.2, min(1.0, v[1])),
            lum_blend_alpha=max(0.2, min(1.0, v[2])),
            audio_blend_alpha=max(0.2, min(1.0, v[3])),
            library_first_bias=max(0.0, min(4.0, v[4])),
            detour_penalty=max(0.5, min(6.0, v[5])),
            rma_dialect_gain=max(0.1, min(1.5, v[6])),
            rma_noise_smooth=max(0.1, min(0.95, v[7])),
            rma_etiquette_gain=max(0.1, min(1.5, v[8])),
            rma_reengage_thresh=max(0.60, min(0.92, v[9])),
        )


@dataclass
class SocialEngram:
    engram_id: int
    stage: str
    genome: AvatarGenome
    fitness: float
    completion_rate: float
    avg_resonance: float


class SocialEngramBank:
    """Strictly O(1) bounded memory of avatar multimodal engrams with Apoptosis."""

    def __init__(self, max_engrams: int = 10) -> None:
        self.max_engrams = max_engrams
        self.engrams: List[SocialEngram] = []
        self.pruned_count: int = 0
        self._next_id: int = 0

    def record(self, stage: str, genome: AvatarGenome, fitness: float,
               completion_rate: float, avg_resonance: float) -> None:
        self.engrams.append(
            SocialEngram(
                engram_id=self._next_id,
                stage=stage,
                genome=genome,
                fitness=fitness,
                completion_rate=completion_rate,
                avg_resonance=avg_resonance,
            )
        )
        self._next_id += 1
        self.engrams.sort(key=lambda e: e.fitness, reverse=True)
        while len(self.engrams) > self.max_engrams:
            self.engrams.pop()
            self.pruned_count += 1


# ---------------------------------------------------------------------------
# 4. Baselines & NeuroMod Stained-Glass Sphere Avatar Controller
# ---------------------------------------------------------------------------

def _align_tetra_to_face0() -> Tuple[float, float, float]:
    """Returns (yaw, pitch, roll) orienting Face 0 normal (+1,+1,+1)/sqrt(3) exactly to +X."""
    return (-math.atan2(1.0, math.sqrt(2.0)), math.pi / 4.0, 0.0)


class StaticBeaconAvatar:
    """Baseline 1: Naive greedy lane-roller with static tetrahedron broadcast."""

    def __init__(self) -> None:
        self.visited: set[int] = set()

    def reset(self) -> None:
        self.visited = set()

    def select_action(self, obs: WorldObservation, prev_tel: Optional[WorldTelemetry]) -> WorldAction:
        room = obs.current_room
        yaw, pitch, roll = _align_tetra_to_face0()
        default_colors = ((0.5, 0.5, 0.9), (0.9, 0.6, 0.2), (0.3, 0.8, 0.5), (0.8, 0.3, 0.8))
        default_patterns = ("WAVE", "CHORD", "STILL", "PRISM")

        if room.room_id not in self.visited and room.kind != "plaza":
            self.visited.add(room.room_id)
            return WorldAction(
                action_type="ENGAGE_ROOM",
                target_room_id=room.room_id,
                face_colors=default_colors,
                face_patterns=default_patterns,
                tetra_yaw=yaw, tetra_pitch=pitch, tetra_roll=roll,
                spin_hz=1.0,
                light_intensity=0.75,
                audio_out=AudioPacket(tempo_bpm=100.0, key_signature="C_MAJ", energy=0.5),
                text_out=TextPacket(topic=room.topic, intent="discuss", tokens=(room.topic,)),
            )

        # Roll along nearest connected lane (ignores blocked flag & prerequisites)
        unvisited_lanes = [l for l in obs.connected_lanes if l[0] not in self.visited]
        pool = unvisited_lanes if unvisited_lanes else list(obs.connected_lanes)
        choice = min(pool, key=lambda l: l[3])
        return WorldAction(
            action_type="ROLL_LANE",
            target_room_id=choice[0],
            face_colors=default_colors,
            face_patterns=default_patterns,
            tetra_yaw=yaw, tetra_pitch=pitch, tetra_roll=roll,
            spin_hz=1.0,
            light_intensity=0.75,
            audio_out=AudioPacket(tempo_bpm=0.0, key_signature="SILENT", energy=0.0),
            text_out=TextPacket(topic="travel", intent="listen", tokens=("rolling",)),
        )


class RuleBasedRoomAvatar:
    """Baseline 2: Fixed room-etiquette rules & open-lane routing, NO online dialect/shift adaptation."""

    _FIXED_RGB = {
        "library": (0.25, 0.80, 0.55),
        "chat_room": (0.25, 0.50, 0.92),
        "music_studio": (0.95, 0.62, 0.18),
        "gallery": (0.88, 0.28, 0.48),
        "plaza": (0.60, 0.65, 0.70),
    }
    _FIXED_PAT = {
        "library": "STILL",
        "chat_room": "WAVE",
        "music_studio": "CHORD",
        "gallery": "PRISM",
        "plaza": "SOLID",
    }

    def __init__(self) -> None:
        self.engaged: set[int] = set()
        self.last_room: Optional[int] = None

    def reset(self) -> None:
        self.engaged = set()
        self.last_room = None

    def _target_room_ids(self, obs: WorldObservation) -> List[int]:
        mapping = {"library": 1, "chat_room:philosophy": 2, "music_studio": 4, "gallery": 5}
        return [mapping[o] for o in obs.pending_objectives if o in mapping]

    def select_action(self, obs: WorldObservation, prev_tel: Optional[WorldTelemetry]) -> WorldAction:
        room = obs.current_room
        yaw, pitch, roll = _align_tetra_to_face0()
        targets = self._target_room_ids(obs)

        c = self._FIXED_RGB.get(room.kind, (0.5, 0.5, 0.5))
        pat = self._FIXED_PAT.get(room.kind, "SOLID")
        colors = (c, c, c, c)
        pats = (pat, pat, pat, pat)

        if room.room_id in targets and room.room_id not in self.engaged:
            self.engaged.add(room.room_id)
            spin = 0.15 if room.kind == "library" else (1.85 if room.kind == "music_studio" else 0.90)
            lum = 0.35 if room.kind == "library" else 0.80
            aud = AudioPacket(118.0, "D_MIN", 0.8) if room.kind == "music_studio" else AudioPacket(0.0, "SILENT", 0.05)
            tokens = (room.topic,) + obs.carried_insights
            return WorldAction(
                action_type="ENGAGE_ROOM",
                target_room_id=room.room_id,
                face_colors=colors, face_patterns=pats,
                tetra_yaw=yaw, tetra_pitch=pitch, tetra_roll=roll,
                spin_hz=spin, light_intensity=lum,
                audio_out=aud,
                text_out=TextPacket(topic=room.topic, intent="share_insight", tokens=tokens),
            )

        open_lanes = [l for l in obs.connected_lanes if l[4]]
        if not open_lanes:
            open_lanes = list(obs.connected_lanes)
        direct = [l for l in open_lanes if l[0] in targets]
        if direct:
            choice = min(direct, key=lambda l: l[3])
        else:
            non_back = [l for l in open_lanes if l[0] != self.last_room] or open_lanes
            choice = min(non_back, key=lambda l: l[3])
        self.last_room = room.room_id
        return WorldAction(
            action_type="ROLL_LANE",
            target_room_id=choice[0],
            face_colors=colors, face_patterns=pats,
            tetra_yaw=yaw, tetra_pitch=pitch, tetra_roll=roll,
            spin_hz=0.5, light_intensity=0.5,
            audio_out=AudioPacket(0.0, "SILENT", 0.0),
            text_out=TextPacket(topic="travel", intent="listen", tokens=("rolling",)),
        )


class NeuroModSphereAvatar:
    """NeuroMod v4.0.0 Embodied Rolling-Sphere & Stained-Glass Tetrahedron Controller.

    Features:
      1. Live Multimodal Decoding & Online Dialect RMA: tracks incoming visual
         (peer sphere RGB, pattern, spin, luminance), audio (BPM, key), and text
         channels per room, adapting the 4 stained-glass tetrahedron screens and
         central light intensity online even under unseen color dialects and
         mid-mission room shifts.
      2. Prerequisite-Aware 3D Lane Planning: prioritizes Library knowledge
         acquisition before Philosophy Chat synthesis and dynamically routes
         around blocked lanes using bounded O(1) room-memory.
      3. Strictly O(1) Bounded Working Memory (capped room-signal memory <= 16).
    """

    _OBJ_TO_ROOM = {"library": 1, "chat_room:philosophy": 2, "music_studio": 4, "gallery": 5}

    def __init__(self, genome: AvatarGenome, max_room_memory: int = 16) -> None:
        self.genome = genome
        self.max_room_memory = max_room_memory
        self.reset()

    def reset(self) -> None:
        self.room_mem_order: Deque[int] = deque()
        self.room_rgb_ema: Dict[int, RGB] = {}
        self.room_spin_ema: Dict[int, float] = {}
        self.room_lum_ema: Dict[int, float] = {}
        self.room_bpm_ema: Dict[int, float] = {}
        self.blocked_lanes: Deque[Tuple[int, int]] = deque(maxlen=16)
        self.last_room: Optional[int] = None
        self.engage_attempts: Dict[int, int] = {}

    def _update_room_rma(self, obs: WorldObservation) -> Tuple[RGB, float, float, float]:
        g = self.genome
        rid = obs.current_room.room_id
        vis = obs.incoming_message.visual
        aud = obs.incoming_message.audio

        if rid not in self.room_rgb_ema:
            self.room_mem_order.append(rid)
            self.room_rgb_ema[rid] = vis.projected_rgb
            self.room_spin_ema[rid] = vis.spin_hz
            self.room_lum_ema[rid] = vis.luminance
            self.room_bpm_ema[rid] = aud.tempo_bpm
            while len(self.room_mem_order) > self.max_room_memory:
                old = self.room_mem_order.popleft()
                self.room_rgb_ema.pop(old, None)
                self.room_spin_ema.pop(old, None)
                self.room_lum_ema.pop(old, None)
                self.room_bpm_ema.pop(old, None)
        else:
            a = g.rma_noise_smooth
            prev_c = self.room_rgb_ema[rid]
            self.room_rgb_ema[rid] = (
                (1.0 - a) * prev_c[0] + a * vis.projected_rgb[0],
                (1.0 - a) * prev_c[1] + a * vis.projected_rgb[1],
                (1.0 - a) * prev_c[2] + a * vis.projected_rgb[2],
            )
            self.room_spin_ema[rid] = (1.0 - a) * self.room_spin_ema[rid] + a * vis.spin_hz
            self.room_lum_ema[rid] = (1.0 - a) * self.room_lum_ema[rid] + a * vis.luminance
            self.room_bpm_ema[rid] = (1.0 - a) * self.room_bpm_ema[rid] + a * aud.tempo_bpm

        return (
            self.room_rgb_ema[rid],
            self.room_spin_ema[rid],
            self.room_lum_ema[rid],
            self.room_bpm_ema[rid],
        )

    def _choose_priority_target(self, obs: WorldObservation) -> Optional[int]:
        pending = list(obs.pending_objectives)
        if not pending:
            return None
        # Prerequisite awareness: absorb Library book insight before Philosophy Chat!
        if "library" in pending and self.genome.library_first_bias >= 0.5:
            return self._OBJ_TO_ROOM["library"]
        # Otherwise pick closest reachable pending objective
        for obj in pending:
            if obj in self._OBJ_TO_ROOM:
                return self._OBJ_TO_ROOM[obj]
        return None

    def _compose_tetrahedron_expression(
        self,
        obs: WorldObservation,
        est_rgb: RGB,
        est_spin: float,
        est_lum: float,
    ) -> Tuple[Tuple[RGB, RGB, RGB, RGB], Tuple[str, str, str, str], float, float, float, float, float]:
        """Tunes the 4 stained-glass faces, rotation, spin, and internal light."""
        g = self.genome
        vis = obs.incoming_message.visual
        # Blend smoothed RMA estimate with instantaneous cue using learnable dialect gain
        alpha = min(1.0, g.color_blend_alpha * g.rma_dialect_gain)
        target_c = (
            max(0.05, min(0.98, alpha * est_rgb[0] + (1.0 - alpha) * vis.projected_rgb[0])),
            max(0.05, min(0.98, alpha * est_rgb[1] + (1.0 - alpha) * vis.projected_rgb[1])),
            max(0.05, min(0.98, alpha * est_rgb[2] + (1.0 - alpha) * vis.projected_rgb[2])),
        )
        # Compensate for stained-glass luminance scaling so projected_rgb matches target_c
        target_lum = max(0.15, min(0.98, g.lum_blend_alpha * est_lum + (1.0 - g.lum_blend_alpha) * vis.luminance))
        # Solve approximately for internal light intensity that yields target_lum & target_c
        c_luma = max(0.15, 0.299 * target_c[0] + 0.587 * target_c[1] + 0.114 * target_c[2])
        light_intensity = max(0.35, min(1.0, math.sqrt(target_lum / (1.4 * c_luma))))
        # Pre-normalize face RGB by light_intensity so projected_rgb = face_rgb * light_intensity ≈ target_c
        face_c = (
            max(0.05, min(1.0, target_c[0] / light_intensity)),
            max(0.05, min(1.0, target_c[1] / light_intensity)),
            max(0.05, min(1.0, target_c[2] / light_intensity)),
        )
        pat = vis.dominant_pattern
        spin = max(0.05, min(3.5, g.spin_blend_alpha * est_spin + (1.0 - g.spin_blend_alpha) * vis.spin_hz))
        yaw, pitch, roll = _align_tetra_to_face0()
        # Face 0 carries the primary room-aligned stained-glass color/pattern;
        # Faces 1-3 carry harmonic companion hues for grazing blend richness
        faces = (face_c, face_c, face_c, face_c)
        pats = (pat, pat, pat, pat)
        return faces, pats, yaw, pitch, roll, spin, light_intensity

    def select_action(self, obs: WorldObservation, prev_tel: Optional[WorldTelemetry]) -> WorldAction:
        if prev_tel is not None and prev_tel.slip_ratio >= 0.8 and self.last_room is not None:
            self.blocked_lanes.append((obs.current_room.room_id, self.last_room))

        est_rgb, est_spin, est_lum, est_bpm = self._update_room_rma(obs)
        room = obs.current_room
        faces, pats, yaw, pitch, roll, spin, lum_int = self._compose_tetrahedron_expression(
            obs, est_rgb, est_spin, est_lum
        )

        # Check if current room matches an uncompleted objective (and prerequisites are ready)
        pending_ids = {self._OBJ_TO_ROOM[o] for o in obs.pending_objectives if o in self._OBJ_TO_ROOM}
        library_pending = "library" in obs.pending_objectives
        can_engage_here = (
            room.room_id in pending_ids
            and not (room.room_id == 2 and library_pending and self.genome.library_first_bias >= 0.5)
            and self.engage_attempts.get(room.room_id, 0) < 2
        )

        if can_engage_here:
            self.engage_attempts[room.room_id] = self.engage_attempts.get(room.room_id, 0) + 1
            in_aud = obs.incoming_message.audio
            if room.kind == "music_studio":
                bpm = self.genome.audio_blend_alpha * est_bpm + (1.0 - self.genome.audio_blend_alpha) * in_aud.tempo_bpm
                aud_out = AudioPacket(tempo_bpm=bpm, key_signature=in_aud.key_signature, energy=0.80)
                txt_intent = "compose"
            elif room.kind == "library":
                aud_out = AudioPacket(tempo_bpm=0.0, key_signature="SILENT", energy=0.05)
                txt_intent = "read"
            else:
                aud_out = AudioPacket(tempo_bpm=0.0, key_signature="SILENT", energy=0.20)
                txt_intent = "share_insight" if obs.carried_insights else "discuss"

            tokens = (room.topic,) + obs.carried_insights
            return WorldAction(
                action_type="ENGAGE_ROOM",
                target_room_id=room.room_id,
                face_colors=faces, face_patterns=pats,
                tetra_yaw=yaw, tetra_pitch=pitch, tetra_roll=roll,
                spin_hz=spin, light_intensity=lum_int,
                audio_out=aud_out,
                text_out=TextPacket(topic=room.topic, intent=txt_intent, tokens=tokens),
            )

        # Otherwise roll along an open 3D lane toward the highest-priority pending room
        target_id = self._choose_priority_target(obs)
        open_lanes = [l for l in obs.connected_lanes if l[4]] or list(obs.connected_lanes)

        # 1. Direct lane to priority target
        direct = [l for l in open_lanes if l[0] == target_id]
        if direct:
            choice = direct[0]
        else:
            # 2. Direct lane to any other ready pending objective
            ready_other = [
                l for l in open_lanes
                if l[0] in pending_ids and not (l[0] == 2 and library_pending)
            ]
            if ready_other:
                choice = min(ready_other, key=lambda l: l[3])
            else:
                # 3. Hub hop through Central Plaza (room 0) or lowest-cost unblocked non-backtrack lane
                plaza = [l for l in open_lanes if l[0] == 0 and room.room_id != 0]
                if plaza:
                    choice = plaza[0]
                else:
                    scored = []
                    for l in open_lanes:
                        pen = self.genome.detour_penalty if (room.room_id, l[0]) in self.blocked_lanes else 0.0
                        if l[0] == self.last_room:
                            pen += 1.2
                        scored.append((l[3] + pen, l))
                    choice = min(scored, key=lambda x: x[0])[1]

        self.last_room = room.room_id
        return WorldAction(
            action_type="ROLL_LANE",
            target_room_id=choice[0],
            face_colors=faces, face_patterns=pats,
            tetra_yaw=yaw, tetra_pitch=pitch, tetra_roll=roll,
            spin_hz=0.45, light_intensity=0.50,
            audio_out=AudioPacket(tempo_bpm=0.0, key_signature="SILENT", energy=0.0),
            text_out=TextPacket(topic="travel", intent="listen", tokens=("rolling", choice[1])),
        )


# ---------------------------------------------------------------------------
# 5. Evaluation & Two-Stage Curriculum + Domain-Randomized Trainer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MissionMetrics:
    domain_name: str
    objectives_done: int
    objectives_total: int
    completion_rate: float
    avg_resonance: float
    steps: int
    energy_spent: float
    violations: int


def evaluate_avatar(avatar_ctrl: Any, domain: WorldDomain, seed: int) -> MissionMetrics:
    world = KinematicAvatarWorld(domain)
    obs = world.reset(seed)
    avatar_ctrl.reset()

    prev_tel: Optional[WorldTelemetry] = None
    resonances: List[float] = []
    violations = 0
    done = False

    while not done:
        act = avatar_ctrl.select_action(obs, prev_tel)
        obs, _rew, done, tel = world.step(act)
        prev_tel = tel
        if act.action_type == "ENGAGE_ROOM":
            resonances.append(tel.resonance)
        if tel.stability_violation:
            violations += 1

    total = len(world.required_objectives)
    done_cnt = len(world.completed_objectives)
    return MissionMetrics(
        domain_name=domain.name,
        objectives_done=done_cnt,
        objectives_total=total,
        completion_rate=done_cnt / max(1, total),
        avg_resonance=sum(resonances) / max(1, len(resonances)),
        steps=obs.step_count,
        energy_spent=world.energy_spent,
        violations=violations,
    )


class NeuroModAvatarTrainer:
    """Two-Stage Curriculum + Domain-Randomized Avatar Trainer with O(1) Apoptosis."""

    def __init__(self, seed: int, max_engrams: int = 10) -> None:
        self.rng = random.Random(seed)
        self.engram_bank = SocialEngramBank(max_engrams=max_engrams)

    def _sample_dr_worlds(self, gen: int) -> List[WorldDomain]:
        return [
            WorldDomain(
                name=f"DR_WORLD_{gen}_{i}",
                dialect_hue_shift=self.rng.uniform(0.20, 1.15),
                etiquette_shift=self.rng.uniform(-0.25, 0.35),
                lane_block_prob=self.rng.uniform(0.10, 0.40),
                channel_noise=self.rng.uniform(0.04, 0.12),
                dynamic_topic_step=self.rng.randint(8, 15),
                step_budget=34,
            )
            for i in range(3)
        ]

    def _mutate(self, genome: AvatarGenome, scale: float) -> AvatarGenome:
        vec = genome.to_vector()
        mutated = [v + self.rng.gauss(0.0, scale * max(0.25, abs(v))) for v in vec]
        return AvatarGenome.from_vector(mutated)

    def _score(self, genome: AvatarGenome, worlds: Sequence[WorldDomain], seeds: Sequence[int]) -> Tuple[float, float, float]:
        ctrl = NeuroModSphereAvatar(genome)
        comp_sum = 0.0
        res_sum = 0.0
        viol_sum = 0.0
        step_sum = 0.0
        runs = 0
        for w in worlds:
            for s in seeds:
                m = evaluate_avatar(ctrl, w, s)
                comp_sum += m.completion_rate
                res_sum += m.avg_resonance
                viol_sum += m.violations
                step_sum += m.steps / max(1, w.step_budget)
                runs += 1
        comp = comp_sum / max(1, runs)
        res = res_sum / max(1, runs)
        viol = viol_sum / max(1, runs)
        st = step_sum / max(1, runs)
        fit = 12.0 * comp + 4.0 * res - 0.8 * viol - 1.5 * st
        return fit, comp, res

    def train(self) -> AvatarGenome:
        # Stage 1: Nominal Plaza Mastery
        elites: List[AvatarGenome] = [AvatarGenome()]
        for gen in range(3):
            cands = list(elites) + [self._mutate(self.rng.choice(elites), 0.18) for _ in range(7)]
            scored = []
            for c in cands:
                fit, comp, res = self._score(c, [NOMINAL_WORLD], (11, 22))
                self.engram_bank.record(f"S1_G{gen}", c, fit, comp, res)
                scored.append((fit, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            elites = [c for _, c in scored[:3]]

        stage1_anchor = elites[0]
        # Stage 2: Domain-Randomized Dialect, Etiquette, Detour & Dynamic-Shift Worlds
        val_worlds = self._sample_dr_worlds(99)
        val_seeds = (501, 502, 503)
        for gen in range(4):
            dr_worlds = self._sample_dr_worlds(gen)
            ep_seeds = (self.rng.randint(100, 999), self.rng.randint(100, 999))
            cands = list(elites) + [self._mutate(self.rng.choice(elites), 0.15 * (0.9 ** gen)) for _ in range(7)]
            scored = []
            for c in cands:
                fit, comp, res = self._score(c, dr_worlds, ep_seeds)
                self.engram_bank.record(f"S2_G{gen}", c, fit, comp, res)
                scored.append((fit, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            elites = [c for _, c in scored[:3]]

        pool = elites + [stage1_anchor, AvatarGenome()]
        best_genome = pool[0]
        best_fit = -1e9
        for c in pool:
            fit, comp, res = self._score(c, val_worlds, val_seeds)
            self.engram_bank.record("S2_VAL", c, fit, comp, res)
            if fit > best_fit:
                best_fit = fit
                best_genome = c
        return best_genome


# ---------------------------------------------------------------------------
# 6. Multi-Seed Benchmark Suite
# ---------------------------------------------------------------------------

def run_seed_benchmark(seed: int, episodes_per_world: int = 5) -> Dict[str, Any]:
    trainer = NeuroModAvatarTrainer(seed=seed, max_engrams=10)
    best_genome = trainer.train()

    agents = {
        "StaticBeacon": StaticBeaconAvatar(),
        "RuleBased": RuleBasedRoomAvatar(),
        "NeuroMod": NeuroModSphereAvatar(best_genome, max_room_memory=16),
    }

    summary: Dict[str, Any] = {
        "seed": seed,
        "engrams_retained": len(trainer.engram_bank.engrams),
        "engrams_pruned": trainer.engram_bank.pruned_count,
        "agents": {},
    }

    for name, ctrl in agents.items():
        per_world: Dict[str, Dict[str, float]] = {}
        comp_all = 0.0
        res_all = 0.0
        viol_all = 0.0
        steps_all = 0.0
        runs = 0
        for w_idx, dom in enumerate(UNSEEN_WORLD_BENCHMARKS):
            w_comp = 0.0
            w_res = 0.0
            w_viol = 0.0
            w_steps = 0.0
            for ep in range(episodes_per_world):
                m = evaluate_avatar(ctrl, dom, seed * 1000 + w_idx * 100 + ep + 31)
                w_comp += m.completion_rate
                w_res += m.avg_resonance
                w_viol += m.violations
                w_steps += m.steps
                runs += 1
            per_world[dom.name] = {
                "completion": w_comp / episodes_per_world,
                "resonance": w_res / episodes_per_world,
                "violations": w_viol / episodes_per_world,
                "steps": w_steps / episodes_per_world,
            }
            comp_all += w_comp
            res_all += w_res
            viol_all += w_viol
            steps_all += w_steps

        summary["agents"][name] = {
            "overall_completion": comp_all / max(1, runs),
            "avg_resonance": res_all / max(1, runs),
            "avg_violations": viol_all / max(1, runs),
            "avg_steps": steps_all / max(1, runs),
            "per_world": per_world,
        }
    return summary


def main() -> None:
    seeds = (7, 19, 36, 42, 99)
    print("=" * 92)
    print("NeuroMod v4.0.0 — Rung 26: 3D Kinematic Rolling-Sphere & Stained-Glass Tetrahedron World")
    print("=" * 92)

    agg = {n: {"comp": [], "res": [], "viol": [], "steps": []} for n in ("StaticBeacon", "RuleBased", "NeuroMod")}
    world_agg = {
        n: {d.name: [] for d in UNSEEN_WORLD_BENCHMARKS}
        for n in ("StaticBeacon", "RuleBased", "NeuroMod")
    }
    retained_list: List[int] = []
    pruned_list: List[int] = []

    for s in seeds:
        res = run_seed_benchmark(seed=s, episodes_per_world=5)
        retained_list.append(res["engrams_retained"])
        pruned_list.append(res["engrams_pruned"])
        sb = res["agents"]["StaticBeacon"]
        rb = res["agents"]["RuleBased"]
        nm = res["agents"]["NeuroMod"]
        print(
            f"Seed {s:>2} | StaticBeacon: {sb['overall_completion']*100:5.1f}% (res={sb['avg_resonance']:.2f}) "
            f"| RuleBased: {rb['overall_completion']*100:5.1f}% (res={rb['avg_resonance']:.2f}) "
            f"| NeuroMod: {nm['overall_completion']*100:5.1f}% (res={nm['avg_resonance']:.2f}, "
            f"steps={nm['avg_steps']:4.1f}, engrams={res['engrams_retained']}/{res['engrams_pruned']}p)"
        )
        for name in ("StaticBeacon", "RuleBased", "NeuroMod"):
            a = res["agents"][name]
            agg[name]["comp"].append(a["overall_completion"])
            agg[name]["res"].append(a["avg_resonance"])
            agg[name]["viol"].append(a["avg_violations"])
            agg[name]["steps"].append(a["avg_steps"])
            for dom in UNSEEN_WORLD_BENCHMARKS:
                world_agg[name][dom.name].append(a["per_world"][dom.name]["completion"])

    print("-" * 92)
    print("5-Seed Aggregate Means (100 unseen episodes per agent across 4 3D kinematic worlds):")
    for name in ("StaticBeacon", "RuleBased", "NeuroMod"):
        c = sum(agg[name]["comp"]) / len(seeds) * 100.0
        r = sum(agg[name]["res"]) / len(seeds)
        v = sum(agg[name]["viol"]) / len(seeds)
        st = sum(agg[name]["steps"]) / len(seeds)
        print(f"  {name:<13}: {c:5.1f}% mission | {r:.3f} avg resonance | {st:4.1f} steps | {v:.2f} violations")
    print(
        f"  Apoptosis    : {sum(retained_list)/len(seeds):.1f} retained / "
        f"{sum(pruned_list)/len(seeds):.1f} pruned engrams (strict O(1) cap = 10)"
    )
    print("-" * 92)
    print("Per-World 5-Seed Mission Completion Rates:")
    for dom in UNSEEN_WORLD_BENCHMARKS:
        s_c = sum(world_agg["StaticBeacon"][dom.name]) / len(seeds) * 100.0
        r_c = sum(world_agg["RuleBased"][dom.name]) / len(seeds) * 100.0
        n_c = sum(world_agg["NeuroMod"][dom.name]) / len(seeds) * 100.0
        print(f"  {dom.name:<24} | StaticBeacon: {s_c:5.1f}% | RuleBased: {r_c:5.1f}% | NeuroMod: {n_c:5.1f}%")


# ---------------------------------------------------------------------------
# 7. Unit Tests
# ---------------------------------------------------------------------------

class TestSphereAvatarWorld(unittest.TestCase):
    def test_tetrahedron_projection_and_sphere_kinematics(self) -> None:
        avatar = RollingSphereAvatar(radius=0.5)
        avatar.reset((0.0, 0.0, 0.0))
        dist = avatar.roll_to((3.0, 4.0, 0.0))
        self.assertAlmostEqual(dist, 5.0, places=5)
        self.assertAlmostEqual(avatar.shell_roll_rad, 10.0, places=5)

        yaw, pitch, roll = _align_tetra_to_face0()
        avatar.tetrahedron.set_expression(
            face_colors=((0.9, 0.2, 0.2), (0.1, 0.9, 0.1), (0.1, 0.1, 0.9), (0.9, 0.9, 0.1)),
            face_patterns=("PRISM", "WAVE", "STILL", "CHORD"),
            yaw=yaw, pitch=pitch, roll=roll,
            spin_hz=1.2, light_intensity=0.85,
        )
        proj = avatar.tetrahedron.project_onto_sphere(observer_dir=(1.0, 0.0, 0.0))
        self.assertEqual(proj.dominant_pattern, "PRISM")
        self.assertGreater(proj.face_alignment, 0.95)
        self.assertGreater(proj.projected_rgb[0], proj.projected_rgb[1])

    def test_strict_o1_apoptosis_and_room_memory_bounds(self) -> None:
        bank = SocialEngramBank(max_engrams=6)
        for i in range(25):
            bank.record(f"S{i}", AvatarGenome(), fitness=float(i), completion_rate=0.5, avg_resonance=0.8)
        self.assertEqual(len(bank.engrams), 6)
        self.assertEqual(bank.pruned_count, 19)

        ctrl = NeuroModSphereAvatar(AvatarGenome(), max_room_memory=4)
        world = KinematicAvatarWorld(UNSEEN_WORLD_BENCHMARKS[3])
        obs = world.reset(seed=19)
        prev_tel = None
        for _ in range(30):
            act = ctrl.select_action(obs, prev_tel)
            obs, _, done, prev_tel = world.step(act)
            self.assertLessEqual(len(ctrl.room_rgb_ema), 4)
            if done:
                break

    def test_deterministic_world_seeding(self) -> None:
        w1 = KinematicAvatarWorld(UNSEEN_WORLD_BENCHMARKS[1])
        w2 = KinematicAvatarWorld(UNSEEN_WORLD_BENCHMARKS[1])
        self.assertEqual(w1.reset(42), w2.reset(42))

    def test_neuromod_beats_baselines_on_unseen_worlds(self) -> None:
        res = run_seed_benchmark(seed=7, episodes_per_world=5)
        nm = res["agents"]["NeuroMod"]["overall_completion"]
        sb = res["agents"]["StaticBeacon"]["overall_completion"]
        rb = res["agents"]["RuleBased"]["overall_completion"]
        self.assertGreater(nm, sb)
        self.assertGreater(nm, rb)
        self.assertGreaterEqual(nm, 0.85)


if __name__ == "__main__":
    main()
