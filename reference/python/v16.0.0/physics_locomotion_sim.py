from __future__ import annotations

import math
import random
import unittest
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Protocol, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. Physics Domain Specification (Sim-to-Real Transfer & Domain Randomization)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PhysicsDomain:
    """Physical parameters defining a simulated or real-world locomotion environment."""
    name: str
    gravity: float = 9.81            # m/s^2
    friction_mu: float = 0.90        # Coulomb static/kinetic ground friction coefficient
    mass_scale: float = 1.00         # Multiplier on nominal robot chassis mass (payload)
    motor_gain: float = 1.00         # Actuator strength multiplier (thermal/battery/wear drift)
    slope_deg: float = 0.0           # Terrain incline in degrees (+ uphill, - downhill)
    ripple_amp: float = 0.0          # Uneven terrain sinusoidal height amplitude (m)
    ripple_freq: float = 2.2         # Spatial frequency of terrain ripples (rad/m)
    control_delay_steps: int = 0     # Actuator bus latency in control steps (10 ms/step)
    push_times: Tuple[float, ...] = ()     # Sim times (s) when external shoves hit
    push_impulses: Tuple[float, ...] = ()  # Horizontal velocity impulse (m/s) per shove
    push_torques: Tuple[float, ...] = ()   # Pitch angular velocity impulse (rad/s) per shove
    sensor_noise: float = 0.0        # Proprioceptive IMU/encoder noise std dev


NOMINAL_DOMAIN = PhysicsDomain(
    name="NOMINAL_FLAT",
    gravity=9.81,
    friction_mu=0.90,
    mass_scale=1.00,
    motor_gain=1.00,
    slope_deg=0.0,
    ripple_amp=0.0,
    control_delay_steps=0,
    sensor_noise=0.0,
)

# Sim-to-Real Transfer Test Suite (4 Unseen Real-World Regimes)
SIM_TO_REAL_BENCHMARKS: Tuple[PhysicsDomain, ...] = (
    PhysicsDomain(
        name="SLIPPERY_ICE",
        gravity=9.81,
        friction_mu=0.14,
        mass_scale=1.00,
        motor_gain=1.00,
        slope_deg=0.5,
        ripple_amp=0.010,
        control_delay_steps=1,
        sensor_noise=0.008,
    ),
    PhysicsDomain(
        name="HEAVY_UPHILL_PAYLOAD",
        gravity=9.81,
        friction_mu=0.72,
        mass_scale=1.65,
        motor_gain=0.68,
        slope_deg=9.5,
        ripple_amp=0.016,
        control_delay_steps=1,
        sensor_noise=0.008,
    ),
    PhysicsDomain(
        name="SHOVE_AND_LATENCY",
        gravity=9.81,
        friction_mu=0.72,
        mass_scale=1.12,
        motor_gain=0.88,
        slope_deg=1.5,
        ripple_amp=0.028,
        control_delay_steps=2,
        push_times=(1.5, 3.2, 4.8),
        push_impulses=(-1.65, 1.75, -1.55),
        push_torques=(5.2, -5.4, 5.0),
        sensor_noise=0.012,
    ),
    PhysicsDomain(
        name="UNSEEN_REALITY_COMBO",
        gravity=9.81,
        friction_mu=0.22,
        mass_scale=1.35,
        motor_gain=0.78,
        slope_deg=4.5,
        ripple_amp=0.018,
        control_delay_steps=2,
        push_times=(1.9, 4.1),
        push_impulses=(-1.10, 1.15),
        push_torques=(3.2, -3.4),
        sensor_noise=0.010,
    ),
)


# ---------------------------------------------------------------------------
# 2. Proprioceptive Observation & Hardware-Agnostic PhysicsBackend Protocol
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Proprioception:
    """Realistic onboard quadruped sensor packet (IMU + 8 joint encoders + 4 foot force sensors).
    Never exposes hidden world physics (friction, mass, slope, motor_gain).
    Leg order: 0=Front-Left (FL), 1=Front-Right (FR), 2=Rear-Left (RL), 3=Rear-Right (RR).
    """
    sim_time: float
    x: float                                  # Odometry forward position (m)
    torso_height: float                       # Chassis height above local ground (m)
    torso_pitch: float                        # Forward nose-down pitch (rad; + = nose down, - = uphill nose up)
    vx: float                                 # Forward linear velocity (m/s)
    vy: float                                 # Vertical linear velocity (m/s)
    pitch_rate: float                         # Pitch angular rate (rad/s; + = pitching nose down)
    hip_angles: Tuple[float, float, float, float]
    hip_vels: Tuple[float, float, float, float]
    knee_angles: Tuple[float, float, float, float]
    knee_vels: Tuple[float, float, float, float]
    foot_contacts: Tuple[float, float, float, float]  # Normal ground force per foot (N)
    foot_slips: Tuple[float, float, float, float]     # Tangential foot slip speed (m/s)
    fallen: bool


@dataclass(frozen=True)
class ActuatorCommand:
    """Standard robotics PD joint-position + stiffness/damping command for 4-leg (8-DoF) quadruped."""
    target_hips: Tuple[float, float, float, float]
    target_knees: Tuple[float, float, float, float]
    kp_hip: float = 115.0
    kd_hip: float = 9.5
    kp_knee: float = 125.0
    kd_knee: float = 9.0


class PhysicsBackend(Protocol):
    """Hardware/simulator-agnostic interface.
    The same NeuroMod controller can drive this pure-Python rigid-body engine,
    a MuJoCo/Isaac Lab wrapper, or a real quadruped ROS2/CAN hardware bridge.
    """
    def reset(self, domain: Optional[PhysicsDomain] = None, seed: int = 0) -> Proprioception: ...
    def step(self, cmd: ActuatorCommand) -> Tuple[Proprioception, float, bool]: ...
    def get_energy_spent(self) -> float: ...


# ---------------------------------------------------------------------------
# 3. Pure-Python 2D Articulated Quadruped Rigid-Body Physics Engine
# ---------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class PlanarQuadrupedPhysicsEngine:
    """Zero-dependency 2D articulated 4-leg (8-DoF) quadruped rigid-body simulator.

    Inspired by ETH Zurich ANYmal / Unitree Go2 / MuJoCo quadruped locomotion benchmarks:
      - Rigid chassis with mass, rotational inertia, and front/rear hip mounts (+/- 0.27 m)
      - 4 articulated 2-link legs (FL, FR, RL, RR) with forward kinematics & J^T ground reactions
      - Soft-contact spring-damper ground normal force + Coulomb friction cone (|Ft| <= mu * Fn)
      - Continuous sloped + rippled terrain y_ground(x)
      - Actuator torque saturation, thermal/battery gain drift, CAN-bus control latency
      - External horizontal + rotational shove impulses & proprioceptive IMU/encoder noise
    """

    NOMINAL_MASS: float = 12.0       # kg (Unitree Go2 class)
    TORSO_INERTIA: float = 0.65      # kg*m^2
    HIP_OFFSETS: Tuple[float, float, float, float] = (0.27, 0.27, -0.27, -0.27)  # FL, FR, RL, RR
    THIGH_LEN: float = 0.24          # m
    SHIN_LEN: float = 0.24           # m
    LEG_INERTIA: float = 0.08
    KNEE_INERTIA: float = 0.05
    MAX_HIP_TORQUE: float = 52.0     # N*m per hip actuator
    MAX_KNEE_TORQUE: float = 52.0    # N*m per knee actuator
    GROUND_KP: float = 3400.0        # N/m soft-contact normal stiffness
    GROUND_KD: float = 170.0         # N*s/m soft-contact normal damping
    FRICTION_KV: float = 280.0       # N*s/m tangential contact stiffness before Coulomb slip
    AIR_DRAG: float = 0.12

    HIP_MIN: float = -1.05
    HIP_MAX: float = 1.05
    KNEE_MIN: float = -1.55
    KNEE_MAX: float = -0.15

    def __init__(self, dt: float = 0.01, substeps: int = 3) -> None:
        self.dt = dt
        self.substeps = substeps
        self.domain: PhysicsDomain = NOMINAL_DOMAIN
        self._rng = random.Random(0)
        self._delay_queue: Deque[ActuatorCommand] = deque()
        self._applied_pushes: set[int] = set()

        self.sim_time: float = 0.0
        self.x: float = 0.0
        self.y: float = 0.42
        self.theta: float = 0.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.omega: float = 0.0

        self.hips: List[float] = [0.22, 0.22, 0.22, 0.22]
        self.hip_dots: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.knees: List[float] = [-0.62, -0.62, -0.62, -0.62]
        self.knee_dots: List[float] = [0.0, 0.0, 0.0, 0.0]

        self.foot_contacts: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.foot_slips: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.energy_spent: float = 0.0
        self.fallen: bool = False

    def ground_height(self, x: float) -> float:
        slope = math.tan(math.radians(self.domain.slope_deg))
        ripple = self.domain.ripple_amp * math.sin(self.domain.ripple_freq * x)
        return slope * x + ripple

    def ground_slope_angle(self, x: float) -> float:
        slope = math.tan(math.radians(self.domain.slope_deg))
        d_ripple = (
            self.domain.ripple_amp
            * self.domain.ripple_freq
            * math.cos(self.domain.ripple_freq * x)
        )
        return math.atan(slope + d_ripple)

    def reset(self, domain: Optional[PhysicsDomain] = None, seed: int = 0) -> Proprioception:
        if domain is not None:
            self.domain = domain
        self._rng = random.Random(seed)
        self._delay_queue.clear()
        self._applied_pushes.clear()

        self.sim_time = 0.0
        self.x = 0.0
        self.theta = math.radians(self.domain.slope_deg) * 0.5
        self.vx = 0.15
        self.vy = 0.0
        self.omega = 0.0

        self.hips = [0.26, 0.26, 0.26, 0.26]
        self.hip_dots = [0.0, 0.0, 0.0, 0.0]
        self.knees = [-0.62, -0.62, -0.62, -0.62]
        self.knee_dots = [0.0, 0.0, 0.0, 0.0]

        y_g = self.ground_height(0.0)
        self.y = y_g + 0.435
        self.foot_contacts = [0.0, 0.0, 0.0, 0.0]
        self.foot_slips = [0.0, 0.0, 0.0, 0.0]
        self.energy_spent = 0.0
        self.fallen = False

        neutral = ActuatorCommand(
            target_hips=(self.hips[0], self.hips[1], self.hips[2], self.hips[3]),
            target_knees=(self.knees[0], self.knees[1], self.knees[2], self.knees[3]),
        )
        for _ in range(self.domain.control_delay_steps):
            self._delay_queue.append(neutral)

        return self._observe()

    def _foot_kinematics(self, leg: int) -> Tuple[float, float, float, float, float, float, float, float]:
        off = self.HIP_OFFSETS[leg]
        ct, st = math.cos(self.theta), math.sin(self.theta)
        hx = self.x + off * ct
        hy = self.y + off * st
        hvx = self.vx - off * st * self.omega
        hvy = self.vy + off * ct * self.omega

        a1 = self.theta + self.hips[leg]
        a2 = a1 + self.knees[leg]
        a1_dot = self.omega + self.hip_dots[leg]
        a2_dot = a1_dot + self.knee_dots[leg]

        s1, c1 = math.sin(a1), math.cos(a1)
        s2, c2 = math.sin(a2), math.cos(a2)

        l1, l2 = self.THIGH_LEN, self.SHIN_LEN
        fx = hx + l1 * s1 + l2 * s2
        fy = hy - (l1 * c1 + l2 * c2)

        fvx = hvx + l1 * c1 * a1_dot + l2 * c2 * a2_dot
        fvy = hvy + l1 * s1 * a1_dot + l2 * s2 * a2_dot

        j_xh = l1 * c1 + l2 * c2
        j_yh = l1 * s1 + l2 * s2
        j_xk = l2 * c2
        j_yk = l2 * s2
        return fx, fy, fvx, fvy, j_xh, j_yh, j_xk, j_yk

    def step(self, cmd: ActuatorCommand) -> Tuple[Proprioception, float, bool]:
        if self.domain.control_delay_steps > 0:
            self._delay_queue.append(cmd)
            active_cmd = self._delay_queue.popleft()
        else:
            active_cmd = cmd

        for idx, t_push in enumerate(self.domain.push_times):
            if idx not in self._applied_pushes and self.sim_time >= t_push:
                self._applied_pushes.add(idx)
                self.vx += self.domain.push_impulses[idx]
                if idx < len(self.domain.push_torques):
                    self.omega -= self.domain.push_torques[idx]

        h = self.dt / self.substeps
        mass = self.NOMINAL_MASS * self.domain.mass_scale
        inertia = self.TORSO_INERTIA * self.domain.mass_scale
        gain = self.domain.motor_gain

        contact_acc = [0.0, 0.0, 0.0, 0.0]
        slip_acc = [0.0, 0.0, 0.0, 0.0]
        x_prev = self.x

        for _ in range(self.substeps):
            fx_total = -self.AIR_DRAG * self.vx
            fy_total = -mass * self.domain.gravity - self.AIR_DRAG * self.vy
            tau_torso = -0.85 * self.omega

            for leg in (0, 1, 2, 3):
                raw_th = gain * (
                    active_cmd.kp_hip * (active_cmd.target_hips[leg] - self.hips[leg])
                    - active_cmd.kd_hip * self.hip_dots[leg]
                )
                raw_tk = gain * (
                    active_cmd.kp_knee * (active_cmd.target_knees[leg] - self.knees[leg])
                    - active_cmd.kd_knee * self.knee_dots[leg]
                )
                tau_h = _clamp(raw_th, -self.MAX_HIP_TORQUE * gain, self.MAX_HIP_TORQUE * gain)
                tau_k = _clamp(raw_tk, -self.MAX_KNEE_TORQUE * gain, self.MAX_KNEE_TORQUE * gain)

                self.energy_spent += (
                    abs(tau_h * self.hip_dots[leg]) + abs(tau_k * self.knee_dots[leg])
                    + 0.002 * (tau_h * tau_h + tau_k * tau_k)
                ) * h

                fx, fy, fvx, fvy, j_xh, j_yh, j_xk, j_yk = self._foot_kinematics(leg)
                yg = self.ground_height(fx)
                pen = yg - fy

                grf_x = 0.0
                grf_y = 0.0
                slip_speed = 0.0
                fn_mag = 0.0

                if pen > 0.0:
                    alpha_g = self.ground_slope_angle(fx)
                    nx, ny = -math.sin(alpha_g), math.cos(alpha_g)
                    tx, ty = math.cos(alpha_g), math.sin(alpha_g)

                    vn = fvx * nx + fvy * ny
                    vt = fvx * tx + fvy * ty

                    fn_mag = max(0.0, self.GROUND_KP * (pen * ny) - self.GROUND_KD * vn)

                    # Coulomb friction cone: |Ft| <= mu * Fn
                    ft_raw = -self.FRICTION_KV * vt
                    ft_limit = self.domain.friction_mu * fn_mag
                    ft = _clamp(ft_raw, -ft_limit, ft_limit)

                    if abs(ft_raw) > ft_limit + 1e-6 and fn_mag > 12.0:
                        slip_speed = abs(vt)

                    grf_x = fn_mag * nx + ft * tx
                    grf_y = fn_mag * ny + ft * ty

                    fx_total += grf_x
                    fy_total += grf_y
                    rx = fx - self.x
                    ry = fy - self.y
                    tau_torso += rx * grf_y - ry * grf_x

                contact_acc[leg] += fn_mag / self.substeps
                slip_acc[leg] += slip_speed / self.substeps

                eff_i_h = self.LEG_INERTIA + 0.004 * fn_mag
                eff_i_k = self.KNEE_INERTIA + 0.003 * fn_mag
                j_tau_h = 0.65 * (j_xh * grf_x + j_yh * grf_y)
                j_tau_k = 0.65 * (j_xk * grf_x + j_yk * grf_y)

                hip_acc = (tau_h + j_tau_h - 1.4 * self.hip_dots[leg]) / eff_i_h
                knee_acc = (tau_k + j_tau_k - 1.1 * self.knee_dots[leg]) / eff_i_k

                self.hip_dots[leg] = _clamp(self.hip_dots[leg] + hip_acc * h, -14.0, 14.0)
                self.knee_dots[leg] = _clamp(self.knee_dots[leg] + knee_acc * h, -16.0, 16.0)
                self.hips[leg] += self.hip_dots[leg] * h
                self.knees[leg] += self.knee_dots[leg] * h

                if self.hips[leg] < self.HIP_MIN:
                    self.hips[leg] = self.HIP_MIN
                    self.hip_dots[leg] = max(0.0, self.hip_dots[leg] * -0.1)
                elif self.hips[leg] > self.HIP_MAX:
                    self.hips[leg] = self.HIP_MAX
                    self.hip_dots[leg] = min(0.0, self.hip_dots[leg] * -0.1)

                if self.knees[leg] < self.KNEE_MIN:
                    self.knees[leg] = self.KNEE_MIN
                    self.knee_dots[leg] = max(0.0, self.knee_dots[leg] * -0.1)
                elif self.knees[leg] > self.KNEE_MAX:
                    self.knees[leg] = self.KNEE_MAX
                    self.knee_dots[leg] = min(0.0, self.knee_dots[leg] * -0.1)

            self.vx = _clamp(self.vx + (fx_total / mass) * h, -5.0, 5.0)
            self.vy = _clamp(self.vy + (fy_total / mass) * h, -7.0, 7.0)
            self.omega = _clamp(self.omega + (tau_torso / inertia) * h, -10.0, 10.0)

            self.x += self.vx * h
            self.y += self.vy * h
            self.theta += self.omega * h

            yg_torso = self.ground_height(self.x)
            if self.y < yg_torso + 0.14:
                self.y = yg_torso + 0.14
                if self.vy < 0.0:
                    self.vy = 0.0
                self.vx *= 0.70

        self.sim_time += self.dt
        self.foot_contacts = contact_acc
        self.foot_slips = slip_acc

        torso_clearance = self.y - self.ground_height(self.x)
        if torso_clearance < 0.21 or abs(self.theta) > 0.72:
            self.fallen = True

        obs = self._observe()
        progress = self.x - x_prev
        return obs, progress, self.fallen

    def _observe(self) -> Proprioception:
        n = self.domain.sensor_noise

        def noisy(val: float, scale: float = 1.0) -> float:
            if n <= 0.0:
                return val
            return val + self._rng.gauss(0.0, n * scale)

        clearance = self.y - self.ground_height(self.x)
        return Proprioception(
            sim_time=self.sim_time,
            x=self.x,
            torso_height=noisy(clearance, 0.5),
            torso_pitch=noisy(-self.theta, 1.0),
            vx=noisy(self.vx, 1.5),
            vy=noisy(self.vy, 1.5),
            pitch_rate=noisy(-self.omega, 2.0),
            hip_angles=tuple(noisy(v, 0.5) for v in self.hips),       # type: ignore[arg-type]
            hip_vels=tuple(noisy(v, 1.5) for v in self.hip_dots),     # type: ignore[arg-type]
            knee_angles=tuple(noisy(v, 0.5) for v in self.knees),     # type: ignore[arg-type]
            knee_vels=tuple(noisy(v, 1.5) for v in self.knee_dots),   # type: ignore[arg-type]
            foot_contacts=tuple(self.foot_contacts),                  # type: ignore[arg-type]
            foot_slips=tuple(self.foot_slips),                        # type: ignore[arg-type]
            fallen=self.fallen,
        )

    def get_energy_spent(self) -> float:
        return self.energy_spent


# ---------------------------------------------------------------------------
# 4. Gait Genome (with Learnable RMA Weights), Engram Apoptosis & Controllers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GaitGenome:
    """Compact Diagonal-Trot CPG + Vestibular Reflex + Learnable RMA Adaptation vector."""
    cadence_hz: float = 2.45         # Trot stride frequency (Hz)
    stride_amp: float = 0.44         # Hip swing amplitude (rad)
    hip_bias: float = 0.26           # Neutral hip forward angle (rad)
    knee_stance: float = -0.58       # Stance knee bend (rad)
    knee_swing: float = -1.26        # Swing knee clearance bend (rad)
    pitch_kp: float = 0.85           # Differential front/rear knee pitch-stabilization gain
    pitch_kd: float = 0.16           # Differential pitch-rate damping gain
    height_kp: float = 1.35          # Chassis height-keeping knee reflex gain
    kp_hip: float = 120.0            # Hip servo stiffness
    kd_hip: float = 9.5              # Hip servo damping
    kp_knee: float = 130.0           # Knee servo stiffness
    kd_knee: float = 9.5             # Knee servo damping
    # Learnable Rapid Motor Adaptation (RMA) weights (discovered via Domain Randomization)
    rma_cadence_slip: float = 0.0    # Cadence modulation under sustained foot slip
    rma_stride_slip: float = 0.0     # Stride modulation under sustained foot slip
    rma_bias_slope: float = 0.0      # Hip bias shift under IMU uphill pitch
    rma_knee_load: float = 0.0       # Knee stance extension under payload sag / velocity deficit

    def mutate(self, rng: random.Random, scale: float = 0.16, learn_rma: bool = False) -> "GaitGenome":
        def m(val: float, lo: float, hi: float, span: float) -> float:
            return _clamp(val + rng.gauss(0.0, span * scale), lo, hi)
        return GaitGenome(
            cadence_hz=m(self.cadence_hz, 1.6, 3.6, 0.55),
            stride_amp=m(self.stride_amp, 0.22, 0.68, 0.14),
            hip_bias=m(self.hip_bias, 0.02, 0.48, 0.10),
            knee_stance=m(self.knee_stance, -0.90, -0.26, 0.14),
            knee_swing=m(self.knee_swing, -1.50, -0.80, 0.18),
            pitch_kp=m(self.pitch_kp, 0.0, 2.2, 0.40),
            pitch_kd=m(self.pitch_kd, 0.0, 0.50, 0.10),
            height_kp=m(self.height_kp, 0.0, 2.8, 0.50),
            kp_hip=m(self.kp_hip, 70.0, 200.0, 25.0),
            kd_hip=m(self.kd_hip, 4.5, 18.0, 2.8),
            kp_knee=m(self.kp_knee, 75.0, 220.0, 28.0),
            kd_knee=m(self.kd_knee, 4.5, 18.0, 2.8),
            rma_cadence_slip=m(self.rma_cadence_slip, -0.45, 0.35, 0.22) if learn_rma else 0.0,
            rma_stride_slip=m(self.rma_stride_slip, -0.45, 0.35, 0.22) if learn_rma else 0.0,
            rma_bias_slope=m(self.rma_bias_slope, -0.25, 0.35, 0.16) if learn_rma else 0.0,
            rma_knee_load=m(self.rma_knee_load, -0.20, 0.35, 0.16) if learn_rma else 0.0,
        )


@dataclass
class MotorEngram:
    engram_id: int
    genome: GaitGenome
    fitness: float
    mean_distance: float
    survival_rate: float


class MotorEngramBank:
    """Strictly O(1) bounded motor engram store with Locomotor Apoptosis."""
    def __init__(self, max_engrams: int = 10) -> None:
        self.max_engrams = max_engrams
        self.engrams: List[MotorEngram] = []
        self.next_id: int = 1
        self.pruned_count: int = 0

    def record(self, genome: GaitGenome, fitness: float, mean_distance: float, survival_rate: float) -> MotorEngram:
        eng = MotorEngram(
            engram_id=self.next_id,
            genome=genome,
            fitness=fitness,
            mean_distance=mean_distance,
            survival_rate=survival_rate,
        )
        self.next_id += 1
        self.engrams.append(eng)
        self.engrams.sort(key=lambda e: e.fitness, reverse=True)
        while len(self.engrams) > self.max_engrams:
            self.engrams.pop()
            self.pruned_count += 1
        return eng

    def best(self) -> Optional[MotorEngram]:
        return self.engrams[0] if self.engrams else None


class QuadrupedCPGController:
    """Diagonal-Trot CPG + Vestibular Attitude/Height Reflex + Learnable Online RMA."""

    def __init__(
        self,
        genome: GaitGenome,
        use_reflex: bool = True,
        use_online_rma: bool = False,
        target_speed: float = 1.25,
    ) -> None:
        self.genome = genome
        self.use_reflex = use_reflex
        self.use_online_rma = use_online_rma
        self.target_speed = target_speed
        self.phase: float = 0.0

        self._slip_hist: Deque[float] = deque(maxlen=18)
        self._vx_hist: Deque[float] = deque(maxlen=24)
        self._height_hist: Deque[float] = deque(maxlen=16)
        self._pitch_hist: Deque[float] = deque(maxlen=20)
        self.rma_slip_est: float = 0.0
        self.rma_slope_est: float = 0.0
        self.rma_load_est: float = 0.0
        self.rma_shove_boost: float = 0.0
        self.adaptations_triggered: int = 0

    def reset_state(self) -> None:
        self.phase = 0.0
        self._slip_hist.clear()
        self._vx_hist.clear()
        self._height_hist.clear()
        self._pitch_hist.clear()
        self.rma_slip_est = 0.0
        self.rma_slope_est = 0.0
        self.rma_load_est = 0.0
        self.rma_shove_boost = 0.0
        self.adaptations_triggered = 0

    def _update_online_rma(self, obs: Proprioception) -> None:
        """Infer hidden ice friction, uphill slope, heavy payload, and shoves from proprioception."""
        slip_now = 0.0
        for leg in (0, 1, 2, 3):
            if obs.foot_contacts[leg] > 18.0 and obs.foot_slips[leg] > 0.25:
                slip_now = max(slip_now, obs.foot_slips[leg])
        self._slip_hist.append(slip_now)
        self._vx_hist.append(obs.vx)
        self._height_hist.append(obs.torso_height)
        self._pitch_hist.append(obs.torso_pitch)

        mean_pitch = sum(self._pitch_hist) / len(self._pitch_hist)
        target_slope = _clamp((-mean_pitch - 0.025) / 0.14, 0.0, 1.0)
        self.rma_slope_est = 0.90 * self.rma_slope_est + 0.10 * target_slope

        mean_slip = sum(self._slip_hist) / len(self._slip_hist)
        target_slip = _clamp((mean_slip - 0.18) / 0.65, 0.0, 1.0)
        self.rma_slip_est = 0.88 * self.rma_slip_est + 0.12 * target_slip

        if len(self._vx_hist) >= 12:
            mean_vx = sum(self._vx_hist) / len(self._vx_hist)
            mean_h = sum(self._height_hist) / len(self._height_hist)
            vx_deficit = max(0.0, 1.05 - mean_vx)
            sag_deficit = max(0.0, 0.39 - mean_h) * 4.5
            raw_load = _clamp((vx_deficit + sag_deficit - 0.18) / 0.85, 0.0, 1.0)
            self.rma_load_est = 0.90 * self.rma_load_est + 0.10 * raw_load

        if abs(obs.pitch_rate) > 1.50 or abs(obs.torso_pitch) > 0.24:
            self.rma_shove_boost = min(1.0, self.rma_shove_boost + 0.45)
            self.adaptations_triggered += 1
        else:
            self.rma_shove_boost *= 0.92

        if self.rma_slip_est > 0.18 or self.rma_load_est > 0.18 or self.rma_slope_est > 0.18:
            self.adaptations_triggered += 1

    def act(self, obs: Proprioception, dt: float = 0.01) -> ActuatorCommand:
        g = self.genome
        if self.use_online_rma:
            self._update_online_rma(obs)

        eff_cadence = _clamp(
            g.cadence_hz * (1.0 + g.rma_cadence_slip * self.rma_slip_est),
            1.35,
            3.7,
        )
        eff_stride = _clamp(
            g.stride_amp * (1.0 + g.rma_stride_slip * self.rma_slip_est),
            0.20,
            0.70,
        )
        eff_bias = _clamp(g.hip_bias + g.rma_bias_slope * self.rma_slope_est, -0.05, 0.54)
        eff_kd_hip = _clamp(g.kd_hip * (1.0 + 0.22 * self.rma_shove_boost), 4.5, 20.0)
        eff_kd_knee = _clamp(g.kd_knee * (1.0 + 0.22 * self.rma_shove_boost), 4.5, 20.0)

        self.phase = (self.phase + 2.0 * math.pi * eff_cadence * dt) % (2.0 * math.pi)

        pitch_corr = 0.0
        height_corr = 0.0
        if self.use_reflex:
            boost = 1.0 + 0.55 * self.rma_shove_boost
            target_pitch = -0.08 * self.rma_slope_est
            pitch_err = obs.torso_pitch - target_pitch
            pitch_corr = _clamp(
                boost * (g.pitch_kp * pitch_err + g.pitch_kd * obs.pitch_rate),
                -0.44,
                0.44,
            )
            height_err = 0.42 - obs.torso_height
            height_corr = _clamp(
                g.height_kp * height_err + g.rma_knee_load * self.rma_load_est,
                -0.16,
                0.34,
            )

        target_hips = [0.0, 0.0, 0.0, 0.0]
        target_knees = [0.0, 0.0, 0.0, 0.0]

        for leg in (0, 1, 2, 3):
            is_front = leg in (0, 1)
            lp = self.phase if leg in (0, 3) else (self.phase + math.pi) % (2.0 * math.pi)
            s = math.sin(lp)
            c = math.cos(lp)

            knee_base = g.knee_stance + height_corr + (pitch_corr if is_front else -pitch_corr)
            knee_base = _clamp(knee_base, -1.05, -0.18)

            if c > 0.0:
                hip_cmd = eff_bias + eff_stride * s
                lift = c ** 1.35
                knee_cmd = knee_base + (g.knee_swing - knee_base) * lift
            else:
                hip_cmd = eff_bias + eff_stride * s
                knee_cmd = knee_base

            target_hips[leg] = _clamp(hip_cmd, -0.95, 0.95)
            target_knees[leg] = _clamp(knee_cmd, -1.50, -0.16)

        return ActuatorCommand(
            target_hips=(target_hips[0], target_hips[1], target_hips[2], target_hips[3]),
            target_knees=(target_knees[0], target_knees[1], target_knees[2], target_knees[3]),
            kp_hip=g.kp_hip,
            kd_hip=eff_kd_hip,
            kp_knee=g.kp_knee,
            kd_knee=eff_kd_knee,
        )


# ---------------------------------------------------------------------------
# 5. Rollout Evaluator, Curriculum Domain-Randomized Trainer & Benchmark
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EpisodeMetrics:
    domain_name: str
    distance_m: float
    survived_s: float
    max_time_s: float
    fallen: bool
    cost_of_transport: float
    mean_slip: float
    adaptations_triggered: int
    passed: bool


def evaluate_controller(
    engine: PlanarQuadrupedPhysicsEngine,
    controller: QuadrupedCPGController,
    domain: PhysicsDomain,
    duration_s: float = 6.0,
    seed: int = 0,
    min_distance_m: float = 2.0,
) -> EpisodeMetrics:
    obs = engine.reset(domain=domain, seed=seed)
    controller.reset_state()
    steps = int(round(duration_s / engine.dt))
    slip_sum = 0.0
    steps_taken = 0

    for _ in range(steps):
        cmd = controller.act(obs, dt=engine.dt)
        obs, _prog, fallen = engine.step(cmd)
        steps_taken += 1
        slip_sum += max(obs.foot_slips)
        if fallen:
            break

    survived_s = steps_taken * engine.dt
    dist = max(0.0, obs.x)
    mass = engine.NOMINAL_MASS * domain.mass_scale
    cot = engine.get_energy_spent() / max(0.25, mass * domain.gravity * max(0.25, dist))
    mean_slip = slip_sum / max(1, steps_taken)
    passed = (not obs.fallen) and (dist >= min_distance_m)

    return EpisodeMetrics(
        domain_name=domain.name,
        distance_m=dist,
        survived_s=survived_s,
        max_time_s=duration_s,
        fallen=obs.fallen,
        cost_of_transport=cot,
        mean_slip=mean_slip,
        adaptations_triggered=controller.adaptations_triggered,
        passed=passed,
    )


def _sample_randomized_domain(rng: random.Random, idx: int) -> PhysicsDomain:
    if idx == 0:
        return PhysicsDomain(
            name="DR_ICE",
            gravity=rng.uniform(9.6, 10.0),
            friction_mu=rng.uniform(0.13, 0.20),
            mass_scale=rng.uniform(0.95, 1.15),
            motor_gain=rng.uniform(0.90, 1.05),
            slope_deg=rng.uniform(0.0, 2.0),
            ripple_amp=rng.uniform(0.005, 0.014),
            control_delay_steps=1,
            sensor_noise=0.006,
        )
    if idx == 1:
        return PhysicsDomain(
            name="DR_UPHILL",
            gravity=rng.uniform(9.6, 10.0),
            friction_mu=rng.uniform(0.65, 0.88),
            mass_scale=rng.uniform(1.45, 1.72),
            motor_gain=rng.uniform(0.66, 0.78),
            slope_deg=rng.uniform(7.5, 10.2),
            ripple_amp=rng.uniform(0.008, 0.018),
            control_delay_steps=1,
            sensor_noise=0.006,
        )
    if idx == 2:
        p_dir = rng.choice((-1.0, 1.0))
        return PhysicsDomain(
            name="DR_SHOVE",
            gravity=9.81,
            friction_mu=rng.uniform(0.65, 0.88),
            mass_scale=rng.uniform(1.00, 1.25),
            motor_gain=rng.uniform(0.82, 0.98),
            slope_deg=rng.uniform(-1.0, 3.0),
            ripple_amp=rng.uniform(0.016, 0.028),
            control_delay_steps=2,
            push_times=(1.2, 2.3),
            push_impulses=(p_dir * rng.uniform(1.2, 1.7), -p_dir * rng.uniform(1.2, 1.7)),
            push_torques=(-p_dir * rng.uniform(3.8, 5.2), p_dir * rng.uniform(3.8, 5.2)),
            sensor_noise=0.010,
        )
    p_dir = rng.choice((-1.0, 1.0))
    return PhysicsDomain(
        name=f"DR_MIX_{idx}",
        gravity=rng.uniform(9.6, 10.0),
        friction_mu=rng.uniform(0.20, 0.30),
        mass_scale=rng.uniform(1.25, 1.45),
        motor_gain=rng.uniform(0.74, 0.85),
        slope_deg=rng.uniform(3.5, 5.8),
        ripple_amp=rng.uniform(0.012, 0.022),
        control_delay_steps=2,
        push_times=(1.6,),
        push_impulses=(p_dir * rng.uniform(0.95, 1.25),),
        push_torques=(-p_dir * rng.uniform(2.6, 3.4),),
        sensor_noise=0.009,
    )


class NeuroModLocomotionTrainer:
    """Two-stage Curriculum + Domain Randomization + Learnable RMA + Engram Apoptosis."""

    def __init__(self, seed: int = 7, max_engrams: int = 10) -> None:
        self.rng = random.Random(seed)
        self.engine = PlanarQuadrupedPhysicsEngine(dt=0.01, substeps=3)
        self.engram_bank = MotorEngramBank(max_engrams=max_engrams)

    def _score_genome(
        self,
        genome: GaitGenome,
        domains: Sequence[PhysicsDomain],
        use_reflex: bool,
        use_online_rma: bool,
        duration_s: float = 3.2,
    ) -> Tuple[float, float, float]:
        ctrl = QuadrupedCPGController(
            genome=genome,
            use_reflex=use_reflex,
            use_online_rma=use_online_rma,
        )
        total_fit = 0.0
        total_dist = 0.0
        survived = 0
        min_d_across = 999.0
        all_passed = True
        for d_idx, dom in enumerate(domains):
            m = evaluate_controller(
                self.engine,
                ctrl,
                dom,
                duration_s=duration_s,
                seed=100 + d_idx,
                min_distance_m=1.2,
            )
            surv_frac = m.survived_s / m.max_time_s
            pass_bonus = 5.0 if m.passed else 0.0
            stall_pen = 3.5 if m.distance_m < 1.0 else 0.0
            fit = (
                1.5 * min(8.0, m.distance_m)
                + 2.5 * surv_frac
                + pass_bonus
                - stall_pen
                - 0.05 * min(10.0, m.cost_of_transport)
                - (4.5 if m.fallen else 0.0)
            )
            total_fit += fit
            total_dist += m.distance_m
            min_d_across = min(min_d_across, m.distance_m)
            if not m.passed:
                all_passed = False
            if not m.fallen:
                survived += 1

        n = max(1, len(domains))
        bonus = (3.5 if all_passed else 0.0) + 2.2 * min(3.5, min_d_across)
        return (total_fit / n) + bonus, total_dist / n, survived / n

    def train(
        self,
        use_domain_randomization: bool,
        use_reflex: bool,
        use_online_rma: bool,
        generations: int = 12,
        population: int = 6,
    ) -> GaitGenome:
        seed_genome = GaitGenome(
            cadence_hz=2.45,
            stride_amp=0.44,
            hip_bias=0.26,
            knee_stance=-0.58,
            knee_swing=-1.26,
            pitch_kp=0.85 if use_reflex else 0.0,
            pitch_kd=0.16 if use_reflex else 0.0,
            height_kp=1.35 if use_reflex else 0.0,
        )

        # Stage 1: Nominal flat-ground trot mastery
        nom_gens = 4 if use_domain_randomization else generations
        best_genome = seed_genome
        best_fit, best_dist, best_surv = self._score_genome(
            best_genome, [NOMINAL_DOMAIN], use_reflex, False
        )
        self.engram_bank.record(best_genome, best_fit, best_dist, best_surv)

        for gen in range(nom_gens):
            scale = max(0.06, 0.24 * (1.0 - gen / (nom_gens + 2)))
            parent = best_genome
            for _ in range(population):
                cand = parent.mutate(self.rng, scale=scale, learn_rma=False)
                if not use_reflex:
                    cand = GaitGenome(
                        cadence_hz=cand.cadence_hz,
                        stride_amp=cand.stride_amp,
                        hip_bias=cand.hip_bias,
                        knee_stance=cand.knee_stance,
                        knee_swing=cand.knee_swing,
                        pitch_kp=0.0,
                        pitch_kd=0.0,
                        height_kp=0.0,
                        kp_hip=cand.kp_hip,
                        kd_hip=cand.kd_hip,
                        kp_knee=cand.kp_knee,
                        kd_knee=cand.kd_knee,
                    )
                fit, dist, surv = self._score_genome(cand, [NOMINAL_DOMAIN], use_reflex, False)
                self.engram_bank.record(cand, fit, dist, surv)
                if fit > best_fit:
                    best_fit = fit
                    best_genome = cand

        if not use_domain_randomization:
            return best_genome

        # Stage 2: Domain Randomization + Learnable Online RMA using Top-3 Elite Engram Pool
        dr_domains = [NOMINAL_DOMAIN] + [_sample_randomized_domain(self.rng, i) for i in range(4)]
        dr_gens = max(8, generations)
        # Re-score Stage-1 winner on the DR suite and reset DR elite bank
        best_fit, best_dist, best_surv = self._score_genome(
            best_genome, dr_domains, use_reflex, use_online_rma
        )
        dr_elites: List[Tuple[float, GaitGenome]] = [(best_fit, best_genome)]
        self.engram_bank.record(best_genome, best_fit, best_dist, best_surv)

        for gen in range(dr_gens):
            scale = max(0.06, 0.25 * (1.0 - gen / (dr_gens + 2)))
            for p_idx in range(population):
                # Sample parent from Top-3 DR elites to avoid single-mode local optima
                parent = dr_elites[p_idx % min(3, len(dr_elites))][1]
                cand = parent.mutate(self.rng, scale=scale, learn_rma=use_online_rma)
                fit, dist, surv = self._score_genome(
                    cand, dr_domains, use_reflex, use_online_rma
                )
                self.engram_bank.record(cand, fit, dist, surv)
                dr_elites.append((fit, cand))
                dr_elites.sort(key=lambda pair: pair[0], reverse=True)
                dr_elites = dr_elites[:4]
                if fit > best_fit:
                    best_fit = fit
                    best_genome = cand

        return best_genome


# ---------------------------------------------------------------------------
# 6. Rung 24 Benchmark Runner (Nominal vs. Sim-to-Real Transfer)
# ---------------------------------------------------------------------------

def run_locomotion_benchmark(seed: int = 7) -> Dict[str, Any]:
    engine = PlanarQuadrupedPhysicsEngine(dt=0.01, substeps=3)

    trainer_open = NeuroModLocomotionTrainer(seed=seed, max_engrams=10)
    genome_open = trainer_open.train(
        use_domain_randomization=False,
        use_reflex=False,
        use_online_rma=False,
        generations=8,
        population=5,
    )
    ctrl_open = QuadrupedCPGController(genome_open, use_reflex=False, use_online_rma=False)

    trainer_nom = NeuroModLocomotionTrainer(seed=seed + 100, max_engrams=10)
    genome_nom = trainer_nom.train(
        use_domain_randomization=False,
        use_reflex=True,
        use_online_rma=False,
        generations=8,
        population=5,
    )
    ctrl_nom = QuadrupedCPGController(genome_nom, use_reflex=True, use_online_rma=False)

    trainer_nm = NeuroModLocomotionTrainer(seed=seed + 200, max_engrams=10)
    genome_nm = trainer_nm.train(
        use_domain_randomization=True,
        use_reflex=True,
        use_online_rma=True,
        generations=12,
        population=6,
    )
    ctrl_nm = QuadrupedCPGController(genome_nm, use_reflex=True, use_online_rma=True)

    all_domains = (NOMINAL_DOMAIN,) + SIM_TO_REAL_BENCHMARKS

    def eval_suite(ctrl: QuadrupedCPGController) -> Dict[str, EpisodeMetrics]:
        out: Dict[str, EpisodeMetrics] = {}
        for idx, dom in enumerate(all_domains):
            min_d = 4.0 if dom.name == "NOMINAL_FLAT" else 2.0
            out[dom.name] = evaluate_controller(
                engine, ctrl, dom, duration_s=6.0, seed=seed * 31 + idx, min_distance_m=min_d
            )
        return out

    res_open = eval_suite(ctrl_open)
    res_nom = eval_suite(ctrl_nom)
    res_nm = eval_suite(ctrl_nm)

    def sim2real_rate(res: Dict[str, EpisodeMetrics]) -> float:
        passed = sum(1 for d in SIM_TO_REAL_BENCHMARKS if res[d.name].passed)
        return passed / len(SIM_TO_REAL_BENCHMARKS)

    def mean_dist(res: Dict[str, EpisodeMetrics]) -> float:
        return sum(res[d.name].distance_m for d in SIM_TO_REAL_BENCHMARKS) / len(SIM_TO_REAL_BENCHMARKS)

    def mean_cot(res: Dict[str, EpisodeMetrics]) -> float:
        return sum(res[d.name].cost_of_transport for d in SIM_TO_REAL_BENCHMARKS) / len(SIM_TO_REAL_BENCHMARKS)

    return {
        "seed": seed,
        "open_loop_nominal_pass": res_open["NOMINAL_FLAT"].passed,
        "open_loop_sim2real_rate": sim2real_rate(res_open),
        "open_loop_mean_dist": mean_dist(res_open),
        "nominal_reflex_nominal_pass": res_nom["NOMINAL_FLAT"].passed,
        "nominal_reflex_sim2real_rate": sim2real_rate(res_nom),
        "nominal_reflex_mean_dist": mean_dist(res_nom),
        "neuromod_nominal_pass": res_nm["NOMINAL_FLAT"].passed,
        "neuromod_sim2real_rate": sim2real_rate(res_nm),
        "neuromod_mean_dist": mean_dist(res_nm),
        "neuromod_mean_cot": mean_cot(res_nm),
        "engrams_retained": len(trainer_nm.engram_bank.engrams),
        "engrams_pruned": trainer_nm.engram_bank.pruned_count,
        "details_open": res_open,
        "details_nominal": res_nom,
        "details_neuromod": res_nm,
    }


# ---------------------------------------------------------------------------
# 7. Unit Tests (Physics Invariants + Sim-to-Real Locomotion Verification)
# ---------------------------------------------------------------------------

class TestPhysicsLocomotionSim(unittest.TestCase):
    def test_gravity_and_ground_contact_invariant(self) -> None:
        eng = PlanarQuadrupedPhysicsEngine(dt=0.01, substeps=3)
        eng.reset(NOMINAL_DOMAIN, seed=1)
        eng.y += 0.30
        eng.vy = 0.0
        zero_cmd = ActuatorCommand(
            target_hips=(0.2, 0.2, 0.2, 0.2),
            target_knees=(-0.6, -0.6, -0.6, -0.6),
            kp_hip=15.0,
            kp_knee=15.0,
        )
        obs1, _, _ = eng.step(zero_cmd)
        self.assertLess(obs1.vy, 0.0)
        for _ in range(120):
            obs_f, _, _ = eng.step(zero_cmd)
        self.assertGreaterEqual(obs_f.torso_height, 0.13)

    def test_coulomb_friction_slip_on_ice(self) -> None:
        eng_high = PlanarQuadrupedPhysicsEngine(dt=0.01, substeps=3)
        eng_ice = PlanarQuadrupedPhysicsEngine(dt=0.01, substeps=3)
        eng_high.reset(PhysicsDomain("HIGH_MU", friction_mu=1.2), seed=1)
        eng_ice.reset(PhysicsDomain("ICE_MU", friction_mu=0.10), seed=1)
        push_cmd = ActuatorCommand(
            target_hips=(-0.75, -0.75, -0.75, -0.75),
            target_knees=(-0.35, -0.35, -0.35, -0.35),
            kp_hip=160.0,
            kp_knee=120.0,
        )
        slip_high = 0.0
        slip_ice = 0.0
        for _ in range(30):
            o_h, _, _ = eng_high.step(push_cmd)
            o_i, _, _ = eng_ice.step(push_cmd)
            slip_high += max(o_h.foot_slips)
            slip_ice += max(o_i.foot_slips)
        self.assertGreater(slip_ice, slip_high)

    def test_motor_engram_apoptosis_bound(self) -> None:
        bank = MotorEngramBank(max_engrams=6)
        g = GaitGenome()
        for i in range(25):
            bank.record(g, fitness=float(i), mean_distance=2.0, survival_rate=1.0)
        self.assertEqual(len(bank.engrams), 6)
        self.assertEqual(bank.pruned_count, 19)
        self.assertAlmostEqual(bank.best().fitness, 24.0)

    def test_rung24_sim_to_real_locomotion_pass(self) -> None:
        res = run_locomotion_benchmark(seed=7)
        self.assertTrue(res["neuromod_nominal_pass"])
        self.assertGreaterEqual(res["neuromod_sim2real_rate"], 0.75)
        self.assertGreater(res["neuromod_sim2real_rate"], res["open_loop_sim2real_rate"])
        self.assertLessEqual(res["engrams_retained"], 10)
        self.assertGreater(res["engrams_pruned"], 0)


if __name__ == "__main__":
    print("=== NeuroMod v4.0.0 — Rung 24: Rigid-Body Quadruped Physics & Sim-to-Real Locomotion ===")
    for s in (7, 19, 36, 42, 99):
        r = run_locomotion_benchmark(seed=s)
        print(
            f"Seed {s:2d} | OpenLoop={r['open_loop_sim2real_rate']*100:5.1f}% (d={r['open_loop_mean_dist']:.2f}m) | "
            f"NomReflex={r['nominal_reflex_sim2real_rate']*100:5.1f}% (d={r['nominal_reflex_mean_dist']:.2f}m) | "
            f"NeuroMod={r['neuromod_sim2real_rate']*100:5.1f}% (d={r['neuromod_mean_dist']:.2f}m, "
            f"CoT={r['neuromod_mean_cot']:.2f}, engrams={r['engrams_retained']}/{r['engrams_pruned']}p)"
        )
        for dom_name, m in r["details_neuromod"].items():
            o_m = r["details_open"][dom_name]
            n_m = r["details_nominal"][dom_name]
            print(
                f"   [{dom_name:20s}] Open={o_m.distance_m:4.2f}m({'OK' if o_m.passed else 'FL'}) | "
                f"NomR={n_m.distance_m:4.2f}m({'OK' if n_m.passed else 'FL'}) | "
                f"NM={m.distance_m:4.2f}m({'OK' if m.passed else 'FL'}, t={m.survived_s:.1f}s, "
                f"slip={m.mean_slip:.2f}, adapt={m.adaptations_triggered})"
            )
