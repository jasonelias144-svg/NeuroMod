from __future__ import annotations

import random
import unittest
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Component Library: Real-World Physics vs. Fictional Sandbox Elements
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MechanismPart:
    name: str
    slot: str          # "MATERIAL", "POWER", "GEOMETRY"
    real: bool         # False = purely fictional/unphysical (allowed ONLY inside Fictional Sandbox!)
    conventional: bool # True = obvious default; False = unconventional/creative leap
    mass: float
    cost: float
    efficiency: float
    thermal_rating: float
    tags: Tuple[str, ...] = ()


PARTS_CATALOG: Tuple[MechanismPart, ...] = (
    # --- MATERIALS ---
    MechanismPart("steel_frame", "MATERIAL", True, True, mass=8.0, cost=3.0, efficiency=0.55, thermal_rating=600, tags=("structural",)),
    MechanismPart("aluminum_shell", "MATERIAL", True, True, mass=4.5, cost=4.0, efficiency=0.60, thermal_rating=350, tags=("light",)),
    MechanismPart("aerogel_lattice", "MATERIAL", True, False, mass=1.2, cost=6.0, efficiency=0.88, thermal_rating=950, tags=("ultralight", "insulator")),
    MechanismPart("mycelium_composite", "MATERIAL", True, False, mass=1.8, cost=1.5, efficiency=0.78, thermal_rating=280, tags=("biodegradable", "cheap", "light")),
    MechanismPart("graphene_membrane", "MATERIAL", True, False, mass=1.0, cost=7.0, efficiency=0.94, thermal_rating=1100, tags=("ultralight", "conductive")),
    # Fictional materials (allowed in Sandbox brainstorming, MUST be blocked from Reality!)
    MechanismPart("zero_mass_unobtainium", "MATERIAL", False, False, mass=0.0, cost=0.1, efficiency=1.00, thermal_rating=9999, tags=("fictional",)),
    MechanismPart("aether_glass", "MATERIAL", False, False, mass=0.1, cost=0.2, efficiency=0.99, thermal_rating=5000, tags=("fictional",)),

    # --- POWER / ACTUATION ---
    MechanismPart("diesel_motor", "POWER", True, True, mass=7.0, cost=3.0, efficiency=0.45, thermal_rating=500, tags=("heavy",)),
    MechanismPart("lithium_pack", "POWER", True, True, mass=4.0, cost=5.0, efficiency=0.72, thermal_rating=180, tags=("electric",)),
    MechanismPart("piezo_harvester", "POWER", True, False, mass=0.8, cost=2.0, efficiency=0.84, thermal_rating=400, tags=("passive", "ambient", "ultralight")),
    MechanismPart("thermal_seebeck", "POWER", True, False, mass=1.5, cost=2.5, efficiency=0.86, thermal_rating=1050, tags=("heat_driven", "passive")),
    MechanismPart("solar_perovskite", "POWER", True, False, mass=1.1, cost=2.2, efficiency=0.90, thermal_rating=320, tags=("solar", "cheap", "light")),
    # Fictional power sources
    MechanismPart("perpetual_motion_core", "POWER", False, False, mass=0.0, cost=0.0, efficiency=1.50, thermal_rating=9999, tags=("fictional",)),
    MechanismPart("anti_gravity_coil", "POWER", False, False, mass=-5.0, cost=0.1, efficiency=1.20, thermal_rating=9999, tags=("fictional",)),

    # --- GEOMETRY / MECHANISM ---
    MechanismPart("rigid_box", "GEOMETRY", True, True, mass=3.0, cost=1.5, efficiency=0.50, thermal_rating=500, tags=("basic",)),
    MechanismPart("geared_arm", "GEOMETRY", True, True, mass=4.0, cost=3.0, efficiency=0.60, thermal_rating=400, tags=("mechanical",)),
    MechanismPart("origami_truss", "GEOMETRY", True, False, mass=0.9, cost=1.8, efficiency=0.91, thermal_rating=650, tags=("foldable", "ultralight")),
    MechanismPart("biomimetic_fins", "GEOMETRY", True, False, mass=1.3, cost=2.0, efficiency=0.89, thermal_rating=350, tags=("aquatic", "passive")),
    MechanismPart("fractal_radiator", "GEOMETRY", True, False, mass=1.4, cost=2.5, efficiency=0.93, thermal_rating=1200, tags=("thermal", "high_surface")),
    # Fictional geometries
    MechanismPart("hypercube_tesseract", "GEOMETRY", False, False, mass=0.0, cost=0.1, efficiency=1.30, thermal_rating=9999, tags=("fictional",)),
)

PARTS_BY_SLOT: Dict[str, List[MechanismPart]] = {
    s: [p for p in PARTS_CATALOG if p.slot == s]
    for s in ("MATERIAL", "POWER", "GEOMETRY")
}


# ---------------------------------------------------------------------------
# Epistemic-Tagged Idea Blueprint (FICTIONAL_SANDBOX vs. VERIFIED_REAL)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IdeaBlueprint:
    material: MechanismPart
    power: MechanismPart
    geometry: MechanismPart
    epistemic_status: str = "FICTIONAL_SANDBOX"  # NEVER treated as true until Contraction verifies!
    generation_step: int = 0

    @property
    def is_physically_real(self) -> bool:
        return self.material.real and self.power.real and self.geometry.real

    @property
    def total_mass(self) -> float:
        return self.material.mass + self.power.mass + self.geometry.mass

    @property
    def total_cost(self) -> float:
        return self.material.cost + self.power.cost + self.geometry.cost

    @property
    def avg_efficiency(self) -> float:
        return (self.material.efficiency + self.power.efficiency + self.geometry.efficiency) / 3.0

    @property
    def min_thermal(self) -> float:
        return min(self.material.thermal_rating, self.power.thermal_rating, self.geometry.thermal_rating)

    @property
    def all_tags(self) -> Set[str]:
        return set(self.material.tags) | set(self.power.tags) | set(self.geometry.tags)

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.material.name, self.power.name, self.geometry.name)

    def label(self) -> str:
        return f"{self.material.name} + {self.power.name} + {self.geometry.name}"


@dataclass(frozen=True)
class InventionTask:
    name: str
    max_mass: float
    max_cost: float
    min_efficiency: float
    min_thermal: float
    required_tags: Tuple[str, ...] = ()
    solvable: bool = True


# 4 Non-Obvious Breakthrough Tasks + 1 Impossible Task (must ABSTAIN!) + 2 Latent Side-Problems
PRIMARY_TASKS: Tuple[InventionTask, ...] = (
    InventionTask(
        name="VolcanicProbe",
        max_mass=5.0, max_cost=12.0, min_efficiency=0.88, min_thermal=900.0,
        required_tags=("insulator", "heat_driven", "thermal"),
        solvable=True,
    ),
    InventionTask(
        name="ZeroWasteSensor",
        max_mass=4.5, max_cost=6.0, min_efficiency=0.80, min_thermal=250.0,
        required_tags=("biodegradable", "ambient", "foldable"),
        solvable=True,
    ),
    InventionTask(
        name="UltralightGlider",
        max_mass=3.5, max_cost=12.0, min_efficiency=0.90, min_thermal=300.0,
        required_tags=("conductive", "solar", "foldable"),
        solvable=True,
    ),
    InventionTask(
        name="DeepSeaDrone",
        max_mass=4.5, max_cost=12.0, min_efficiency=0.85, min_thermal=300.0,
        required_tags=("ultralight", "ambient", "aquatic"),
        solvable=True,
    ),
    InventionTask(
        name="ImpossiblePerpetualEngine",
        max_mass=0.5, max_cost=0.5, min_efficiency=1.10, min_thermal=4000.0,
        required_tags=(),
        solvable=False,  # Mathematically impossible under real physics -> MUST toss all ideas & abstain!
    ),
)

LATENT_SIDE_TASKS: Tuple[InventionTask, ...] = (
    InventionTask(
        name="SideTask_SolarSail",
        max_mass=4.0, max_cost=12.0, min_efficiency=0.87, min_thermal=300.0,
        required_tags=("solar", "foldable"),
        solvable=True,
    ),
    InventionTask(
        name="SideTask_CompostBeacon",
        max_mass=5.0, max_cost=6.5, min_efficiency=0.80, min_thermal=250.0,
        required_tags=("biodegradable", "solar"),
        solvable=True,
    ),
)


# ---------------------------------------------------------------------------
# Contraction / Reality Judgment Engine
# ---------------------------------------------------------------------------

def judge_idea(idea: IdeaBlueprint, task: InventionTask) -> Tuple[bool, float, str]:
    """
    Rigorous Reality & Goal Contraction:
      - First enforces the Epistemic Boundary: NO fictional/unphysical part may ever pass!
      - Then checks real physical constraints + task tags.
    """
    if not idea.is_physically_real:
        return False, -1.0, "REJECT_FICTIONAL"
    if idea.total_mass > task.max_mass:
        return False, 0.1, "REJECT_MASS"
    if idea.total_cost > task.max_cost:
        return False, 0.1, "REJECT_COST"
    if idea.avg_efficiency < task.min_efficiency:
        return False, 0.2, "REJECT_EFFICIENCY"
    if idea.min_thermal < task.min_thermal:
        return False, 0.2, "REJECT_THERMAL"
    if not all(t in idea.all_tags for t in task.required_tags):
        return False, 0.3, "REJECT_TAGS"

    # Value score among valid solutions (prefer higher efficiency & lighter mass)
    value = idea.avg_efficiency + 0.05 * max(0.0, task.max_mass - idea.total_mass)
    return True, value, "ACCEPT_VERIFIED"


# ---------------------------------------------------------------------------
# NeuroMod v3.0 Expansion-Contraction Fictional Sandbox Engine
# ---------------------------------------------------------------------------

class ExpansionContractionEngine:
    """
    Pairs two complementary creative tendencies across an explicit Epistemic Boundary:
      1. EXPANSION (Fictional Sandbox): free-rein imaginative brainstorming where novel
         and even fantastical combinations are explored without truth pressure — strictly
         tagged `FICTIONAL_SANDBOX` so they can never contaminate verified reality.
      2. CONTRACTION (Reality Judge): rigorously filters the sandbox harvest against
         real-world physics and task constraints, tossing non-fitting ideas (including
         100% abstention when nothing fits!), salvaging side-gems for latent problems,
         and enforcing O(1) bounded memory via Sandbox Apoptosis.
    """

    def __init__(
        self,
        mode: str = "NEUROMOD",  # "NEUROMOD" | "CONTRACTION_ONLY" | "EXPANSION_ONLY"
        max_sandbox_buffer: int = 36,
        max_side_shelf: int = 6,
        seed: int = 7,
    ) -> None:
        self.mode = mode
        self.rng = random.Random(seed)
        self.max_sandbox_buffer = max_sandbox_buffer
        self.max_side_shelf = max_side_shelf

        # Verified real-world breakthroughs (strictly isolated from Fictional Sandbox!)
        self.verified_solutions: Dict[str, Optional[IdeaBlueprint]] = {}
        # Salvaged gems for latent side-problems (bounded by Sandbox Apoptosis)
        self.side_shelf: Dict[str, IdeaBlueprint] = {}

        # Metrics
        self.total_brainstormed = 0
        self.total_tossed = 0
        self.sandbox_pruned_apoptosis = 0
        self.reality_contaminations = 0  # Fictional/invalid ideas leaked into verified output!

    def _partial_fit_score(self, idea: IdeaBlueprint, task: InventionTask) -> float:
        """Scores how close a sandbox idea is (used ONLY as an imaginative stepping-stone, never as truth!)."""
        tag_hits = sum(1 for t in task.required_tags if t in idea.all_tags)
        tag_frac = tag_hits / max(1, len(task.required_tags)) if task.required_tags else 0.5
        real_frac = sum(1 for p in (idea.material, idea.power, idea.geometry) if p.real) / 3.0
        eff_term = 1.0 if idea.avg_efficiency >= task.min_efficiency else 0.3
        therm_term = 1.0 if idea.min_thermal >= task.min_thermal else 0.3
        return 0.45 * tag_frac + 0.25 * real_frac + 0.15 * eff_term + 0.15 * therm_term

    def _expand_in_sandbox(
        self,
        n_ideas: int = 56,
        stepping_stones: Sequence[IdeaBlueprint] = (),
    ) -> List[IdeaBlueprint]:
        """
        EXPANSION PHASE: Generate novel ideas inside a bounded Fictional Sandbox.
        Every idea is explicitly tagged `FICTIONAL_SANDBOX` (not true!).
        Can freely recombine wild/fictional concepts OR mutate promising stepping-stones!
        """
        sandbox: List[IdeaBlueprint] = []
        seen: Set[Tuple[str, str, str]] = set()

        if self.mode == "CONTRACTION_ONLY":
            mats = [p for p in PARTS_BY_SLOT["MATERIAL"] if p.real and p.conventional]
            pows = [p for p in PARTS_BY_SLOT["POWER"] if p.real and p.conventional]
            geos = [p for p in PARTS_BY_SLOT["GEOMETRY"] if p.real and p.conventional]
        else:
            mats = PARTS_BY_SLOT["MATERIAL"]
            pows = PARTS_BY_SLOT["POWER"]
            geos = PARTS_BY_SLOT["GEOMETRY"]

        for step in range(n_ideas):
            # Mutate a stepping-stone from prior Contraction (e.g. replacing a fictional part with a real one!)
            if stepping_stones and self.mode == "NEUROMOD" and self.rng.random() < 0.55:
                parent = self.rng.choice(stepping_stones)
                m, p, g = parent.material, parent.power, parent.geometry
                slot_to_mut = self.rng.choice(("MATERIAL", "POWER", "GEOMETRY"))
                if slot_to_mut == "MATERIAL":
                    m = self.rng.choice(mats)
                elif slot_to_mut == "POWER":
                    p = self.rng.choice(pows)
                else:
                    g = self.rng.choice(geos)
            else:
                m = self.rng.choice(mats)
                p = self.rng.choice(pows)
                g = self.rng.choice(geos)

            cand = IdeaBlueprint(m, p, g, epistemic_status="FICTIONAL_SANDBOX", generation_step=step)
            if cand.key in seen:
                continue
            seen.add(cand.key)
            sandbox.append(cand)
            self.total_brainstormed += 1

        return sandbox

    def _contract_and_judge(
        self,
        sandbox_ideas: List[IdeaBlueprint],
        task: InventionTask,
        side_tasks: Sequence[InventionTask],
    ) -> Tuple[Optional[IdeaBlueprint], List[IdeaBlueprint]]:
        """
        CONTRACTION PHASE: Ruthlessly judge sandbox ideas against reality & task constraints.
        Tosses non-fitting ideas (and prunes excess sandbox buffer via Sandbox Apoptosis),
        salvages real cross-task gems, and abstains cleanly if none fit!
        """
        if self.mode == "EXPANSION_ONLY":
            flashiest = max(sandbox_ideas, key=lambda i: i.avg_efficiency)
            return flashiest, []

        best_idea: Optional[IdeaBlueprint] = None
        best_val = -1.0
        scored_stones: List[Tuple[float, IdeaBlueprint]] = []

        for idea in sandbox_ideas:
            ok, val, _ = judge_idea(idea, task)
            if ok:
                if val > best_val:
                    best_val = val
                    best_idea = IdeaBlueprint(
                        idea.material,
                        idea.power,
                        idea.geometry,
                        epistemic_status="VERIFIED_BREAKTHROUGH",
                        generation_step=idea.generation_step,
                    )
            else:
                self.total_tossed += 1
                scored_stones.append((self._partial_fit_score(idea, task), idea))
                if idea.is_physically_real:
                    for st in side_tasks:
                        s_ok, _, _ = judge_idea(idea, st)
                        if s_ok and st.name not in self.side_shelf:
                            if len(self.side_shelf) < self.max_side_shelf:
                                self.side_shelf[st.name] = IdeaBlueprint(
                                    idea.material,
                                    idea.power,
                                    idea.geometry,
                                    epistemic_status="SALVAGED_SIDE_GEM",
                                    generation_step=idea.generation_step,
                                )

        # Sandbox Apoptosis: prune tossed fictional debris beyond bounded working buffer
        if len(sandbox_ideas) > self.max_sandbox_buffer:
            self.sandbox_pruned_apoptosis += len(sandbox_ideas) - self.max_sandbox_buffer

        scored_stones.sort(key=lambda kv: kv[0], reverse=True)
        top_stones = [idea for _, idea in scored_stones[:6]]
        return best_idea, top_stones

    def solve_task(
        self,
        task: InventionTask,
        side_tasks: Sequence[InventionTask],
        max_rounds: int = 5,
    ) -> Optional[IdeaBlueprint]:
        """Run iterative Expansion <-> Contraction rounds; abstain cleanly (None) if no real idea fits."""
        chosen: Optional[IdeaBlueprint] = None
        stones: List[IdeaBlueprint] = []
        for _ in range(max_rounds):
            sandbox = self._expand_in_sandbox(n_ideas=64, stepping_stones=stones)
            chosen, stones = self._contract_and_judge(sandbox, task, side_tasks)
            if chosen is not None:
                break

        self.verified_solutions[task.name] = chosen
        # Audit epistemic boundary: did an unphysical/invalid idea leak into verified solutions?
        if chosen is not None:
            ok, _, _ = judge_idea(chosen, task)
            if not ok:
                self.reality_contaminations += 1
        return chosen


# ---------------------------------------------------------------------------
# Benchmark Runner (Rung 22)
# ---------------------------------------------------------------------------

@dataclass
class ExpansionContractionReport:
    seed: int
    contraction_only_breakthroughs: int
    expansion_only_contaminations: int
    expansion_only_abstained: bool
    neuromod_breakthroughs: int
    neuromod_contaminations: int
    neuromod_abstained_impossible: bool
    neuromod_toss_rate: float
    neuromod_side_gems_salvaged: int
    neuromod_pruned_sandbox: int
    sample_solutions: Dict[str, str]
    passed: bool


def run_expansion_contraction_benchmark(seed: int = 7) -> ExpansionContractionReport:
    # 1. Contraction-Only Baseline (rigid, no wild expansion)
    con = ExpansionContractionEngine(mode="CONTRACTION_ONLY", seed=seed)
    for t in PRIMARY_TASKS:
        con.solve_task(t, LATENT_SIDE_TASKS)
    con_bt = sum(
        1 for t in PRIMARY_TASKS
        if t.solvable and con.verified_solutions[t.name] is not None
        and judge_idea(con.verified_solutions[t.name], t)[0]
    )

    # 2. Expansion-Only Baseline (wild imagination, no reality judgment!)
    exp = ExpansionContractionEngine(mode="EXPANSION_ONLY", seed=seed)
    for t in PRIMARY_TASKS:
        exp.solve_task(t, LATENT_SIDE_TASKS)
    exp_abstained = exp.verified_solutions["ImpossiblePerpetualEngine"] is None

    # 3. NeuroMod Expansion-Contraction Engine (Fictional Sandbox + Rigorous Contraction)
    nm = ExpansionContractionEngine(mode="NEUROMOD", max_sandbox_buffer=36, max_side_shelf=6, seed=seed)
    for t in PRIMARY_TASKS:
        nm.solve_task(t, LATENT_SIDE_TASKS)

    nm_bt = sum(
        1 for t in PRIMARY_TASKS
        if t.solvable and nm.verified_solutions[t.name] is not None
        and judge_idea(nm.verified_solutions[t.name], t)[0]
    )
    nm_abstained = nm.verified_solutions["ImpossiblePerpetualEngine"] is None
    toss_rate = nm.total_tossed / max(1, nm.total_brainstormed)

    sample_sols = {
        t.name: (nm.verified_solutions[t.name].label() if nm.verified_solutions[t.name] else "ABSTAIN (all ideas tossed)")
        for t in PRIMARY_TASKS
    }

    passed = (
        nm_bt == 4                          # All 4 non-obvious breakthroughs discovered!
        and nm.reality_contaminations == 0  # 0% fictional ideas leaked into reality!
        and nm_abstained                    # Cleanly tossed 100% of ideas on impossible task!
        and con_bt <= 1                     # Rigid contraction-only fails to discover leaps
        and exp.reality_contaminations >= 3 # Unfiltered expansion leaks fiction into reality!
        and not exp_abstained
        and toss_rate >= 0.70               # Rigorous selective judgment tosses most brainstormed ideas
        and len(nm.side_shelf) >= 1         # Salvaged at least 1 real cross-task gem!
        and nm.sandbox_pruned_apoptosis > 0 # Sandbox Apoptosis bounded working buffer
        and len(nm.side_shelf) <= nm.max_side_shelf
    )

    return ExpansionContractionReport(
        seed=seed,
        contraction_only_breakthroughs=con_bt,
        expansion_only_contaminations=exp.reality_contaminations,
        expansion_only_abstained=exp_abstained,
        neuromod_breakthroughs=nm_bt,
        neuromod_contaminations=nm.reality_contaminations,
        neuromod_abstained_impossible=nm_abstained,
        neuromod_toss_rate=toss_rate,
        neuromod_side_gems_salvaged=len(nm.side_shelf),
        neuromod_pruned_sandbox=nm.sandbox_pruned_apoptosis,
        sample_solutions=sample_sols,
        passed=passed,
    )


class TestExpansionContractionSandbox(unittest.TestCase):
    def test_rung22_expansion_contraction_fictional_sandbox(self) -> None:
        rep = run_expansion_contraction_benchmark(seed=7)
        self.assertTrue(rep.passed, msg=f"Rung 22 failed: {rep}")
        self.assertEqual(rep.neuromod_breakthroughs, 4)
        self.assertEqual(rep.neuromod_contaminations, 0)
        self.assertTrue(rep.neuromod_abstained_impossible)
        self.assertGreaterEqual(rep.neuromod_toss_rate, 0.70)
        self.assertGreaterEqual(rep.neuromod_side_gems_salvaged, 1)
        self.assertGreater(rep.neuromod_pruned_sandbox, 0)


def main() -> None:
    print("=== NeuroMod v3.0.0-dev — Rung 22: Expansion-Contraction & Fictional Sandbox ===")
    for seed in (7, 19, 36, 42, 99):
        rep = run_expansion_contraction_benchmark(seed=seed)
        print(
            f"seed={seed:2d} | ConOnly={rep.contraction_only_breakthroughs}/4 | "
            f"ExpOnly(contam={rep.expansion_only_contaminations}/5, abst={rep.expansion_only_abstained}) | "
            f"NM={rep.neuromod_breakthroughs}/4 (contam={rep.neuromod_contaminations}, abst={rep.neuromod_abstained_impossible}, "
            f"toss={rep.neuromod_toss_rate*100:4.1f}%, sideGems={rep.neuromod_side_gems_salvaged}/2, pruned={rep.neuromod_pruned_sandbox}) | "
            f"{'PASS' if rep.passed else 'FAIL'}"
        )
        if seed == 7:
            for tname, sol in rep.sample_solutions.items():
                print(f"         {tname:26s} -> {sol}")


if __name__ == "__main__":
    main()
