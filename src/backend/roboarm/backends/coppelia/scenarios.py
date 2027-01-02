"""Pre-made-asset CoppeliaSim scenarios with multi-arm simIK control.

Builds rich lab, industrial assembly, hospital operating theater, pharmacy,
biochemistry, and warehouse scenes by loading CoppeliaSim's bundled pre-made
``.ttt`` base scenes and ``.ttm`` models (robots, tables, conveyors, racks,
monitors, glass partitions, medical mannequin, trays, and workstations) rather
than constructing environments from scratch primitives.

Each arm is driven through CoppeliaSim's built-in ``simIK`` damped-least-squares
inverse-kinematics solver so scripted trajectories work uniformly across Franka
Panda, UR10, KUKA LBR iiwa 7/14, ABB IRB 140, and Kinova Jaco arms.

This module intentionally has zero PyBullet imports so it runs in Coppelia-only
environments and containers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

from ...settings import COPPELIA_ENGINE_DEFAULT as DEFAULT_ENGINE, load_local_env
from .sim import DEFAULT_HOST, DEFAULT_PORT, TIME_STEP_S, engine_code

COPPELIASIM_ROOT_ENV = "ROBOARM_COPPELIASIM_ROOT"
DEFAULT_IK_DAMPING = 0.02
DEFAULT_IK_MAX_ITERATIONS = 100
DEFAULT_IK_TOLERANCE_M = 0.05


@dataclass(frozen=True)
class ArmModelSpec:
    """Catalog metadata for a pre-made CoppeliaSim robotic arm ``.ttm`` model."""

    key: str
    display_name: str
    model_rel_path: str
    dof: int
    nominal_reach_m: float
    is_franka: bool = False
    gripper_rel_path: str | None = None


ARM_CATALOG: dict[str, ArmModelSpec] = {
    "franka_panda": ArmModelSpec(
        key="franka_panda",
        display_name="Franka Emika Panda",
        model_rel_path="models/robots/non-mobile/FrankaEmikaPanda.ttm",
        dof=7,
        nominal_reach_m=0.85,
        is_franka=True,
        gripper_rel_path="models/components/grippers/Franka gripper.ttm",
    ),
    "ur10": ArmModelSpec(
        key="ur10",
        display_name="Universal Robots UR10",
        model_rel_path="models/robots/non-mobile/UR10.ttm",
        dof=6,
        nominal_reach_m=1.30,
        is_franka=False,
    ),
    "kuka_iiwa_7": ArmModelSpec(
        key="kuka_iiwa_7",
        display_name="KUKA LBR iiwa 7 R800",
        model_rel_path="models/robots/non-mobile/KUKA LBR iiwa 7 R800.ttm",
        dof=7,
        nominal_reach_m=0.80,
        is_franka=False,
    ),
    "kuka_iiwa_14": ArmModelSpec(
        key="kuka_iiwa_14",
        display_name="KUKA LBR iiwa 14 R820",
        model_rel_path="models/robots/non-mobile/KUKA LBR iiwa 14 R820.ttm",
        dof=7,
        nominal_reach_m=0.82,
        is_franka=False,
    ),
    "abb_irb140": ArmModelSpec(
        key="abb_irb140",
        display_name="ABB IRB 140",
        model_rel_path="models/robots/non-mobile/ABB IRB 140.ttm",
        dof=6,
        nominal_reach_m=0.81,
        is_franka=False,
    ),
    "jaco": ArmModelSpec(
        key="jaco",
        display_name="Kinova Jaco",
        model_rel_path="models/robots/non-mobile/Jaco arm.ttm",
        dof=6,
        nominal_reach_m=0.90,
        is_franka=False,
    ),
}


@dataclass(frozen=True)
class SceneProp:
    """A pre-made ``.ttm`` environment asset placed into a loaded ``.ttt`` scene."""

    name: str
    model_rel_path: str
    position_xyz_m: tuple[float, float, float]
    orientation_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ArmPlacement:
    """Placement of one IK-enabled robotic arm in a scenario."""

    name: str
    arm_key: str
    base_xyz_m: tuple[float, float, float]
    yaw_rad: float = 0.0


@dataclass(frozen=True)
class ScriptedWaypoint:
    """A scripted IK target offset (relative to the arm's initial tip or base)."""

    label: str
    arm_name: str
    # Offset in metres from the arm's base (dx, dy, dz) in world coordinates.
    offset_from_base_m: tuple[float, float, float]
    settle_steps: int = 4


@dataclass(frozen=True)
class CoppeliaScenarioSpec:
    """Declarative specification for a pre-made-asset CoppeliaSim scenario."""

    name: str
    category: str
    description: str
    base_scene_rel_path: str
    arms: tuple[ArmPlacement, ...]
    props: tuple[SceneProp, ...]
    waypoints: tuple[ScriptedWaypoint, ...]


def _single_arm_robotics_lab() -> CoppeliaScenarioSpec:
    return CoppeliaScenarioSpec(
        name="single_arm_robotics_lab",
        category="lab",
        description=(
            "Single Franka Emika Panda arm inside a pre-made robotics lab scene "
            "with workbench, storage rack, trays, laptop, signal monitor, and webcam."
        ),
        base_scene_rel_path="scenes/workspace.ttt",
        arms=(
            ArmPlacement("lab_panda", "franka_panda", (0.0, 0.0, 0.75), yaw_rad=0.0),
        ),
        props=(
            SceneProp("lab_bench", "models/furniture/tables/customizable table.ttm", (0.25, 0.0, 0.0)),
            SceneProp("storage_rack", "models/furniture/shelves-cupboards-racks/rack.ttm", (-1.10, 0.90, 0.0)),
            SceneProp("intake_tray", "models/equipment/generic tray.ttm", (0.35, -0.25, 0.76)),
            SceneProp("assay_tray", "models/equipment/generic tray.ttm", (0.35, 0.25, 0.76)),
            SceneProp("sample_bowl", "models/household/bowl.ttm", (0.40, -0.22, 0.78)),
            SceneProp("reagent_cup", "models/household/cup.ttm", (0.42, 0.22, 0.78)),
            SceneProp("lab_laptop", "models/office items/laptop.ttm", (-0.35, 0.45, 0.76), (0.0, 0.0, -0.6)),
            SceneProp("vitals_scope", "models/other/signal monitor.ttm", (-0.45, -0.45, 0.76)),
            SceneProp("overhead_cam", "models/other/webcam.ttm", (0.55, 0.0, 1.45), (0.0, 0.8, math.pi)),
            SceneProp("calibration_tag", "models/other/aruco marker.ttm", (0.25, 0.0, 0.76)),
            SceneProp("operator_chair", "models/furniture/chairs/swivel chair.ttm", (-0.85, -0.60, 0.0)),
        ),
        waypoints=(
            ScriptedWaypoint("hover_intake_tray", "lab_panda", (0.32, -0.20, 0.45)),
            ScriptedWaypoint("pick_sample", "lab_panda", (0.35, -0.22, 0.28)),
            ScriptedWaypoint("lift_sample", "lab_panda", (0.32, 0.00, 0.50)),
            ScriptedWaypoint("place_assay_tray", "lab_panda", (0.35, 0.22, 0.30)),
            ScriptedWaypoint("return_standby", "lab_panda", (0.28, 0.00, 0.48)),
        ),
    )


def _dual_arm_industrial_assembly() -> CoppeliaScenarioSpec:
    return CoppeliaScenarioSpec(
        name="dual_arm_industrial_assembly",
        category="assembly",
        description=(
            "Dual-arm industrial assembly cell in a pre-made warehouse scene using "
            "an ABB IRB 140 and a KUKA LBR iiwa 14 R820 (no Franka) with belt conveyor, "
            "assembly bench, safety grid, racks, and operator."
        ),
        base_scene_rel_path="scenes/awsRobomaker/aws_robomaker_warehouse.ttt",
        arms=(
            ArmPlacement("feeder_abb", "abb_irb140", (-0.55, 0.0, 0.75), yaw_rad=0.0),
            ArmPlacement("assembler_kuka", "kuka_iiwa_14", (0.55, 0.0, 0.75), yaw_rad=math.pi),
        ),
        props=(
            SceneProp("assembly_bench", "models/furniture/tables/customizable table.ttm", (0.0, 0.0, 0.0)),
            SceneProp("infeed_conveyor", "models/equipment/conveyors/generic conveyor (belt).ttm", (-1.15, -0.35, 0.0)),
            SceneProp("parts_tray_west", "models/equipment/generic tray.ttm", (-0.25, -0.25, 0.76)),
            SceneProp("parts_tray_east", "models/equipment/generic tray.ttm", (0.25, 0.25, 0.76)),
            SceneProp("parts_rack", "models/furniture/shelves-cupboards-racks/rack.ttm", (1.40, 0.90, 0.0)),
            SceneProp("safety_grid", "models/equipment/panes/pane (grid) 1.0 x 2.0.ttm", (0.0, 1.05, 0.0)),
            SceneProp("cycle_display", "models/other/real time display.ttm", (0.0, 0.85, 1.55)),
            SceneProp("line_operator", "models/people/Working Bill.ttm", (-1.45, 0.85, 0.0)),
        ),
        waypoints=(
            ScriptedWaypoint("abb_approach_conveyor", "feeder_abb", (0.30, -0.22, 0.42)),
            ScriptedWaypoint("kuka_stage_mating_part", "assembler_kuka", (-0.30, 0.20, 0.48)),
            ScriptedWaypoint("abb_present_to_jig", "feeder_abb", (0.42, 0.00, 0.36)),
            ScriptedWaypoint("kuka_align_and_seat", "assembler_kuka", (-0.40, 0.00, 0.42)),
            ScriptedWaypoint("abb_retract", "feeder_abb", (0.28, 0.00, 0.48)),
            ScriptedWaypoint("kuka_retract", "assembler_kuka", (-0.34, 0.00, 0.46)),
        ),
    )


def _hospital_operating_theater() -> CoppeliaScenarioSpec:
    return CoppeliaScenarioSpec(
        name="hospital_operating_theater",
        category="hospital",
        description=(
            "Hospital operating theater built from pre-made assets with a KUKA LBR iiwa 7 "
            "surgical assistant arm, operating table, patient mannequin, vitals monitor, "
            "sterile glass partitions, instrument tray, clinical laptop, and attending surgeon."
        ),
        base_scene_rel_path="scenes/workspace.ttt",
        arms=(
            ArmPlacement("surgical_kuka", "kuka_iiwa_7", (-0.55, -0.35, 0.75), yaw_rad=0.0),
        ),
        props=(
            SceneProp("operating_table", "models/furniture/tables/high table.ttm", (0.35, 0.10, 0.0)),
            SceneProp(
                "patient_mannequin",
                "models/people/mannequin.ttm",
                (0.35, 0.10, 0.92),
                (math.pi / 2.0, 0.0, 0.0),
            ),
            SceneProp("instrument_table", "models/furniture/tables/customizable table.ttm", (-0.55, -0.35, 0.0)),
            SceneProp("sterile_tray", "models/equipment/generic tray.ttm", (-0.20, -0.45, 0.76)),
            SceneProp("vitals_monitor", "models/other/signal monitor.ttm", (0.85, 0.65, 0.85)),
            SceneProp("clinical_console", "models/office items/laptop.ttm", (-0.85, 0.35, 0.76), (0.0, 0.0, -0.5)),
            SceneProp("sterile_glass_north", "models/equipment/panes/pane (glass) 1.0 x 2.0.ttm", (0.0, 1.35, 0.0)),
            SceneProp("sterile_glass_east", "models/equipment/panes/pane (glass) 1.0 x 2.0.ttm", (1.45, 0.20, 0.0), (0.0, 0.0, math.pi / 2.0)),
            SceneProp("attending_surgeon", "models/people/Standing Bill.ttm", (0.35, -0.75, 0.0), (0.0, 0.0, math.pi / 2.0)),
        ),
        waypoints=(
            ScriptedWaypoint("sterile_standby", "surgical_kuka", (0.34, 0.00, 0.46)),
            ScriptedWaypoint("approach_instrument_tray", "surgical_kuka", (0.32, -0.10, 0.36)),
            ScriptedWaypoint("lift_instrument", "surgical_kuka", (0.34, 0.04, 0.46)),
            ScriptedWaypoint("handoff_to_surgeon", "surgical_kuka", (0.44, 0.12, 0.44)),
            ScriptedWaypoint("retract_sterile", "surgical_kuka", (0.34, 0.00, 0.46)),
        ),
    )


def _pharmacy_dispensing_lab() -> CoppeliaScenarioSpec:
    return CoppeliaScenarioSpec(
        name="pharmacy_dispensing_lab",
        category="hospital",
        description=(
            "Automated hospital pharmacy dispensing counter with a Kinova Jaco arm, "
            "medicine cupboard, storage rack, dispensing trays, cups, laptop, and pharmacist."
        ),
        base_scene_rel_path="scenes/workspace.ttt",
        arms=(
            ArmPlacement("dispensing_jaco", "jaco", (0.0, 0.0, 0.75), yaw_rad=0.0),
        ),
        props=(
            SceneProp("dispensing_counter", "models/furniture/tables/customizable table.ttm", (0.0, 0.0, 0.0)),
            SceneProp("medicine_cupboard", "models/furniture/shelves-cupboards-racks/deep cupboard.ttm", (-1.15, 0.80, 0.0)),
            SceneProp("stock_rack", "models/furniture/shelves-cupboards-racks/rack.ttm", (1.15, 0.80, 0.0)),
            SceneProp("prescription_tray", "models/equipment/generic tray.ttm", (0.32, -0.25, 0.76)),
            SceneProp("pickup_tray", "models/equipment/generic tray.ttm", (0.32, 0.25, 0.76)),
            SceneProp("vial_cup_a", "models/household/cup.ttm", (0.32, -0.22, 0.78)),
            SceneProp("vial_cup_b", "models/household/cup.ttm", (0.36, -0.28, 0.78)),
            SceneProp("rx_terminal", "models/office items/laptop.ttm", (-0.40, 0.35, 0.76)),
            SceneProp("pharmacist", "models/people/Sitting Bill.ttm", (-0.90, -0.55, 0.0)),
        ),
        waypoints=(
            ScriptedWaypoint("hover_prescription_tray", "dispensing_jaco", (0.30, -0.22, 0.42)),
            ScriptedWaypoint("grasp_vial_cup", "dispensing_jaco", (0.32, -0.22, 0.26)),
            ScriptedWaypoint("verify_center", "dispensing_jaco", (0.28, 0.00, 0.44)),
            ScriptedWaypoint("deliver_pickup_tray", "dispensing_jaco", (0.32, 0.22, 0.28)),
            ScriptedWaypoint("return_home", "dispensing_jaco", (0.25, 0.00, 0.44)),
        ),
    )


def _biochemistry_dual_arm_lab() -> CoppeliaScenarioSpec:
    return CoppeliaScenarioSpec(
        name="biochemistry_dual_arm_lab",
        category="lab",
        description=(
            "Heterogeneous dual-arm biochemistry bench built on a pre-made fabrication "
            "scene pairing a Franka Panda with a KUKA LBR iiwa 7 behind a glass shield."
        ),
        base_scene_rel_path="scenes/fabricationBlocks.ttt",
        arms=(
            ArmPlacement("prep_panda", "franka_panda", (-0.52, 0.0, 0.75), yaw_rad=0.0),
            ArmPlacement("assay_kuka", "kuka_iiwa_7", (0.52, 0.0, 0.75), yaw_rad=math.pi),
        ),
        props=(
            SceneProp("chem_bench", "models/furniture/tables/customizable table.ttm", (0.0, 0.0, 0.0)),
            SceneProp("fume_shield", "models/equipment/panes/pane (glass) 1.0 x 2.0.ttm", (0.0, -0.65, 0.0)),
            SceneProp("reagent_rack", "models/furniture/shelves-cupboards-racks/rack.ttm", (0.0, 1.10, 0.0)),
            SceneProp("prep_tray", "models/equipment/generic tray.ttm", (-0.20, -0.22, 0.76)),
            SceneProp("assay_tray", "models/equipment/generic tray.ttm", (0.20, 0.22, 0.76)),
            SceneProp("mixing_bowl", "models/household/bowl.ttm", (0.0, 0.0, 0.78)),
            SceneProp("reagent_cup", "models/household/cup.ttm", (-0.22, -0.20, 0.78)),
            SceneProp("analysis_laptop", "models/office items/laptop.ttm", (-0.75, 0.45, 0.76)),
            SceneProp("spectrometer_monitor", "models/other/signal monitor.ttm", (0.75, 0.45, 0.76)),
        ),
        waypoints=(
            ScriptedWaypoint("panda_fetch_reagent", "prep_panda", (0.30, -0.20, 0.34)),
            ScriptedWaypoint("panda_transfer_center", "prep_panda", (0.42, 0.00, 0.44)),
            ScriptedWaypoint("kuka_receive_center", "assay_kuka", (-0.40, 0.00, 0.46)),
            ScriptedWaypoint("kuka_deposit_assay", "assay_kuka", (-0.30, 0.20, 0.36)),
        ),
    )


def _warehouse_ur10_palletizing() -> CoppeliaScenarioSpec:
    return CoppeliaScenarioSpec(
        name="warehouse_ur10_palletizing",
        category="warehouse",
        description=(
            "Single Universal Robots UR10 palletizing cell inside the pre-made AWS "
            "RoboMaker warehouse with belt conveyor, storage rack, basket, and safety grid."
        ),
        base_scene_rel_path="scenes/awsRobomaker/aws_robomaker_warehouse.ttt",
        arms=(
            ArmPlacement("palletizer_ur10", "ur10", (0.0, 0.0, 0.0), yaw_rad=0.0),
        ),
        props=(
            SceneProp("belt_conveyor", "models/equipment/conveyors/generic conveyor (belt).ttm", (0.75, -0.55, 0.0)),
            SceneProp("pallet_basket", "models/household/largeBasket.ttm", (-0.55, 0.55, 0.0)),
            SceneProp("warehouse_rack", "models/furniture/shelves-cupboards-racks/rack.ttm", (-1.35, 1.15, 0.0)),
            SceneProp("staging_tray", "models/equipment/generic tray.ttm", (0.55, 0.45, 0.02)),
            SceneProp("cell_fence", "models/equipment/panes/pane (grid) 1.0 x 2.0.ttm", (0.0, 1.35, 0.0)),
            SceneProp("status_display", "models/other/real time display.ttm", (0.95, 0.95, 1.50)),
        ),
        waypoints=(
            ScriptedWaypoint("ur10_hover_belt", "palletizer_ur10", (0.55, -0.35, 0.70)),
            ScriptedWaypoint("ur10_pick_parcel", "palletizer_ur10", (0.58, -0.38, 0.45)),
            ScriptedWaypoint("ur10_swing_to_basket", "palletizer_ur10", (-0.42, 0.42, 0.72)),
            ScriptedWaypoint("ur10_place_basket", "palletizer_ur10", (-0.45, 0.45, 0.48)),
            ScriptedWaypoint("ur10_home", "palletizer_ur10", (0.35, 0.00, 0.75)),
        ),
    )


_SCENARIO_FACTORIES: dict[str, Any] = {
    "single_arm_robotics_lab": _single_arm_robotics_lab,
    "dual_arm_industrial_assembly": _dual_arm_industrial_assembly,
    "hospital_operating_theater": _hospital_operating_theater,
    "pharmacy_dispensing_lab": _pharmacy_dispensing_lab,
    "biochemistry_dual_arm_lab": _biochemistry_dual_arm_lab,
    "warehouse_ur10_palletizing": _warehouse_ur10_palletizing,
}


def scenario_names() -> tuple[str, ...]:
    """Return all built-in pre-made-asset CoppeliaSim scenario names."""
    return tuple(_SCENARIO_FACTORIES.keys())


def make_scenario(name: str) -> CoppeliaScenarioSpec:
    """Return the declarative ``CoppeliaScenarioSpec`` for ``name``."""
    factory = _SCENARIO_FACTORIES.get(name)
    if factory is None:
        raise ValueError(
            f"Unknown CoppeliaSim scenario {name!r}; expected one of: {', '.join(scenario_names())}"
        )
    return factory()


def validate_scenario(spec: CoppeliaScenarioSpec, *, coppeliasim_root: Path | None = None) -> list[str]:
    """Validate a scenario spec offline (and optionally verify all asset files exist on disk)."""
    errors: list[str] = []
    if not spec.base_scene_rel_path.endswith(".ttt"):
        errors.append(f"base_scene_rel_path must be a .ttt scene file, got {spec.base_scene_rel_path!r}")
    if not spec.arms:
        errors.append("scenario must declare at least one robotic arm")

    arm_names: set[str] = set()
    for arm in spec.arms:
        if arm.name in arm_names:
            errors.append(f"duplicate arm name {arm.name!r}")
        arm_names.add(arm.name)
        if arm.arm_key not in ARM_CATALOG:
            errors.append(f"unknown arm_key {arm.arm_key!r} for arm {arm.name!r}")

    prop_names: set[str] = set()
    for prop in spec.props:
        if prop.name in prop_names:
            errors.append(f"duplicate prop name {prop.name!r}")
        prop_names.add(prop.name)
        if not prop.model_rel_path.endswith(".ttm"):
            errors.append(f"prop {prop.name!r} must reference a .ttm model, got {prop.model_rel_path!r}")

    for wp in spec.waypoints:
        if wp.arm_name not in arm_names:
            errors.append(f"waypoint {wp.label!r} references unknown arm {wp.arm_name!r}")
        if wp.settle_steps < 0:
            errors.append(f"waypoint {wp.label!r} has negative settle_steps={wp.settle_steps}")

    if coppeliasim_root is not None:
        root = Path(coppeliasim_root)
        scene_path = root / spec.base_scene_rel_path
        if not scene_path.is_file():
            errors.append(f"missing base .ttt scene on disk: {scene_path}")
        for arm in spec.arms:
            model = ARM_CATALOG.get(arm.arm_key)
            if model is not None and not (root / model.model_rel_path).is_file():
                errors.append(f"missing arm .ttm model on disk: {root / model.model_rel_path}")
        for prop in spec.props:
            if not (root / prop.model_rel_path).is_file():
                errors.append(f"missing prop .ttm model on disk: {root / prop.model_rel_path}")

    return errors


def resolve_coppeliasim_root(explicit_root: str | Path | None = None) -> Path | None:
    """Locate the local CoppeliaSim installation directory if present."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get(COPPELIASIM_ROOT_ENV)
    if env_root:
        candidates.append(Path(env_root))
    home = Path.home()
    candidates.extend(sorted(home.glob("CoppeliaSim*"), reverse=True))
    candidates.append(Path("/opt/CoppeliaSim"))
    for path in candidates:
        if (path / "scenes").is_dir() and (path / "models").is_dir():
            return path
    return None


class CoppeliaScenarioRunner:
    """Loads a pre-made ``.ttt`` scene, populates ``.ttm`` props and IK arms, and runs scripted trajectories."""

    def __init__(
        self,
        scenario_name: str,
        *,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        physics_engine: str = DEFAULT_ENGINE,
        coppeliasim_root: str | Path | None = None,
        client_factory: Any = None,
    ) -> None:
        load_local_env()
        self.spec = make_scenario(scenario_name)
        errors = validate_scenario(self.spec)
        if errors:
            raise ValueError(f"Invalid scenario {scenario_name!r}: {'; '.join(errors)}")

        self.host = host
        self.port = int(port)
        self.physics_engine = physics_engine
        self._explicit_root = Path(coppeliasim_root) if coppeliasim_root is not None else None
        self._client_factory = client_factory
        self._client: Any = None
        self._sim: Any = None
        self._sim_ik: Any = None
        self._asset_root: Path | None = None
        self._arm_handles: dict[str, dict[str, Any]] = {}
        self._prop_handles: dict[str, int] = {}
        self._closed = False
        self._built = False

        self._connect_and_build()

    def _connect_and_build(self) -> None:
        if self._client_factory is not None:
            self._client = self._client_factory(self.host, self.port)
        else:
            from coppeliasim_zmqremoteapi_client import RemoteAPIClient

            self._client = RemoteAPIClient(host=self.host, port=self.port)
        self._sim = self._client.require("sim")
        self._sim_ik = self._client.require("simIK")

        # Resolve asset root from explicit arg, env, or CoppeliaSim's own app dir.
        root = resolve_coppeliasim_root(self._explicit_root)
        if root is None:
            app_dir = self._sim.getStringParam(self._sim.stringparam_application_path)
            if app_dir:
                root = Path(app_dir)
        if root is None:
            raise RuntimeError("Could not locate CoppeliaSim scenes/models directory.")
        self._asset_root = root

        # Stop any active simulation before loading the pre-made .ttt scene.
        state = self._sim.getSimulationState()
        if state != self._sim.simulation_stopped:
            self._sim.stopSimulation()

        scene_path = str(self._asset_root / self.spec.base_scene_rel_path)
        self._sim.loadScene(scene_path)

        # Configure physics engine and timestep.
        self._sim.setInt32Param(self._sim.intparam_dynamic_engine, engine_code(self.physics_engine))
        self._sim.setFloatParam(self._sim.floatparam_simulation_time_step, TIME_STEP_S)

        # Load pre-made .ttm environment props.
        for prop in self.spec.props:
            handle = self._sim.loadModel(str(self._asset_root / prop.model_rel_path))
            self._sim.setObjectPosition(handle, list(prop.position_xyz_m), -1)
            if any(abs(a) > 1e-9 for a in prop.orientation_rpy_rad):
                self._sim.setObjectOrientation(handle, list(prop.orientation_rpy_rad), -1)
            self._prop_handles[prop.name] = handle

        # Load pre-made .ttm robotic arms and attach simIK solvers.
        for arm in self.spec.arms:
            model = ARM_CATALOG[arm.arm_key]
            base = self._sim.loadModel(str(self._asset_root / model.model_rel_path))
            self._sim.setObjectPosition(base, list(arm.base_xyz_m), -1)
            if abs(arm.yaw_rad) > 1e-9:
                self._sim.setObjectOrientation(base, [0.0, 0.0, float(arm.yaw_rad)], -1)

            joints = list(self._sim.getObjectsInTree(base, self._sim.sceneobject_joint, 0))
            dummies = list(self._sim.getObjectsInTree(base, self._sim.sceneobject_dummy, 0))
            anchor = dummies[-1] if dummies else joints[-1]

            tip = self._sim.createDummy(0.02)
            self._sim.setObjectParent(tip, anchor, False)
            self._sim.setObjectPose(tip, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], anchor)

            target = self._sim.createDummy(0.03)
            tip_pos = list(self._sim.getObjectPosition(tip, -1))
            self._sim.setObjectPosition(target, tip_pos, -1)

            ik_env = self._sim_ik.createEnvironment()
            ik_group = self._sim_ik.createGroup(ik_env)
            self._sim_ik.setGroupCalculation(
                ik_env,
                ik_group,
                self._sim_ik.method_damped_least_squares,
                DEFAULT_IK_DAMPING,
                DEFAULT_IK_MAX_ITERATIONS,
            )
            self._sim_ik.addElementFromScene(
                ik_env,
                ik_group,
                base,
                tip,
                target,
                self._sim_ik.constraint_position,
            )
            self._arm_handles[arm.name] = {
                "arm_key": arm.arm_key,
                "display_name": model.display_name,
                "base": base,
                "base_xyz_m": arm.base_xyz_m,
                "joints": joints,
                "tip": tip,
                "target": target,
                "ik_env": ik_env,
                "ik_group": ik_group,
            }

        self._built = True

    def move_arm_ik(
        self,
        arm_name: str,
        target_xyz_m: tuple[float, float, float],
        *,
        max_step_m: float = 0.04,
    ) -> dict[str, Any]:
        """Solve IK for ``arm_name`` to reach ``target_xyz_m`` via smooth target interpolation."""
        arm = self._arm_handles[arm_name]
        start = list(self._sim.getObjectPosition(arm["tip"], -1))
        goal = [float(v) for v in target_xyz_m]
        dist = math.sqrt(sum((goal[i] - start[i]) ** 2 for i in range(3)))
        substeps = max(1, int(math.ceil(dist / max(max_step_m, 0.01))))
        res = self._sim_ik.result_success
        for step in range(1, substeps + 1):
            alpha = step / substeps
            interp = [start[i] + alpha * (goal[i] - start[i]) for i in range(3)]
            self._sim.setObjectPosition(arm["target"], interp, -1)
            res, _flags, _precision = self._sim_ik.handleGroup(
                arm["ik_env"],
                arm["ik_group"],
                {"syncWorlds": True},
            )
        new_tip = list(self._sim.getObjectPosition(arm["tip"], -1))
        err_m = math.sqrt(sum((new_tip[i] - goal[i]) ** 2 for i in range(3)))
        # Run up to 3 refinement passes on the final goal if DLS needs extra iterations.
        for _ in range(3):
            if res == self._sim_ik.result_success and err_m <= 0.002:
                break
            self._sim.setObjectPosition(arm["target"], goal, -1)
            res, _flags, _precision = self._sim_ik.handleGroup(
                arm["ik_env"],
                arm["ik_group"],
                {"syncWorlds": True},
            )
            new_tip = list(self._sim.getObjectPosition(arm["tip"], -1))
            err_m = math.sqrt(sum((new_tip[i] - goal[i]) ** 2 for i in range(3)))
        return {
            "arm_name": arm_name,
            "arm_key": arm["arm_key"],
            "target_xyz_m": [round(v, 4) for v in goal],
            "achieved_xyz_m": [round(float(v), 4) for v in new_tip],
            "error_cm": round(err_m * 100.0, 3),
            "ik_converged": bool(res == self._sim_ik.result_success and err_m <= DEFAULT_IK_TOLERANCE_M),
        }

    def run_scripted(self) -> list[dict[str, Any]]:
        """Execute all scripted IK waypoints in order and return per-waypoint reports."""
        results: list[dict[str, Any]] = []
        for wp in self.spec.waypoints:
            arm = self._arm_handles[wp.arm_name]
            bx, by, bz = arm["base_xyz_m"]
            dx, dy, dz = wp.offset_from_base_m
            target = (bx + dx, by + dy, bz + dz)
            report = self.move_arm_ik(wp.arm_name, target)
            report["waypoint"] = wp.label
            results.append(report)
        return results

    def save_scene(self, output_path: str | Path) -> str:
        """Save the assembled CoppeliaSim scene as a ``.ttt`` file."""
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        self._sim.saveScene(str(out))
        return str(out)

    def summary(self) -> dict[str, Any]:
        return {
            "scenario": self.spec.name,
            "category": self.spec.category,
            "base_scene": self.spec.base_scene_rel_path,
            "physics_engine": self.physics_engine,
            "arms": {
                name: {
                    "arm_key": info["arm_key"],
                    "display_name": info["display_name"],
                    "joints": len(info["joints"]),
                }
                for name, info in self._arm_handles.items()
            },
            "props_loaded": len(self._prop_handles),
            "waypoints": len(self.spec.waypoints),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for info in self._arm_handles.values():
            try:
                self._sim_ik.eraseEnvironment(info["ik_env"])
            except Exception:
                pass
            try:
                self._sim.removeObjects([info["target"]])
            except Exception:
                pass
        self._arm_handles.clear()
        self._prop_handles.clear()
