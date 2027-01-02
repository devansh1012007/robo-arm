"""Complex dual-arm lab environments for the CoppeliaSim backend.

Defines pure, backend-neutral lab specifications (multiple fixtures, walls,
trays, dividers, specimen objects, and two Franka Panda arm stations) plus a
``CoppeliaLabEnvironment`` builder that constructs and tears down the scene
inside a running CoppeliaSim instance over the ZeroMQ remote API.

This module intentionally has zero PyBullet imports so it runs in Coppelia-only
environments and containers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

from ...constants import COLORS
from ...settings import COPPELIA_ENGINE_DEFAULT as DEFAULT_ENGINE, load_local_env
from .sim import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    OBJECT_MASS_KG,
    PANDA_MODEL_ENV,
    PANDA_MODEL_RELATIVE_PATH,
    TIME_STEP_S,
    _CoppeliaSession,
    engine_code,
)

# Conservative nominal horizontal reach of a Franka Panda arm in metres.
PANDA_NOMINAL_REACH_M = 0.85
DEFAULT_ROOM_FLOOR_Z_M = 0.0
DEFAULT_BENCH_HEIGHT_M = 0.75

_FIXTURE_PALETTE: dict[str, tuple[float, float, float]] = {
    "floor": (0.86, 0.87, 0.89),
    "bench": (0.78, 0.72, 0.63),
    "steel": (0.58, 0.61, 0.65),
    "wall": (0.92, 0.93, 0.95),
    "glass": (0.70, 0.84, 0.92),
    "tray": (0.28, 0.31, 0.36),
    "pad": (0.22, 0.45, 0.38),
    "divider": (0.45, 0.48, 0.54),
    "hazard": (0.88, 0.66, 0.14),
    "bay_blue": (0.22, 0.42, 0.78),
    "bay_red": (0.76, 0.24, 0.24),
    "bay_green": (0.22, 0.62, 0.34),
    "bay_yellow": (0.84, 0.74, 0.20),
    "hood": (0.80, 0.83, 0.86),
    "rack": (0.36, 0.39, 0.44),
}


@dataclass(frozen=True)
class ArmStation:
    """Placement and orientation of one manipulator arm in a lab scene."""

    name: str
    base_xyz_m: tuple[float, float, float]
    yaw_rad: float = 0.0
    reach_m: float = PANDA_NOMINAL_REACH_M


@dataclass(frozen=True)
class LabFixture:
    """Static structural element (bench, wall, tray, divider, bay marker, etc.)."""

    name: str
    center_xyz_m: tuple[float, float, float]
    size_xyz_m: tuple[float, float, float]
    material: str
    respondable: bool = True
    # Supporting/enclosure surfaces (floor, bench, walls, thin pads) are excluded
    # from pairwise solid-fixture overlap checks.
    is_surface_or_enclosure: bool = False


@dataclass(frozen=True)
class LabObject:
    """Dynamic manipulable cuboid object placed on a lab surface."""

    name: str
    color: str
    center_xyz_m: tuple[float, float, float]
    size_xyz_m: tuple[float, float, float] = (0.05, 0.05, 0.06)
    mass_kg: float = OBJECT_MASS_KG


@dataclass(frozen=True)
class LabSpec:
    """Complete declarative specification of a dual-arm CoppeliaSim lab."""

    name: str
    description: str
    arms: tuple[ArmStation, ...]
    fixtures: tuple[LabFixture, ...]
    objects: tuple[LabObject, ...]
    overview_eye_m: tuple[float, float, float]
    overview_target_m: tuple[float, float, float]
    side_eye_m: tuple[float, float, float]
    side_target_m: tuple[float, float, float]
    handoff_zone_m: tuple[float, float, float] | None = None


def _floor_and_bench(
    bench_size: tuple[float, float, float] = (1.80, 1.00, 0.06),
    bench_top_z: float = DEFAULT_BENCH_HEIGHT_M,
) -> tuple[LabFixture, ...]:
    bx, by, bz = bench_size
    bench_center_z = bench_top_z - bz / 2.0
    leg_h = bench_top_z - bz
    leg_z = leg_h / 2.0
    dx = bx / 2.0 - 0.08
    dy = by / 2.0 - 0.08
    return (
        LabFixture(
            "lab_floor",
            (0.0, 0.0, -0.02),
            (5.0, 4.0, 0.04),
            "floor",
            respondable=True,
            is_surface_or_enclosure=True,
        ),
        LabFixture(
            "main_bench",
            (0.0, 0.0, bench_center_z),
            bench_size,
            "bench",
            respondable=True,
            is_surface_or_enclosure=True,
        ),
        LabFixture("bench_leg_nw", (-dx, dy, leg_z), (0.06, 0.06, leg_h), "steel", is_surface_or_enclosure=True),
        LabFixture("bench_leg_ne", (dx, dy, leg_z), (0.06, 0.06, leg_h), "steel", is_surface_or_enclosure=True),
        LabFixture("bench_leg_sw", (-dx, -dy, leg_z), (0.06, 0.06, leg_h), "steel", is_surface_or_enclosure=True),
        LabFixture("bench_leg_se", (dx, -dy, leg_z), (0.06, 0.06, leg_h), "steel", is_surface_or_enclosure=True),
    )


def _dual_arm_handoff_lab() -> LabSpec:
    z = DEFAULT_BENCH_HEIGHT_M
    fixtures = (
        *_floor_and_bench((1.80, 1.00, 0.06), z),
        LabFixture("back_wall", (0.0, 1.25, 1.10), (4.20, 0.08, 2.20), "wall", is_surface_or_enclosure=True),
        LabFixture("handoff_pad", (0.0, 0.0, z + 0.005), (0.28, 0.28, 0.01), "pad", is_surface_or_enclosure=True),
        LabFixture("left_input_tray", (-0.52, -0.28, z + 0.01), (0.30, 0.24, 0.02), "tray", is_surface_or_enclosure=True),
        LabFixture("right_output_tray", (0.52, 0.28, z + 0.01), (0.30, 0.24, 0.02), "tray", is_surface_or_enclosure=True),
        LabFixture("conveyor_rail_n", (0.0, 0.36, z + 0.025), (1.10, 0.04, 0.05), "steel"),
        LabFixture("conveyor_rail_s", (0.0, -0.36, z + 0.025), (1.10, 0.04, 0.05), "steel"),
        LabFixture("safety_strip", (0.0, -0.48, z + 0.002), (1.76, 0.03, 0.004), "hazard", is_surface_or_enclosure=True),
    )
    objects = (
        LabObject("specimen_blue", "blue", (-0.50, -0.26, z + 0.05), (0.05, 0.05, 0.06)),
        LabObject("specimen_red", "red", (-0.42, -0.28, z + 0.055), (0.05, 0.05, 0.07)),
        LabObject("specimen_green", "green", (-0.58, -0.24, z + 0.045), (0.045, 0.045, 0.05)),
        LabObject("handoff_yellow", "yellow", (0.0, 0.0, z + 0.04), (0.05, 0.05, 0.06)),
    )
    arms = (
        ArmStation("left_arm", (-0.52, 0.06, z), yaw_rad=0.0),
        ArmStation("right_arm", (0.52, 0.06, z), yaw_rad=math.pi),
    )
    return LabSpec(
        name="dual_arm_handoff_lab",
        description="Two opposing Panda arms sharing a central handover pad with conveyor rails and input/output trays.",
        arms=arms,
        fixtures=fixtures,
        objects=objects,
        overview_eye_m=(0.0, -1.65, 1.85),
        overview_target_m=(0.0, 0.0, z + 0.12),
        side_eye_m=(1.75, -0.60, 1.35),
        side_target_m=(0.0, 0.0, z + 0.15),
        handoff_zone_m=(0.0, 0.0, z + 0.12),
    )


def _dual_arm_assembly_cell() -> LabSpec:
    z = DEFAULT_BENCH_HEIGHT_M
    fixtures = (
        *_floor_and_bench((2.00, 1.10, 0.06), z),
        LabFixture("back_wall", (0.0, 1.30, 1.10), (4.40, 0.08, 2.20), "wall", is_surface_or_enclosure=True),
        LabFixture("assembly_jig_base", (0.0, -0.05, z + 0.015), (0.34, 0.26, 0.03), "steel", is_surface_or_enclosure=True),
        LabFixture("jig_post_left", (-0.14, -0.05, z + 0.07), (0.04, 0.22, 0.08), "divider"),
        LabFixture("jig_post_right", (0.14, -0.05, z + 0.07), (0.04, 0.22, 0.08), "divider"),
        LabFixture("tool_rack_back", (0.0, 0.42, z + 0.10), (0.80, 0.10, 0.20), "rack"),
        LabFixture("bin_input_left", (-0.68, -0.25, z + 0.01), (0.28, 0.24, 0.02), "bay_blue", is_surface_or_enclosure=True),
        LabFixture("bin_output_right", (0.68, -0.25, z + 0.01), (0.28, 0.24, 0.02), "bay_green", is_surface_or_enclosure=True),
        LabFixture("partition_glass", (0.0, -0.52, z + 0.18), (1.92, 0.015, 0.36), "glass", is_surface_or_enclosure=True),
    )
    objects = (
        LabObject("chassis_blue", "blue", (-0.68, -0.24, z + 0.05), (0.06, 0.06, 0.06)),
        LabObject("bracket_red", "red", (-0.60, -0.31, z + 0.045), (0.04, 0.04, 0.05)),
        LabObject("cap_yellow", "yellow", (0.68, -0.22, z + 0.045), (0.045, 0.045, 0.05)),
        LabObject("core_green", "green", (0.0, -0.05, z + 0.065), (0.05, 0.05, 0.07)),
    )
    arms = (
        ArmStation("arm_a", (-0.42, 0.20, z), yaw_rad=-math.pi / 2),
        ArmStation("arm_b", (0.42, 0.20, z), yaw_rad=-math.pi / 2),
    )
    return LabSpec(
        name="dual_arm_assembly_cell",
        description="Side-by-side dual-arm assembly cell with precision jig, tool rack, component bins, and front safety partition.",
        arms=arms,
        fixtures=fixtures,
        objects=objects,
        overview_eye_m=(0.0, -1.85, 1.95),
        overview_target_m=(0.0, 0.0, z + 0.14),
        side_eye_m=(-1.85, -0.75, 1.35),
        side_target_m=(0.0, 0.0, z + 0.14),
        handoff_zone_m=(0.0, -0.05, z + 0.16),
    )


def _chemistry_bench_lab() -> LabSpec:
    z = DEFAULT_BENCH_HEIGHT_M
    fixtures = (
        *_floor_and_bench((2.10, 1.05, 0.06), z),
        # Fume-hood enclosure back and side panels
        LabFixture("fume_hood_back", (0.0, 0.50, z + 0.45), (2.10, 0.06, 0.90), "hood", is_surface_or_enclosure=True),
        LabFixture("fume_hood_left", (-1.02, 0.0, z + 0.45), (0.06, 1.05, 0.90), "glass", is_surface_or_enclosure=True),
        LabFixture("fume_hood_right", (1.02, 0.0, z + 0.45), (0.06, 1.05, 0.90), "glass", is_surface_or_enclosure=True),
        LabFixture("reagent_shelf", (0.0, 0.34, z + 0.12), (0.90, 0.16, 0.24), "rack"),
        LabFixture("mixing_pad", (0.0, -0.08, z + 0.005), (0.32, 0.26, 0.01), "pad", is_surface_or_enclosure=True),
        LabFixture("sample_tray", (-0.62, -0.22, z + 0.01), (0.28, 0.22, 0.02), "tray", is_surface_or_enclosure=True),
        LabFixture("waste_bin", (0.72, -0.26, z + 0.08), (0.22, 0.22, 0.16), "hazard"),
    )
    objects = (
        LabObject("vial_blue", "blue", (-0.64, -0.20, z + 0.065), (0.04, 0.04, 0.09)),
        LabObject("vial_red", "red", (-0.56, -0.24, z + 0.055), (0.04, 0.04, 0.07)),
        LabObject("cartridge_green", "green", (-0.04, -0.08, z + 0.045), (0.05, 0.05, 0.07)),
        LabObject("beaker_yellow", "yellow", (0.06, -0.08, z + 0.06), (0.05, 0.05, 0.10)),
    )
    arms = (
        ArmStation("prep_arm", (-0.48, 0.04, z), yaw_rad=0.0),
        ArmStation("analysis_arm", (0.48, 0.04, z), yaw_rad=math.pi),
    )
    return LabSpec(
        name="chemistry_bench_lab",
        description="Enclosed dual-arm fume-hood wet lab with reagent shelf, central mixing pad, sample tray, and waste bin.",
        arms=arms,
        fixtures=fixtures,
        objects=objects,
        overview_eye_m=(0.0, -1.90, 1.90),
        overview_target_m=(0.0, 0.0, z + 0.18),
        side_eye_m=(1.55, -1.40, 1.45),
        side_target_m=(0.0, 0.0, z + 0.15),
        handoff_zone_m=(0.0, -0.08, z + 0.15),
    )


def _multi_bay_sorting_lab() -> LabSpec:
    z = DEFAULT_BENCH_HEIGHT_M
    fixtures = (
        *_floor_and_bench((2.20, 1.20, 0.06), z),
        LabFixture("back_wall", (0.0, 1.35, 1.15), (4.60, 0.08, 2.30), "wall", is_surface_or_enclosure=True),
        # Central low divider forces coordinated lift-over or handoff
        LabFixture("center_divider", (0.0, 0.0, z + 0.08), (0.04, 0.62, 0.16), "divider"),
        # Four color-coded sorting bays
        LabFixture("bay_blue", (-0.78, 0.30, z + 0.005), (0.28, 0.24, 0.01), "bay_blue", is_surface_or_enclosure=True),
        LabFixture("bay_red", (-0.78, -0.30, z + 0.005), (0.28, 0.24, 0.01), "bay_red", is_surface_or_enclosure=True),
        LabFixture("bay_green", (0.78, 0.30, z + 0.005), (0.28, 0.24, 0.01), "bay_green", is_surface_or_enclosure=True),
        LabFixture("bay_yellow", (0.78, -0.30, z + 0.005), (0.28, 0.24, 0.01), "bay_yellow", is_surface_or_enclosure=True),
        LabFixture("inspection_plinth", (0.0, 0.44, z + 0.04), (0.28, 0.20, 0.08), "steel"),
    )
    objects = (
        LabObject("item_blue_1", "blue", (-0.28, -0.18, z + 0.03), (0.05, 0.05, 0.06)),
        LabObject("item_red_1", "red", (-0.28, 0.18, z + 0.04), (0.05, 0.05, 0.08)),
        LabObject("item_green_1", "green", (0.28, -0.18, z + 0.035), (0.05, 0.05, 0.07)),
        LabObject("item_yellow_1", "yellow", (0.28, 0.18, z + 0.045), (0.05, 0.05, 0.09)),
        LabObject("item_blue_2", "blue", (0.18, -0.34, z + 0.025), (0.045, 0.045, 0.05)),
        LabObject("item_red_2", "red", (-0.18, 0.34, z + 0.025), (0.045, 0.045, 0.05)),
    )
    arms = (
        ArmStation("west_arm", (-0.48, 0.0, z), yaw_rad=0.0),
        ArmStation("east_arm", (0.48, 0.0, z), yaw_rad=math.pi),
    )
    return LabSpec(
        name="multi_bay_sorting_lab",
        description="Two opposing arms over a central divider with four color-coded sorting bays and an elevated inspection plinth.",
        arms=arms,
        fixtures=fixtures,
        objects=objects,
        overview_eye_m=(0.0, -2.05, 2.05),
        overview_target_m=(0.0, 0.0, z + 0.12),
        side_eye_m=(2.05, -0.45, 1.40),
        side_target_m=(0.0, 0.0, z + 0.12),
        handoff_zone_m=(0.0, 0.0, z + 0.28),
    )


_LAB_BUILDERS = {
    "dual_arm_handoff_lab": _dual_arm_handoff_lab,
    "dual_arm_assembly_cell": _dual_arm_assembly_cell,
    "chemistry_bench_lab": _chemistry_bench_lab,
    "multi_bay_sorting_lab": _multi_bay_sorting_lab,
}


def lab_names() -> tuple[str, ...]:
    """Return the names of all built-in dual-arm lab environments."""
    return tuple(_LAB_BUILDERS)


def make_lab(name: str = "dual_arm_handoff_lab") -> LabSpec:
    """Return a built-in ``LabSpec`` by name."""
    if name not in _LAB_BUILDERS:
        raise ValueError(f"unknown lab {name!r}; choose from {', '.join(_LAB_BUILDERS)}")
    return _LAB_BUILDERS[name]()


def arm_base_separation_m(spec: LabSpec) -> float:
    """Return the horizontal base-to-base distance between the first two arms."""
    if len(spec.arms) < 2:
        raise ValueError(f"lab {spec.name!r} defines fewer than 2 arms")
    ax, ay, _ = spec.arms[0].base_xyz_m
    bx, by, _ = spec.arms[1].base_xyz_m
    return math.hypot(ax - bx, ay - by)


def shared_workspace_overlap(spec: LabSpec) -> bool:
    """Return True if the first two arms' horizontal reach envelopes overlap."""
    if len(spec.arms) < 2:
        return False
    combined_reach = spec.arms[0].reach_m + spec.arms[1].reach_m
    return arm_base_separation_m(spec) < combined_reach


def _aabb_overlap(
    pos_a: tuple[float, float, float],
    size_a: tuple[float, float, float],
    pos_b: tuple[float, float, float],
    size_b: tuple[float, float, float],
    eps: float = 1e-6,
) -> bool:
    return all(
        abs(pos_a[i] - pos_b[i]) < (size_a[i] + size_b[i]) / 2.0 - eps
        for i in range(3)
    )


def validate_lab(spec: LabSpec) -> list[str]:
    """Validate geometry, identifiers, materials, and dual-arm reachability.

    Returns a list of human-readable error strings (empty means valid).
    """
    errors: list[str] = []
    if len(spec.arms) < 2:
        errors.append(f"expected at least 2 arms, got {len(spec.arms)}")

    arm_names: set[str] = set()
    for arm in spec.arms:
        if arm.name in arm_names:
            errors.append(f"duplicate arm name: {arm.name!r}")
        arm_names.add(arm.name)
        if not all(math.isfinite(v) for v in (*arm.base_xyz_m, arm.yaw_rad, arm.reach_m)):
            errors.append(f"arm {arm.name!r} has non-finite coordinates or reach")
        if arm.reach_m <= 0:
            errors.append(f"arm {arm.name!r} reach_m must be positive")

    if len(spec.arms) >= 2:
        sep = arm_base_separation_m(spec)
        if sep < 0.35:
            errors.append(f"arms are too close together ({sep:.3f} m < 0.350 m)")
        if not shared_workspace_overlap(spec):
            errors.append(f"arms do not share workspace overlap (separation={sep:.3f} m)")

    seen_ids: set[str] = set()
    solid_fixtures: list[LabFixture] = []
    for fix in spec.fixtures:
        if fix.name in seen_ids:
            errors.append(f"duplicate fixture name: {fix.name!r}")
        seen_ids.add(fix.name)
        if fix.material not in _FIXTURE_PALETTE:
            errors.append(f"fixture {fix.name!r} uses unknown material {fix.material!r}")
        if not all(math.isfinite(v) and v > 0 for v in fix.size_xyz_m):
            errors.append(f"fixture {fix.name!r} must have positive finite size")
        if not all(math.isfinite(v) for v in fix.center_xyz_m):
            errors.append(f"fixture {fix.name!r} has non-finite center")
        if not fix.is_surface_or_enclosure:
            solid_fixtures.append(fix)

    for i in range(len(solid_fixtures)):
        for j in range(i + 1, len(solid_fixtures)):
            a, b = solid_fixtures[i], solid_fixtures[j]
            if _aabb_overlap(a.center_xyz_m, a.size_xyz_m, b.center_xyz_m, b.size_xyz_m):
                errors.append(f"solid fixtures overlap: {a.name!r} and {b.name!r}")

    for obj in spec.objects:
        if obj.name in seen_ids:
            errors.append(f"duplicate object name: {obj.name!r}")
        seen_ids.add(obj.name)
        if obj.color not in COLORS:
            errors.append(f"object {obj.name!r} uses unknown color {obj.color!r}")
        if not all(math.isfinite(v) and v > 0 for v in obj.size_xyz_m):
            errors.append(f"object {obj.name!r} must have positive finite size")
        if not math.isfinite(obj.mass_kg) or obj.mass_kg <= 0:
            errors.append(f"object {obj.name!r} mass_kg must be positive finite")
        for fix in solid_fixtures:
            if _aabb_overlap(obj.center_xyz_m, obj.size_xyz_m, fix.center_xyz_m, fix.size_xyz_m):
                errors.append(f"object {obj.name!r} overlaps solid fixture {fix.name!r}")

    for i in range(len(spec.objects)):
        for j in range(i + 1, len(spec.objects)):
            a, b = spec.objects[i], spec.objects[j]
            if _aabb_overlap(a.center_xyz_m, a.size_xyz_m, b.center_xyz_m, b.size_xyz_m):
                errors.append(f"objects overlap: {a.name!r} and {b.name!r}")

    return errors


class CoppeliaLabEnvironment:
    """Builds and manages a multi-fixture dual-arm lab scene in CoppeliaSim."""

    def __init__(
        self,
        spec: LabSpec | str = "dual_arm_handoff_lab",
        *,
        client=None,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        physics_engine: str = DEFAULT_ENGINE,
        panda_model: str = "",
        load_arms: bool = True,
        camera_size: tuple[int, int] = (320, 240),
    ) -> None:
        self.spec = make_lab(spec) if isinstance(spec, str) else spec
        errors = validate_lab(self.spec)
        if errors:
            raise ValueError(f"invalid lab {self.spec.name!r}: " + "; ".join(errors))
        self.physics_engine = physics_engine
        self._panda_model = panda_model
        self._load_arms = load_arms
        self._camera_size = camera_size
        self._session = _CoppeliaSession(client=client, host=host, port=port)
        self._created_handles: list[int] = []
        self.fixture_handles: dict[str, int] = {}
        self.object_handles: dict[str, int] = {}
        self.arm_handles: dict[str, int] = {}
        self.overview_camera: int | None = None
        self.side_camera: int | None = None
        self._closed = False
        try:
            self._build()
        except Exception:
            self.close()
            raise

    def _track(self, handle: int) -> int:
        if handle not in self._created_handles:
            self._created_handles.append(handle)
        return handle

    def _resolve_panda_model_path(self) -> str:
        load_local_env()
        path = (self._panda_model or os.environ.get(PANDA_MODEL_ENV, "")).strip()
        if not path:
            app_path = self._session.string_param("stringparam_application_path")
            base = os.path.dirname(app_path) if os.path.isfile(app_path) else app_path
            path = os.path.join(base, PANDA_MODEL_RELATIVE_PATH)
        if not os.path.isfile(path):
            raise RuntimeError(
                f"Franka Emika Panda model not found at {path!r}; pass panda_model= or set "
                f"{PANDA_MODEL_ENV} to FrankaEmikaPanda.ttm"
            )
        return path

    def _build(self) -> None:
        session = self._session
        session.connect()
        session.stop_and_wait()
        expected_engine = engine_code(self.physics_engine)
        session.set_engine(expected_engine)
        actual_engine = session.engine_code()
        if actual_engine != expected_engine:
            raise RuntimeError(
                f"CoppeliaSim refused physics engine {self.physics_engine!r} "
                f"(requested {expected_engine}, active {actual_engine})"
            )
        session.set_gravity((0.0, 0.0, -9.81))
        session.set_time_step(TIME_STEP_S)

        for fix in self.spec.fixtures:
            handle = session.create_cuboid(
                fix.size_xyz_m,
                _FIXTURE_PALETTE[fix.material],
                static=True,
                respondable=fix.respondable,
                alias=f"lab_{fix.name}",
                track=self._track,
            )
            session.set_object_position(handle, fix.center_xyz_m)
            self.fixture_handles[fix.name] = handle

        for obj in self.spec.objects:
            handle = session.create_cuboid(
                obj.size_xyz_m,
                COLORS[obj.color][0][:3],
                static=False,
                respondable=True,
                mass=obj.mass_kg,
                alias=f"obj_{obj.name}",
                track=self._track,
            )
            session.set_object_position(handle, obj.center_xyz_m)
            self.object_handles[obj.name] = handle

        if self._load_arms:
            model_path = self._resolve_panda_model_path()
            for arm in self.spec.arms:
                handle = session.load_model(model_path)
                session.set_object_position(handle, arm.base_xyz_m)
                session.set_object_orientation(handle, (0.0, 0.0, arm.yaw_rad))
                self.arm_handles[arm.name] = handle

        width, height = self._camera_size
        self.overview_camera = session.create_vision_sensor(
            width, height, 0.05, 8.0, 60.0, alias="lab_overview_cam", track=self._track
        )
        self.side_camera = session.create_vision_sensor(
            width, height, 0.05, 8.0, 60.0, alias="lab_side_cam", track=self._track
        )
        session.set_object_position(self.overview_camera, self.spec.overview_eye_m)
        session.set_object_position(self.side_camera, self.spec.side_eye_m)
        session.set_stepping()
        session.start_simulation()

    def step(self, count: int = 1) -> None:
        """Advance the lab simulation by ``count`` synchronous steps."""
        if self._closed:
            raise RuntimeError("CoppeliaLabEnvironment is closed")
        for _ in range(count):
            self._session.step()

    def capture_overview(self) -> Any:
        """Capture an RGB frame from the overhead lab vision sensor."""
        if self._closed or self.overview_camera is None:
            raise RuntimeError("overview camera unavailable")
        return self._session.vision_image(self.overview_camera)

    def summary(self) -> dict[str, Any]:
        """Return a structured summary of the built lab scene."""
        return {
            "lab": self.spec.name,
            "description": self.spec.description,
            "arms": list(self.arm_handles.keys()) or [a.name for a in self.spec.arms],
            "arm_count": len(self.spec.arms),
            "fixture_count": len(self.spec.fixtures),
            "object_count": len(self.spec.objects),
            "arm_separation_m": round(arm_base_separation_m(self.spec), 3),
            "shared_workspace_overlap": shared_workspace_overlap(self.spec),
            "handoff_zone_m": self.spec.handoff_zone_m,
            "physics_engine": self.physics_engine,
        }

    def close(self) -> None:
        """Stop simulation, remove created objects, and close the ZMQ session."""
        if self._closed:
            return
        self._closed = True
        try:
            self._session.stop_and_wait()
        except Exception:
            pass
        for arm_handle in list(self.arm_handles.values()):
            try:
                self._session.remove_model(arm_handle)
            except Exception:
                pass
        self.arm_handles.clear()
        if self._created_handles:
            try:
                self._session.remove_objects(list(reversed(self._created_handles)))
            except Exception:
                pass
            self._created_handles.clear()
        self._session.close()

    def __enter__(self) -> "CoppeliaLabEnvironment":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
