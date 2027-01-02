"""Backend-neutral simulator state snapshots shared by every simulator backend.

Leaf data-contract module like :mod:`roboarm.types`: it imports nothing from
``roboarm`` and every value is JSON-plain (``int``, ``float``, ``str``,
``bool``, ``None``, and tuples of those), so ``dataclasses.asdict`` followed by
``json.dumps`` serialises a snapshot without numpy converters. Poses are in the
simulator world frame: metres, Z-up, quaternions ordered ``(x, y, z, w)``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObjectState:
    """One scene object at the instant of the snapshot.

    ``body_id`` is the backend's rigid-body identifier (the PyBullet body id).
    ``object_id`` matches :class:`roboarm.backends.common.SimObject.object_id` (the spec's
    ``"name"``). ``position_m`` is the world-frame body origin in metres and
    ``quaternion_xyzw`` its world-frame orientation. ``linear_velocity`` is in
    m/s and ``angular_velocity`` in rad/s, both world-frame. ``held`` is True
    only for the object the gripper currently holds, i.e. the one whose
    ``body_id`` equals ``SimState.held_id``.
    """

    body_id: int
    object_id: str
    color: str
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    linear_velocity: tuple[float, float, float]      # m/s, world frame
    angular_velocity: tuple[float, float, float]     # rad/s, world frame
    held: bool

    def __post_init__(self) -> None:
        if isinstance(self.body_id, bool) or not isinstance(self.body_id, int):
            raise ValueError(f"ObjectState.body_id must be an int, got {self.body_id!r}")


@dataclass(frozen=True)
class SimState:
    """A backend-neutral snapshot of the whole simulator state.

    ``backend`` names the simulator backend (``"pybullet"`` or
    ``"coppeliasim"``) and ``physics_engine`` the engine behind it
    (``"bullet"``, ``"mujoco"``, ...), or ``None`` when the backend cannot
    name one. ``step_count`` is the number of physics steps taken since the
    simulator was built, excluding the steps of the initial arm reset;
    ``sim_time_s`` is the backend's simulated time in seconds (the PyBullet
    backend derives it as ``step_count * time_step_s`` because PyBullet keeps
    no clock of its own). ``joint_positions_rad`` holds the seven arm joints
    in radians in ``sim.arm_joints`` order and ``finger_positions`` the finger
    joints in metres in ``sim.gripper_joints`` order. ``ee_position_m`` and
    ``ee_quaternion_xyzw`` are the world-frame pose of ``sim.ee_link``. For any
    move target reached through the IK, every backend reports the orientation
    in the PyBullet backend's EE-link frame convention (the ``panda_grasptarget``
    frame's axis directions), so the same reached target reads the same
    quaternion under either backend -- the CoppeliaSim backend composes its EE
    dummy's orientation with a 180 degree rotation about the approach axis (see
    ``roboarm.backends.coppelia.sim``). That composition aligns axis directions only:
    the native model's joint zero conventions differ from the URDF's, so
    ``joint_positions_rad`` and the orientation reported at the home pose are
    NOT comparable across backends (the CoppeliaSim home pose is about 135
    degrees from the PyBullet one).
    ``objects`` lists every scene object in ``sim.objects`` order and
    ``held_id`` is the ``body_id`` of the held object or ``None``.
    """

    backend: str
    physics_engine: str | None
    sim_time_s: float
    step_count: int
    joint_positions_rad: tuple[float, ...]
    finger_positions: tuple[float, ...]
    ee_position_m: tuple[float, float, float]
    ee_quaternion_xyzw: tuple[float, float, float, float]
    objects: tuple[ObjectState, ...]
    held_id: int | None

    def __post_init__(self) -> None:
        if isinstance(self.step_count, bool) or not isinstance(self.step_count, int):
            raise ValueError(f"SimState.step_count must be an int, got {self.step_count!r}")
        if self.held_id is not None and (isinstance(self.held_id, bool) or not isinstance(self.held_id, int)):
            raise ValueError(f"SimState.held_id must be an int or None, got {self.held_id!r}")
