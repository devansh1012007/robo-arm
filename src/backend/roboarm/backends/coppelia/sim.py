"""CoppeliaSim backend with the ``TableSim`` surface (ZMQ remote API, simulation only).

Target: CoppeliaSim Edu 4.10.0 rev0 driven through ``coppeliasim-zmqremoteapi-client``
2.0.4.  Nothing here controls real hardware.  Units are metres, radians and seconds
in a right-handed Z-up world frame; quaternions are ``[x, y, z, w]``, which is both
CoppeliaSim's native order (``sim.getObjectQuaternion``) and PyBullet's, so no
conversion happens anywhere.

* :class:`CoppeliaTableSim` mirrors :class:`roboarm.sim.TableSim`: the same workspace
  geometry and class attributes, the same ``execute`` semantics and detail strings,
  the ``objects``/``held``/``_grasp_constraint``/``p`` surface the placement oracle
  reads, and the RGB + metric-depth + segmentation frame contract.  Segmentation is
  a coded-handle pass (``segmentation_scheme="coded_handle"``) whose ids are the
  CoppeliaSim object handles, so ``body_id``s, ``body-N`` ids and mask values agree.
* Every remote call lives in :class:`_CoppeliaSession`; everything else is pure Python
  and is unit-tested against a fake client (``tests/test_coppelia_sim.py``).
* The remote client package is imported lazily inside :meth:`_CoppeliaSession.connect`,
  so ``import roboarm.coppelia_sim`` succeeds without it (CI installs neither the
  package nor the application).  The PyBullet backend remains the default.

Three measured properties of the native ``FrankaEmikaPanda.ttm`` (4.10.0 rev0) shape the
robot placement, the IK and the reported end-effector frame:

* **Root placement.**  The model's root is the centre of its base pedestal, 4.13 cm
  behind and 7.0 cm above joint 1's origin (joint 2 sits at root + (0.0413, 0, 0.263)
  where pybullet_data's ``panda.urdf`` has it at base + (0, 0, 0.333)).  The model is
  therefore placed at :data:`ROBOT_ROOT_M`, which puts joint 2 where the URDF puts it:
  the pedestal stands on the table and forward kinematics at :data:`HOME_JOINTS` gives
  PyBullet's EE position (0.402, -0.400, 1.056) to within 0.1 cm.
* **IK seeding.**  The model carries the real Panda joint intervals (tighter than the
  URDF's), and a damped-least-squares solve seeded from the home pose converges to a
  branch with joints 2 and 7 pinned at their limits, 3-16 cm short of the target, for
  most of the catalog's targets.  Every IK round therefore solves from several seeds
  (:data:`IK_SEEDS`, the current joints, the home pose and the previous accepted
  solution) and keeps the candidate that converged and stays clear of the joint limits,
  moving the arm least from its current joints while the gripper is empty and taking the
  widest limit margin while an object is held (see :class:`IKCandidate`).
* **EE frame.**  The EE dummy has the hand frame's orientation.  :meth:`CoppeliaTableSim.read_state`
  reports ``ee_quaternion_xyzw`` in PyBullet's EE-link frame convention -- the EE dummy's
  orientation composed with a 180 degree rotation about the approach axis
  (:data:`EE_PYBULLET_FRAME_QUATERNION`) -- at every pose reached through the IK, so a reached
  move target reads the same orientation (1, 0, 0, 0) as the PyBullet backend's
  ``panda_grasptarget``.  The composition only fixes the axis directions of the dummy's frame;
  it does not make joint-space values comparable: the native model's joint zero conventions
  differ from the URDF's, so ``HOME_JOINTS`` puts its wrist about 45 degrees off PyBullet's and
  the home-pose quaternion is about 135 degrees from the PyBullet backend's (measured on
  4.10.0 rev0).  ``joint_positions_rad`` and the home-pose orientation are therefore
  backend-specific; only a reached pose's ``ee_quaternion_xyzw`` is.  Control, the move gate
  and the fingertip guard keep using the EE dummy's own orientation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import functools
import glob
import math
import numbers
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import warnings

import numpy as np

from ...constants import (
    COLORS,
    CUBE_SIDE_M,
    TABLE_Z_M,
    WORKSPACE_HEIGHT_CM,
    WORKSPACE_MAX_Z_CM,
    WORKSPACE_ORIGIN_M,
    WORKSPACE_WIDTH_CM,
)
from ...settings import COPPELIA_HOST_DEFAULT, COPPELIA_PORT_DEFAULT, load_local_env
from ..common import (
    SimObject,
    _aabbs_overlap,
    _rehearsal_base_verdict,
    _unsupported_rehearsal_verdict,
    _coerce_body_id,
    _is_real_not_bool,
    _move_accepted,
    _orientation_error_deg,
    _validate_step_count,
)
from ...state import ObjectState, SimState
from ...types import Action, ActionResult, CameraFrame, CameraInfo

DEFAULT_HOST = COPPELIA_HOST_DEFAULT   # one source with the CLI path (roboarm.settings): "127.0.0.1"
DEFAULT_PORT = COPPELIA_PORT_DEFAULT
PORT_CHECK_TIMEOUT_S = 2.0          # TCP probe; the 2.0.4 REQ socket would otherwise block forever
RECEIVE_TIMEOUT_MS = 30_000         # ms; client.socket.RCVTIMEO for clients the backend creates
STOP_TIMEOUT_S = 10.0               # wait for sim.simulation_stopped after stopSimulation()
AUTO_LAUNCH_TIMEOUT_S = 30.0        # wait for an auto-launched CoppeliaSim ZMQ port to open
AUTO_LAUNCH_POLL_INTERVAL_S = 0.25  # poll interval while waiting for auto-launch
AUTO_LAUNCH_TERM_TIMEOUT_S = 5.0    # wait for SIGTERM before escalating to SIGKILL
CLIENT_PACKAGE = "coppeliasim_zmqremoteapi_client"
INSTALL_HINT = ("Install requirements-coppelia.txt (coppeliasim-zmqremoteapi-client==2.0.4) "
                "and start CoppeliaSim Edu 4.10.0 rev0 with its ZMQ remote API to use the CoppeliaSim backend")

ENGINES = {"mujoco": 4, "bullet": 0}   # lower-case canonical names -> raw sim.intparam_dynamic_engine values (4.10.0 rev0)
TIME_STEP_S = 1 / 240
HOME_JOINTS = (0.0, -0.5, 0.0, -2.3, 0.0, 1.8, 0.8)   # TableSim._reset_arm initial pose; the same joint
                                                       # vector as PyBullet's, NOT the same wrist orientation
                                                       # (the native model's joint zeros differ from the URDF's)
ARM_MAX_FORCE_N = 120.0
FINGER_MAX_FORCE_N = 40.0
GRIPPER_OPEN_M = 0.04
GRIPPER_CLOSED_M = 0.0
RESET_SETTLE_S = 0.25       # TableSim._reset_arm steps 60 x 1/240 s: one home-settle block
RESET_SETTLE_MAX_S = 0.75   # the home pose is settled in blocks for at most this long
RESET_JOINT_TOLERANCE_RAD = 0.02   # home is reached when every arm joint is this close to HOME_JOINTS
MOVE_BLOCK_S = 0.75         # TableSim move settle block: 180 steps
LIFT_FIRST_MIN_RISE_M = 0.01   # a move while holding that raises the EE by at least this lifts in place first ...
LIFT_FIRST_MIN_LATERAL_M = 0.005   # ... unless the target is (nearly) straight above the EE: that move already is the lift
GRIPPER_SETTLE_S = 0.5      # TableSim gripper settle: 120 steps
IK_METHOD = "method_damped_least_squares"
IK_DAMPING = 0.1
IK_MAX_ITERATIONS = 200
# Every IK round solves from the current joints, the previous accepted solution, HOME_JOINTS and
# these fixed seeds, then keeps the best candidate (IKCandidate.rank).  The seeds differ in the
# wrist: seeded with joint 7 above zero (HOME_JOINTS has 0.8) the damped least squares walks
# joint 7 up to its limit and stops 3-16 cm short of most catalog targets, whereas a wrist at
# zero or unwound to -1.5 rad converges exactly (measured on 4.10.0 rev0 over the catalog).
IK_SEEDS = (
    (0.0, 1.0, 0.0, -2.3, 0.0, 1.8, 0.0),     # shoulder forward, wrist at zero: the widest limit margins
    (0.0, -0.5, 0.0, -2.3, 0.0, 1.8, -1.5),   # wrist unwound: converges where the others saturate
)
IK_SOLVE_TOLERANCE_M = 0.01              # a candidate converged when its IK-world FK error is within this ...
IK_SOLVE_TOLERANCE_DEG = 5.0             # ... and its FK orientation error within this
IK_MIN_LIMIT_MARGIN_RAD = math.radians(2.0)   # and stays clear of the limits when every joint is this far inside

PANDA_MODEL_ENV = "ROBOARM_COPPELIA_PANDA_MODEL"
PANDA_MODEL_RELATIVE_PATH = os.path.join("models", "robots", "non-mobile", "FrankaEmikaPanda.ttm")
ROBOT_BASE_M = (0.0, -0.40, TABLE_Z_M)   # TableSim mounts the arm at the near table edge (URDF base frame)
# The native model's root is the centre of its base pedestal: joint 2 sits at root + (0.0413, 0, 0.263)
# where the URDF has it at base + (0, 0, 0.333) (measured on 4.10.0 rev0).  Placing the root at this
# offset puts joint 2 where pybullet_data's panda.urdf puts it, so the pedestal stands on the table
# and FK at HOME_JOINTS gives PyBullet's EE position (0.402, -0.400, 1.056) to within 0.1 cm.
PANDA_ROOT_IN_URDF_BASE_M = (-0.0413, 0.0, 0.070)
ROBOT_ROOT_M = tuple(base + offset for base, offset in zip(ROBOT_BASE_M, PANDA_ROOT_IN_URDF_BASE_M))

# PyBullet's EE-link convention for ``read_state()``: the EE dummy's orientation composed (right
# multiplied) with a 180 degree rotation about the local approach axis, x -> -x, y -> -y, z -> z.
EE_PYBULLET_FRAME_QUATERNION = (0.0, 0.0, 1.0, 0.0)

TABLE_SIZES_M = (0.60, 0.60, 0.05)      # full extents; top face at 0.625 m = TABLE_Z_M
TABLE_CENTRE_M = (0.45, 0.0, 0.600)
TABLE_COLOR_RGB = (0.72, 0.70, 0.64)
OBJECT_SIDE_M = CUBE_SIDE_M
OBJECT_MASS_KG = 0.08

# Gripper built in code on the native Panda's flange force sensor.  The hand frame
# equals the flange frame; hand +z is the approach axis (world -Z at a move target).
HAND_SIZES_M = (0.06, 0.08, 0.09)       # spans hand z 0..0.09
HAND_MASS_KG = 0.7
HAND_COLOR_RGB = (0.35, 0.35, 0.38)
EE_IN_HAND_M = (0.0, 0.0, 0.105)        # EE dummy: PyBullet's panda_grasptarget offset
FINGER_JOINT_SIZES_M = (0.1, 0.02)      # createJoint visual sizes [length, diameter]
FINGER_TRAVEL_M = 0.04                  # prismatic interval [0, 0.04]: 0 closed, 0.04 open
PAD_SIZES_M = (0.02, 0.01, 0.054)       # full extents in the hand frame
PAD_MASS_KG = 0.02
PAD_OFFSET_Y_M = 0.005                  # pad centre off the hand centre line when closed
PAD_COLOR_RGB = (0.9, 0.9, 0.2)
# Fingertip placement (decided by the required behaviour, not by the brief's arithmetic).
# Hand +z is the approach axis and points world -Z at every move target, so the pad point
# closest to the table is the one with the LARGEST hand z.  TableSim's guard reads PyBullet's
# finger-link AABB, whose bottom sits 1.1 cm past the EE plane (EE-local z +0.011), giving the
# tip clearance z_cm - 3.1 (reject <= 3.2, accept >= 3.4).  Reproducing that clearance needs the
# pad's far end at hand z 0.116 = EE (0.105) + 0.011, i.e. a pad centre at 0.089 (span 0.062..0.116).
# The brief's centre 0.121 (span 0.094..0.148) would put that end 4.3 cm past the EE plane: the
# guard would reject every z_cm below 6.5 and the scripted grasp at z_cm 5.6 would drive the pads
# 7 mm into the table.  With the centre at 0.089 the scripted grasp (EE z 0.661) puts the pads at
# world z 0.650..0.704: across the 5 cm cube's side faces (0.625..0.675) and 2.5 cm above the table.
PAD_TIP_PAST_EE_M = 0.011               # fingertip (lowest pad point) sits 1.1 cm past the EE plane
PAD_CENTRE_IN_HAND_M = EE_IN_HAND_M[2] + PAD_TIP_PAST_EE_M - PAD_SIZES_M[2] / 2   # 0.089
GRASP_SENSOR_IN_HAND_M = (0.0, 0.0, 0.05)

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
WORKSPACE_CAMERA = {"eye": (0.45, 0.0, 1.45), "target": (0.45, 0.0, TABLE_Z_M), "up": (0.0, 1.0, 0.0),
                    "fov_deg": 60.0, "near_m": 0.05, "far_m": 2.0}
WRIST_CAMERA = {"fov_deg": 75.0, "near_m": 0.015, "far_m": 0.8,
                "eye_local_m": (0.05, 0.0, -0.105), "target_local_m": (0.05, 0.0, 0.095),
                "up_local": (1.0, 0.0, 0.0)}      # EE-frame mount, identical to TableSim.capture
CODED_RENDER_MODE = 2                  # legacy OpenGL colour-coded handles (verified headless; the
                                        # sim.rendermode_* constants are not exported by the 2.0.4 client)
WRIST_SENSOR_QUATERNION = (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))   # sensor +z = hand +z, +y = hand +x
BACKGROUND_SEGMENTATION_ID = (1 << 24) - 1


# ----------------------------------------------------------------------------------------
# Pure helpers: quaternions ([x, y, z, w]), transforms, camera matrices, gripper geometry
# ----------------------------------------------------------------------------------------

def quat_to_matrix(q) -> np.ndarray:
    """Rotation matrix of a unit quaternion ``[x, y, z, w]`` (columns = rotated axes)."""
    x, y, z, w = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(R) -> tuple[float, float, float, float]:
    """Unit quaternion ``[x, y, z, w]`` of a proper rotation matrix (Shepperd's method)."""
    R = np.asarray(R, dtype=float)
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return (float(x), float(y), float(z), float(w))


def quaternion_multiply(a, b) -> tuple[float, float, float, float]:
    """Hamilton product ``a * b`` of ``[x, y, z, w]`` quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def quaternion_conjugate(q) -> tuple[float, float, float, float]:
    x, y, z, w = q
    return (-x, -y, -z, w)


def rotate_vector(q, v) -> tuple[float, float, float]:
    """Rotate vector ``v`` by unit quaternion ``q`` (both in PyBullet/CoppeliaSim xyzw order)."""
    r = quat_to_matrix(q) @ np.asarray(v, dtype=float)
    return (float(r[0]), float(r[1]), float(r[2]))


def invert_transform(pos, orn) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Inverse of a rigid transform, with ``p.getBasePositionAndOrientation`` shapes."""
    inv_orn = quaternion_conjugate(tuple(float(v) for v in orn))
    return rotate_vector(inv_orn, tuple(-float(v) for v in pos)), inv_orn


def multiply_transforms(pos_a, orn_a, pos_b, orn_b):
    """Compose two rigid transforms (``a`` then ``b``), PyBullet's ``multiplyTransforms``."""
    pos_a, orn_a = tuple(float(v) for v in pos_a), tuple(float(v) for v in orn_a)
    pos_b, orn_b = tuple(float(v) for v in pos_b), tuple(float(v) for v in orn_b)
    rotated = rotate_vector(orn_a, pos_b)
    return ((pos_a[0] + rotated[0], pos_a[1] + rotated[1], pos_a[2] + rotated[2]),
            quaternion_multiply(orn_a, orn_b))


def euler_from_quaternion(q) -> tuple[float, float, float]:
    """(roll, pitch, yaw) of an xyzw quaternion in PyBullet's ``getEulerFromQuaternion`` convention
    (``R = Rz(yaw) * Ry(pitch) * Rx(roll)``)."""
    x, y, z, w = (float(v) for v in q)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return (roll, pitch, yaw)


def look_at(eye, target, up) -> tuple[float, ...]:
    """OpenGL view matrix (16 floats, column-major, like ``p.computeViewMatrix``)."""
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -s @ eye, -u @ eye, f @ eye
    return tuple(float(v) for v in m.flatten(order="F"))


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> tuple[float, ...]:
    """OpenGL perspective projection (16 floats, column-major) from a VERTICAL field of view,
    matching ``p.computeProjectionMatrixFOV``."""
    t = 1.0 / math.tan(math.radians(fov_deg) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = t / aspect, t
    m[2, 2], m[2, 3], m[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1.0
    return tuple(float(v) for v in m.flatten(order="F"))


def sensor_angle_rad(fov_deg: float, width: int, height: int) -> float:
    """``createVisionSensor`` perspective angle for a PyBullet-style VERTICAL field of view.

    CoppeliaSim's perspective angle is the opening angle of the LARGER image axis (verified
    on 4.10.0: a 320x240 sensor with angle a has vertical fov ``2*atan(tan(a/2)*240/320)``),
    so a vertical fov ``F`` needs ``2*atan(tan(F/2) * width/height)`` on a landscape sensor.
    """
    aspect = max(width, height) / min(width, height)
    return 2 * math.atan(math.tan(math.radians(fov_deg) / 2) * aspect)


def sensor_pose(eye, target, up) -> tuple[float, ...]:
    """CoppeliaSim vision-sensor pose ``[x, y, z, qx, qy, qz, qw]`` looking from ``eye`` at ``target``.

    A vision sensor looks along its local +z with image up along local +y and image right
    along local -x (verified convention), so the axes are ``z = view direction``,
    ``y = up`` and ``x = y x z``.
    """
    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    y = up - (up @ z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    q = matrix_to_quat(np.stack([x, y, z], axis=1))
    return (float(eye[0]), float(eye[1]), float(eye[2])) + q


def workspace_target_m(x_cm: float, y_cm: float, z_cm: float, table_z: float = TABLE_Z_M):
    """World move target of workspace centimetres; identical to ``TableSim.execute``.

    ``z_cm`` is the object-bottom clearance; the EE frame sits 2 cm lower.
    """
    return (WORKSPACE_ORIGIN_M[0] + x_cm / 100, WORKSPACE_ORIGIN_M[1] + y_cm / 100,
            table_z + z_cm / 100 - 0.02)


def target_orientation_quaternion(closing_axis_in_ee) -> tuple[float, float, float, float]:
    """Commanded EE orientation ``[x, y, z, w]``: approach axis (EE +z) -> world -Z and the
    finger-closing axis -> world +Y (the Phase-0 spike's construction)."""
    z_t = np.array([0.0, 0.0, -1.0])
    y_t = np.array([0.0, 1.0, 0.0])
    R_t = np.stack([np.cross(y_t, z_t), y_t, z_t], axis=1)
    c = np.asarray(closing_axis_in_ee, dtype=float)
    c /= np.linalg.norm(c)
    if abs(float(c @ y_t)) < 0.9:
        # Closing axis is not EE y: rotate about the approach axis so that it maps to +Y.
        angle = math.atan2(c[1], c[0]) - math.pi / 2
        cos_a, sin_a = math.cos(-angle), math.sin(-angle)
        R_t = R_t @ np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
    return matrix_to_quat(R_t)


def pad_corners_in_ee(finger_positions) -> list[tuple[float, float, float]]:
    """The two pads' eight corner points each, expressed in the EE frame, for finger joint
    positions (metres along the hand +/-y axes; 0 closed, 0.04 open).

    Pads are ``PAD_SIZES_M`` boxes centred at hand ``(0, side * (PAD_OFFSET_Y_M + q), z)``,
    so they span EE-local z ``[-0.043, +0.011]``; the fingertip is the +0.011 end, i.e. 1.1 cm
    past the EE plane along the approach axis (the lowest point when the hand points down).
    """
    hx, hy, hz = (size / 2 for size in PAD_SIZES_M)
    z_centre = PAD_CENTRE_IN_HAND_M - EE_IN_HAND_M[2]
    corners = []
    for side, q in zip((+1, -1), finger_positions):
        y_centre = side * (PAD_OFFSET_Y_M + float(q))
        for dx in (-hx, hx):
            for dy in (-hy, hy):
                for dz in (-hz, hz):
                    corners.append((dx, y_centre + dy, z_centre + dz))
    return corners


def lowest_point_z(position, quaternion, points) -> float:
    """World z of the lowest of ``points`` (frame-local metres) under a frame pose."""
    rotated = quat_to_matrix(quaternion) @ np.asarray(points, dtype=float).T
    return float((rotated[2] + float(position[2])).min())


def decode_coded_image(rgb: np.ndarray) -> np.ndarray:
    """int32 handle mask of a colour-coded-handle image: ``r + g*256 + b*65536`` per pixel."""
    channels = np.asarray(rgb, dtype=np.int32)
    return (channels[..., 0] + channels[..., 1] * 256 + channels[..., 2] * 65536).astype(np.int32)


def engine_code(engine: str) -> int:
    """Remote value of ``sim.intparam_dynamic_engine`` for ``"mujoco"`` or ``"bullet"``."""
    try:
        return ENGINES[str(engine).lower()]
    except KeyError:
        raise ValueError(f"unknown physics engine {engine!r}; choose from {sorted(ENGINES)}") from None


def port_open(host: str, port: int, timeout: float = PORT_CHECK_TIMEOUT_S) -> bool:
    """True when a TCP listener accepts a connection at ``host:port`` within ``timeout``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(timeout)
        return probe.connect_ex((host, int(port))) == 0


def _resolve_coppelia_binary(coppelia_bin: str = "") -> str:
    """Locate the CoppeliaSim executable from an explicit path, PATH, or standard install dirs."""
    explicit = coppelia_bin.strip()
    if explicit:
        expanded = Path(explicit).expanduser()
        if expanded.is_file() and os.access(expanded, os.X_OK):
            return str(expanded)
        found = shutil.which(explicit)
        if found:
            return found
        raise RuntimeError(
            f"ROBOARM_COPPELIA_BIN points to {explicit!r}, which does not exist or is not executable"
        )
    for name in ("coppeliaSim.sh", "coppeliaSim"):
        found = shutil.which(name)
        if found:
            return found
    for pattern in ("/opt/CoppeliaSim*/coppeliaSim.sh", "/Applications/coppeliaSim.app/Contents/MacOS/coppeliaSim"):
        matches = sorted(glob.glob(pattern))
        for match in matches:
            if Path(match).is_file():
                return match
    raise RuntimeError(
        "ROBOARM_COPPELIA_AUTO_LAUNCH is enabled, but no CoppeliaSim executable was found; "
        "set ROBOARM_COPPELIA_BIN or add coppeliaSim.sh to PATH"
    )


def _remote(method):
    """Turn any failure of a remote call into a ``RuntimeError`` that keeps the server text."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"CoppeliaSim remote call {method.__name__} failed: {self._describe(exc)}") from exc
    return wrapper


# ----------------------------------------------------------------------------------------
# The single remote-call wrapper
# ----------------------------------------------------------------------------------------

class _CoppeliaSession:
    """Every CoppeliaSim remote call, behind one thin class.

    ``client`` is a ``RemoteAPIClient``-like object exposing ``require(name)``; when it is
    ``None`` the client is created lazily (after a TCP port probe) by importing
    ``coppeliasim_zmqremoteapi_client``.  Failures are classified: a missing package is an
    install hint, a closed port names host and port, a transport timeout names the receive
    timeout, and any other server error keeps the server's text inside a ``RuntimeError``.
    """

    def __init__(self, client=None, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, *,
                 auto_launch: bool = False, coppelia_bin: str = ""):
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            raise ValueError(f"port must be an int in 1..65535, got {port!r}")
        self.host, self.port = host, port
        self.client = client
        self.auto_launch = bool(auto_launch)
        self.coppelia_bin = str(coppelia_bin)
        self._proc = None
        self.sim = None
        self.simIK = None
        self._owns_client = False
        self._open = False

    def _launch_headless(self) -> None:
        """Spawn a headless CoppeliaSim process in its own session and wait for its ZMQ port."""
        if self.host.strip().lower() not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError(
                f"ROBOARM_COPPELIA_AUTO_LAUNCH only supports loopback hosts, got {self.host!r}"
            )
        binary = _resolve_coppelia_binary(self.coppelia_bin)
        cmd = [binary, "-h", f"-GzmqRemoteApi.rpcPort={self.port}"]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"could not auto-launch CoppeliaSim via {binary!r}: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            deadline = time.monotonic() + AUTO_LAUNCH_TIMEOUT_S
            while time.monotonic() < deadline:
                if port_open(self.host, self.port, timeout=AUTO_LAUNCH_POLL_INTERVAL_S):
                    return
                code = self._proc.poll()
                if code is not None:
                    self._proc = None
                    raise RuntimeError(
                        f"auto-launched CoppeliaSim ({binary!r}) exited with code {code} "
                        f"before {self.host}:{self.port} opened"
                    )
                time.sleep(AUTO_LAUNCH_POLL_INTERVAL_S)
        except BaseException:
            try:
                self._terminate_proc()
            except Exception:
                pass
            raise
        self._terminate_proc()
        raise RuntimeError(
            f"auto-launched CoppeliaSim ({binary!r}) did not open {self.host}:{self.port} "
            f"within {AUTO_LAUNCH_TIMEOUT_S:g} s"
        )

    def _terminate_proc(self) -> None:
        """Terminate ONLY the CoppeliaSim process spawned by this session, if any."""
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is not None:
            self._proc = None
            return
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGTERM)
            else:
                proc.terminate()
        except ProcessLookupError:
            try:
                proc.wait(timeout=0)
            except (subprocess.TimeoutExpired, ChildProcessError):
                pass
            if proc.poll() is not None:
                self._proc = None
            return
        try:
            proc.wait(timeout=AUTO_LAUNCH_TERM_TIMEOUT_S)
            self._proc = None
        except subprocess.TimeoutExpired:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                try:
                    proc.wait(timeout=0)
                except (subprocess.TimeoutExpired, ChildProcessError):
                    pass
                if proc.poll() is not None:
                    self._proc = None
                return
            try:
                proc.wait(timeout=AUTO_LAUNCH_TERM_TIMEOUT_S)
                self._proc = None
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"auto-launched CoppeliaSim pid {proc.pid} did not exit after SIGKILL"
                ) from exc

    def connect(self) -> None:
        """Create (if needed) the client and fetch the ``sim`` and ``simIK`` namespaces."""
        if self.client is None:
            try:
                from coppeliasim_zmqremoteapi_client import RemoteAPIClient
            except ImportError as exc:
                raise RuntimeError(INSTALL_HINT) from exc
            if not port_open(self.host, self.port):
                if self.auto_launch:
                    self._launch_headless()
                else:
                    raise RuntimeError(
                        f"CoppeliaSim's ZMQ remote API is not reachable at {self.host}:{self.port} "
                        f"(no TCP listener within {PORT_CHECK_TIMEOUT_S:g} s); start CoppeliaSim Edu 4.10.0 rev0 "
                        "with the ZMQ remote API add-on first")
            try:
                self.client = RemoteAPIClient(self.host, self.port)
            except Exception as exc:
                self._close_quietly()
                raise RuntimeError(f"could not create the ZMQ remote API client for {self.host}:{self.port}: "
                                   f"{type(exc).__name__}: {exc}") from exc
            self._owns_client = True
        try:
            if self._owns_client:
                self.client.socket.RCVTIMEO = RECEIVE_TIMEOUT_MS
            self.sim = self._require("sim")
            self.simIK = self._require("simIK")
        except Exception:
            self._close_quietly()
            raise
        self._open = True

    def _require(self, name):
        try:
            return self.client.require(name)
        except Exception as exc:
            raise RuntimeError(f"CoppeliaSim remote API at {self.host}:{self.port} could not provide the "
                               f"{name!r} namespace: {self._describe(exc)}") from exc

    def _describe(self, exc: Exception) -> str:
        if type(exc).__module__.split(".")[0] == "zmq":
            return (f"the app at {self.host}:{self.port} did not answer ({type(exc).__name__}: {exc}); "
                    f"the receive timeout is {RECEIVE_TIMEOUT_MS} ms for clients the backend creates")
        return f"{type(exc).__name__}: {exc}"

    @property
    def open(self) -> bool:
        """True while the simulation state can be read from the app."""
        if not self._open or self.sim is None:
            return False
        try:
            self.sim.getSimulationState()
        except Exception:
            return False
        return True

    def _close_quietly(self) -> None:
        """Best-effort teardown on connect() failure so the original error is preserved."""
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        """Release the namespaces; a client or process the backend created is shut down, injected ones are left alone."""
        self._open = False
        failures: list[tuple[str, Exception]] = []
        try:
            if self._owns_client and self.client is not None:
                try:
                    self.client.socket.close()
                except Exception as exc:
                    failures.append(("socket.close", exc))
                try:
                    self.client.context.term()
                except Exception as exc:
                    failures.append(("context.term", exc))
                self._owns_client = False
                self.client = None
            self.sim = self.simIK = None
        finally:
            try:
                self._terminate_proc()
            except Exception as exc:
                failures.append(("terminate_proc", exc))
        if failures:
            if len(failures) == 1:
                _, exc = failures[0]
                detail = f"{type(exc).__name__}: {exc}"
            else:
                detail = "; ".join(f"{step}: {type(exc).__name__}: {exc}" for step, exc in failures)
            raise RuntimeError(
                f"closing the ZMQ remote API client for {self.host}:{self.port} failed: {detail}"
            ) from failures[-1][1]

    # -- simulation lifecycle ---------------------------------------------------------
    @_remote
    def simulation_state(self) -> int:
        return int(self.sim.getSimulationState())

    @_remote
    def simulation_time(self) -> float:
        return float(self.sim.getSimulationTime())

    @_remote
    def set_stepping(self) -> None:
        self.sim.setStepping(True)

    @_remote
    def start_simulation(self) -> None:
        self.sim.startSimulation()

    @_remote
    def stop_simulation(self) -> None:
        self.sim.stopSimulation()

    def stop_and_wait(self) -> None:
        """Stop the simulation and block until the app reports ``sim.simulation_stopped``."""
        self.stop_simulation()
        deadline = time.monotonic() + STOP_TIMEOUT_S
        while self.simulation_state() != self.sim.simulation_stopped:
            if time.monotonic() > deadline:
                raise RuntimeError(f"CoppeliaSim at {self.host}:{self.port} did not stop within {STOP_TIMEOUT_S:g} s")
            time.sleep(0.05)

    @_remote
    def step(self) -> None:
        """Trigger exactly one simulation step (no-op while the simulation is stopped)."""
        self.sim.step()

    @_remote
    def set_time_step(self, dt: float) -> None:
        self.sim.setFloatParam(self.sim.floatparam_simulation_time_step, float(dt))

    @_remote
    def set_engine(self, code: int) -> None:
        self.sim.setInt32Param(self.sim.intparam_dynamic_engine, int(code))

    @_remote
    def engine_code(self) -> int:
        return int(self.sim.getInt32Param(self.sim.intparam_dynamic_engine))

    def set_gravity(self, gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)) -> None:
        values = tuple(gravity)
        if len(values) != 3 or not all(_is_real_not_bool(v) and math.isfinite(float(v)) for v in values):
            raise ValueError(f"gravity must be 3 finite real numbers, got {gravity!r}")
        target = [float(v) for v in values]
        self._set_gravity_remote(target)

    @_remote
    def _set_gravity_remote(self, target: list[float]) -> None:
        param = getattr(self.sim, "arrayparam_gravity", None)
        setter = getattr(self.sim, "setArrayParam", None)
        if param is None or not callable(setter):
            raise RuntimeError(
                "CoppeliaSim sim namespace does not expose arrayparam_gravity/setArrayParam; cannot configure gravity"
            )
        setter(param, target)
        getter = getattr(self.sim, "getArrayParam", None)
        if callable(getter):
            actual = [float(v) for v in getter(param)]
            if len(actual) != len(target) or any(not math.isclose(a, t, abs_tol=1e-4) for a, t in zip(actual, target)):
                raise RuntimeError(
                    f"CoppeliaSim refused gravity {target!r} (active gravity {actual!r})"
                )

    @_remote
    def program_version(self) -> tuple[int, int]:
        """``(version, revision)`` with ``version`` = major*10000 + minor*100 + patch (4.10.0 -> 41000)."""
        return (int(self.sim.getInt32Param(self.sim.intparam_program_version)),
                int(self.sim.getInt32Param(self.sim.intparam_program_revision)))

    @staticmethod
    def version_string(version: int, revision: int) -> str:
        """``"4.10.0 rev0"`` from the application's integer version and revision."""
        return f"{version // 10000}.{(version % 10000) // 100}.{version % 100} rev{revision}"

    @_remote
    def string_param(self, name: str) -> str:
        return str(self.sim.getStringParam(getattr(self.sim, name)))

    # -- scene objects ----------------------------------------------------------------
    # Every create* method takes ``track`` (the backend's ``_track``) and hands it the new handle
    # right after the creating remote call, BEFORE any further call that can fail: a failure in
    # the remaining calls (flags, mass, colour, alias, parenting) still leaves the handle
    # registered, so the teardown removes it instead of orphaning it at scene level.
    @_remote
    def create_cuboid(self, sizes, color_rgb, *, static: bool, respondable: bool, mass=None, alias=None,
                      track=None) -> int:
        handle = int(self.sim.createPrimitiveShape(self.sim.primitiveshape_cuboid, [float(s) for s in sizes], 0))
        if track is not None:
            track(handle)
        self.sim.setObjectInt32Parameter(handle, self.sim.shapeintparam_static, int(static))
        self.sim.setObjectInt32Parameter(handle, self.sim.shapeintparam_respondable, int(respondable))
        if mass is not None:
            self.sim.setShapeMass(handle, float(mass))
        self.sim.setShapeColor(handle, None, self.sim.colorcomponent_ambient_diffuse, [float(c) for c in color_rgb])
        if alias is not None:
            self.sim.setObjectAlias(handle, alias)
        return handle

    @_remote
    def create_dummy(self, size: float, alias: str, parent: int, position_in_parent, track=None) -> int:
        handle = int(self.sim.createDummy(float(size)))
        if track is not None:
            track(handle)
        self.sim.setObjectAlias(handle, alias)
        self.sim.setObjectParent(handle, int(parent), False)
        self.sim.setObjectPosition(handle, [float(v) for v in position_in_parent], int(parent))
        return handle

    @_remote
    def create_prismatic_joint(self, alias: str, parent: int, position_in_parent, orientation_in_parent,
                               interval, track=None) -> int:
        handle = int(self.sim.createJoint(self.sim.joint_prismatic, self.sim.jointmode_dynamic, 0,
                                          [float(v) for v in FINGER_JOINT_SIZES_M]))
        if track is not None:
            track(handle)
        self.sim.setObjectAlias(handle, alias)
        self.sim.setObjectParent(handle, int(parent), False)
        self.sim.setObjectPosition(handle, [float(v) for v in position_in_parent], int(parent))
        self.sim.setObjectOrientation(handle, [float(v) for v in orientation_in_parent], int(parent))
        self.sim.setJointInterval(handle, False, [float(interval[0]), float(interval[1])])
        return handle

    @_remote
    def set_joint_position_control(self, handle: int, max_force: float) -> None:
        self.sim.setJointMode(int(handle), self.sim.jointmode_dynamic)
        self.sim.setObjectInt32Parameter(int(handle), self.sim.jointintparam_dynctrlmode, self.sim.jointdynctrl_position)
        self.sim.setJointMaxForce(int(handle), float(max_force))

    @_remote
    def set_joint_target(self, handle: int, position: float) -> None:
        self.sim.setJointTargetPosition(int(handle), float(position))

    @_remote
    def joint_position(self, handle: int) -> float:
        return float(self.sim.getJointPosition(int(handle)))

    @_remote
    def joint_velocity(self, handle: int) -> float:
        return float(self.sim.getJointVelocity(int(handle)))

    @_remote
    def joint_interval(self, handle: int) -> tuple[float, float]:
        """``(lower, upper)`` position limits of a non-cyclic joint (``sim.getJointInterval``
        returns ``[lower, range]``); a cyclic joint reports ``(-inf, inf)``."""
        cyclic, interval = self.sim.getJointInterval(int(handle))
        if cyclic:
            return (-math.inf, math.inf)
        return (float(interval[0]), float(interval[0]) + float(interval[1]))

    @_remote
    def load_model(self, path: str) -> int:
        return int(self.sim.loadModel(path))

    @_remote
    def remove_model(self, root: int) -> None:
        self.sim.removeModel(int(root))

    @_remote
    def remove_objects(self, handles) -> list[int]:
        """Remove the handles the application still knows, in the given order; returns them.

        Objects created while the simulation runs (the grasp force sensor) vanish when it
        stops, so a handle that is already gone is skipped rather than failing the cleanup;
        the scene listing that decides this is one remote call.
        """
        wanted = [int(h) for h in handles]
        if not wanted:
            return []
        known = {int(h) for h in self.sim.getObjectsInTree(self.sim.handle_scene, self.sim.handle_all, 0)}
        present = [h for h in wanted if h in known]
        if present:
            self.sim.removeObjects(present)
        return present

    @_remote
    def tree_objects(self, root: int, object_type=None) -> list[int]:
        type_filter = self.sim.handle_all if object_type is None else object_type
        return [int(h) for h in self.sim.getObjectsInTree(int(root), type_filter, 0)]

    @_remote
    def alias(self, handle: int, options: int = 1) -> str:
        return str(self.sim.getObjectAlias(int(handle), int(options)))

    @_remote
    def object_type(self, handle: int) -> int:
        return int(self.sim.getObjectType(int(handle)))

    @_remote
    def joint_type(self, handle: int) -> int:
        return int(self.sim.getJointType(int(handle)))

    @_remote
    def object_pose(self, handle: int):
        pose = self.sim.getObjectPose(int(handle), self.sim.handle_world)
        return (tuple(float(v) for v in pose[:3]), tuple(float(v) for v in pose[3:7]))

    @_remote
    def object_position(self, handle: int, relative_to=None) -> tuple[float, float, float]:
        rel = self.sim.handle_world if relative_to is None else int(relative_to)
        return tuple(float(v) for v in self.sim.getObjectPosition(int(handle), rel))

    @_remote
    def set_object_position(self, handle: int, position, relative_to=None) -> None:
        rel = self.sim.handle_world if relative_to is None else int(relative_to)
        self.sim.setObjectPosition(int(handle), [float(v) for v in position], rel)

    @_remote
    def set_object_orientation(self, handle: int, euler, relative_to=None) -> None:
        rel = self.sim.handle_world if relative_to is None else int(relative_to)
        self.sim.setObjectOrientation(int(handle), [float(v) for v in euler], rel)

    @_remote
    def set_object_pose(self, handle: int, pose, relative_to=None) -> None:
        rel = self.sim.handle_world if relative_to is None else int(relative_to)
        self.sim.setObjectPose(int(handle), [float(v) for v in pose], rel)

    @_remote
    def set_object_parent(self, handle: int, parent: int, keep_in_place: bool) -> None:
        self.sim.setObjectParent(int(handle), int(parent), bool(keep_in_place))

    @_remote
    def object_velocity(self, handle: int):
        linear, angular = self.sim.getObjectVelocity(int(handle) | self.sim.handleflag_axis)
        return (tuple(float(v) for v in linear), tuple(float(v) for v in angular))

    @_remote
    def shape_bb(self, handle: int):
        size, pose = self.sim.getShapeBB(int(handle))
        return tuple(float(v) for v in size), tuple(float(v) for v in pose)

    # -- vision sensors ---------------------------------------------------------------
    @_remote
    def create_vision_sensor(self, width: int, height: int, near: float, far: float, fov_deg: float,
                             alias: str, track=None) -> int:
        """Perspective sensor (options bit 1; options 0 would be ORTHOGRAPHIC) with the
        PyBullet-equivalent vertical field of view ``fov_deg`` (see :func:`sensor_angle_rad`)."""
        # intParams carries six entries although the bundled API reference documents four
        # (``int[4] intParams``): x and y resolution followed by four zeros.  Six is the count the
        # verified live recipe uses (docs/COPPELIASIM_SETUP.md, "Camera calibration") and the fake pins.
        handle = int(self.sim.createVisionSensor(2, [int(width), int(height), 0, 0, 0, 0],
                                                 [float(near), float(far), sensor_angle_rad(fov_deg, width, height),
                                                  0, 0, 0, 0, 0, 0, 0, 0],
                                                 None))
        if track is not None:
            track(handle)
        self.sim.setObjectAlias(handle, alias)
        self.sim.setExplicitHandling(handle, 1)
        return handle

    @_remote
    def set_render_mode(self, handle: int, mode: int) -> None:
        self.sim.setObjectInt32Parameter(int(handle), self.sim.visionintparam_render_mode, int(mode))

    @_remote
    def render(self, handle: int) -> None:
        self.sim.handleVisionSensor(int(handle))

    @_remote
    def vision_image(self, handle: int) -> np.ndarray:
        """RGB ``(height, width, 3)`` uint8 image with row 0 at the TOP.

        CoppeliaSim returns rows bottom-up; the vertical flip keeps RGB, depth and
        segmentation pixel-aligned with the PyBullet frames.
        """
        data, resolution = self.sim.getVisionSensorImg(int(handle))
        if resolution is None or len(resolution) < 2:
            raise RuntimeError(f"vision sensor {handle} returned invalid resolution {resolution!r}")
        width, height = int(resolution[0]), int(resolution[1])
        if width <= 0 or height <= 0:
            raise RuntimeError(f"vision sensor {handle} returned invalid resolution {width}x{height}")
        pixels = np.asarray(self.sim.unpackUInt8Table(data), dtype=np.uint8)
        if pixels.size != width * height * 3:
            raise RuntimeError(f"vision sensor {handle} returned {pixels.size} bytes for {width}x{height} RGB")
        return pixels.reshape(height, width, 3)[::-1].copy()

    @_remote
    def vision_depth(self, handle: int) -> np.ndarray:
        """Planar camera-space depth in metres, ``(height, width)`` float32, row 0 at the top; background = far."""
        data, resolution = self.sim.getVisionSensorDepth(int(handle), 1)
        if resolution is None or len(resolution) < 2:
            raise RuntimeError(f"vision sensor {handle} returned invalid depth resolution {resolution!r}")
        width, height = int(resolution[0]), int(resolution[1])
        if width <= 0 or height <= 0:
            raise RuntimeError(f"vision sensor {handle} returned invalid depth resolution {width}x{height}")
        values = np.asarray(self.sim.unpackFloatTable(data), dtype=np.float32)
        if values.size != width * height:
            raise RuntimeError(f"vision sensor {handle} returned {values.size} depth values for {width}x{height}")
        return values.reshape(height, width)[::-1].copy()

    # -- contacts and grasp -----------------------------------------------------------
    @_remote
    def contact_pairs(self, handle: int) -> list[tuple[int, int]]:
        """``(object1, object2)`` pairs of every contact involving ``handle``
        (``sim.getContactInfo(sim.handle_all, handle, index)`` iterated until empty)."""
        pairs = []
        index = 0
        max_contacts = 10000
        while index < max_contacts:
            coll, _point, _force, _normal = self.sim.getContactInfo(self.sim.handle_all, int(handle), index)
            if not coll or coll[0] is None or int(coll[0]) < 0:
                return pairs
            if len(coll) < 2 or coll[1] is None or int(coll[1]) < 0:
                raise RuntimeError(f"getContactInfo returned malformed contact tuple {coll!r} at index {index}")
            pairs.append((int(coll[0]), int(coll[1])))
            index += 1
        raise RuntimeError(f"getContactInfo exceeded {max_contacts} entries for handle {handle}")

    @_remote
    def create_force_sensor(self, track=None) -> int:
        handle = int(self.sim.createForceSensor(0, [0] * 5, [0.0] * 5))
        if track is not None:
            track(handle)
        return handle

    # -- simIK ------------------------------------------------------------------------
    @_remote
    def ik_setup(self, root: int, tip: int, target_dummy: int, chain_joints):
        """Create the IK environment/group mirroring the arm and return
        ``(env, group, ik_joints, ik_tip, ik_target)``; the scene is never written by IK.

        Only the joints on the base-to-tip chain are mapped by ``addElementFromScene``
        (the finger joints hang off the hand beside the EE, not on the chain)."""
        simIK = self.simIK
        env = int(simIK.createEnvironment())
        try:
            group = int(simIK.createGroup(env))
            _element, sim_to_ik, _ik_to_sim = simIK.addElementFromScene(env, group, int(root), int(tip),
                                                                        int(target_dummy), simIK.constraint_pose)
            simIK.setGroupCalculation(env, group, getattr(simIK, IK_METHOD), IK_DAMPING, IK_MAX_ITERATIONS)
            return env, group, [int(sim_to_ik[int(j)]) for j in chain_joints], int(sim_to_ik[int(tip)]), \
                int(sim_to_ik[int(target_dummy)])
        except Exception:
            try:
                simIK.eraseEnvironment(env)
            except Exception:
                pass
            raise

    @_remote
    def ik_sync(self, env: int, group: int) -> None:
        self.simIK.syncFromSim(env, [group])

    @_remote
    def ik_set_target_pose(self, env: int, ik_target: int, pose) -> None:
        self.simIK.setObjectPose(env, ik_target, [float(v) for v in pose], self.simIK.handle_world)

    @_remote
    def ik_handle_group(self, env: int, group: int) -> int:
        return int(self.simIK.handleGroup(env, group)[0])

    @_remote
    def ik_joint_positions(self, env: int, ik_joints) -> list[float]:
        return [float(self.simIK.getJointPosition(env, int(j))) for j in ik_joints]

    @_remote
    def ik_set_joint_positions(self, env: int, ik_joints, positions) -> None:
        for j, q in zip(ik_joints, positions):
            self.simIK.setJointPosition(env, int(j), float(q))

    @_remote
    def ik_tip_pose(self, env: int, ik_tip: int):
        pose = self.simIK.getObjectPose(env, int(ik_tip), self.simIK.handle_world)
        return (tuple(float(v) for v in pose[:3]), tuple(float(v) for v in pose[3:7]))

    @_remote
    def ik_erase(self, env: int) -> None:
        self.simIK.eraseEnvironment(int(env))


# ----------------------------------------------------------------------------------------
# PyBullet-shaped read API over the session
# ----------------------------------------------------------------------------------------

class _PyBulletShim:
    """The subset of the ``pybullet`` client API that ``verification``, ``scenarios`` and the
    harness diagnostics reach through ``sim.p``.

    Body ids and link indices are CoppeliaSim object handles (``sim.gripper_joints`` are
    joint handles, ``sim.ee_link`` the EE dummy), quaternions are xyzw, units are metres and
    radians.  ``physicsClientId`` arguments are accepted and ignored.  ``stepSimulation``
    is routed through the backend's ``_step`` choke point, so every step the placement
    oracle takes is counted in ``step_count``/``sim_time_s`` exactly as under PyBullet.
    """

    def __init__(self, session: _CoppeliaSession, stepper):
        self._session = session
        self._stepper = stepper            # CoppeliaTableSim._step(count)
        self._robot_root = None        # set by the backend once the arm model is loaded
        self._robot_shapes: set[int] = set()

    def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
        return self._session.object_pose(int(body_id))

    def getBaseVelocity(self, body_id, physicsClientId=None):
        return self._session.object_velocity(int(body_id))

    def getLinkState(self, robot, link, computeForwardKinematics=True, physicsClientId=None):
        """Six-tuple; ``[4]``/``[5]`` are the link frame's world position/quaternion as in PyBullet."""
        position, quaternion = self._session.object_pose(int(link))
        return (position, quaternion, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), position, quaternion)

    @staticmethod
    def getEulerFromQuaternion(quaternion, physicsClientId=None):
        return euler_from_quaternion(quaternion)

    def getAABB(self, body, link=-1, physicsClientId=None):
        """World-axis-aligned bounding box ``(min, max)`` of a shape.

        ``link`` defaults to the base body; any other value is read as the shape handle
        itself (this backend has no numeric link indices), e.g. ``getAABB(robot, pad)``.
        """
        handle = int(body) if link is None or int(link) == -1 else int(link)
        size, bb_pose = self._session.shape_bb(handle)
        position, quaternion = self._session.object_pose(handle)
        centre = np.asarray(position) + quat_to_matrix(quaternion) @ np.asarray(bb_pose[:3])
        rotation = quat_to_matrix(quaternion) @ quat_to_matrix(bb_pose[3:7])
        half = np.asarray(size) / 2
        corners = np.array([rotation @ (half * np.array(sgn)) for sgn in
                            ((sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))])
        world = corners + centre
        return (tuple(float(v) for v in world.min(axis=0)), tuple(float(v) for v in world.max(axis=0)))

    def getJointState(self, robot, joint, physicsClientId=None):
        """``(position, velocity, reaction_forces[6], motor_torque)``; only position and velocity are measured."""
        return (self._session.joint_position(int(joint)), self._session.joint_velocity(int(joint)),
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0)

    @staticmethod
    def invertTransform(position, quaternion):
        return invert_transform(position, quaternion)

    @staticmethod
    def multiplyTransforms(position_a, quaternion_a, position_b, quaternion_b):
        return multiply_transforms(position_a, quaternion_a, position_b, quaternion_b)

    def getContactPoints(self, bodyA=None, bodyB=None, linkIndexA=None, linkIndexB=None, physicsClientId=None):
        """Contacts in PyBullet's tuple layout ``(flag, bodyA, bodyB, linkA, linkB, posOnA, posOnB,
        normalOnB, distance, normalForce, latFriction1, latDir1, latFriction2, latDir2)``.

        ``bodyA``/``bodyB`` select the contacts of one shape handle, or of every shape in the
        robot model when the arm root handle is given; ``linkIndexA``/``linkIndexB`` narrow
        that to one shape handle.  A robot contact reports the root handle as its body and
        the contacting shape handle as the link index.
        """
        shapes_a = self._contact_shapes(bodyA, linkIndexA)
        shapes_b = self._contact_shapes(bodyB, linkIndexB)
        if not shapes_a and shapes_b:
            shapes_a, shapes_b = shapes_b, []
        seen: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        points = []
        for shape in shapes_a:
            for first, second in self._session.contact_pairs(shape):
                if shapes_b and first not in shapes_b and second not in shapes_b:
                    continue
                shape_handle, other = (first, second) if first == shape else (second, first)
                body_a, link_a = self._body_and_link(shape_handle)
                body_b, link_b = self._body_and_link(other)
                pair_a = (body_a, link_a)
                pair_b = (body_b, link_b)
                key = (pair_a, pair_b) if pair_a <= pair_b else (pair_b, pair_a)
                if key in seen:
                    continue
                seen.add(key)
                points.append((0, body_a, body_b, link_a, link_b, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                               (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), 0.0, (0.0, 0.0, 0.0)))
        return points

    def _contact_shapes(self, body, link):
        if body is None:
            return []
        if link is not None and int(link) != -1:
            return [int(link)]
        if int(body) == self._robot_root:
            return sorted(self._robot_shapes)
        return [int(body)]

    def _body_and_link(self, shape_handle):
        if self._robot_root is not None and shape_handle in self._robot_shapes:
            return self._robot_root, shape_handle
        return shape_handle, -1

    def stepSimulation(self, physicsClientId=None):
        """Advance exactly one 1/240 s physics step through the backend's ``_step`` choke point."""
        self._stepper(1)

    def isConnected(self, physicsClientId=None) -> bool:
        return self._session.open


@dataclass
class _Camera:
    """One view: its RGB+depth sensor, its co-located coded-handle sensor, calibration and frame counter."""
    rgb_sensor: int
    coded_sensor: int
    info: CameraInfo
    frame_id: int = 0


@dataclass(frozen=True)
class IKCandidate:
    """One IK solution with its quality: the forward kinematics of the solution (in the IK
    world) against the target, its distance from the joint limits and from the arm's current
    joints.

    :attr:`rank` orders the candidates of one round, lower is better.  A converged candidate
    (FK error within ``IK_SOLVE_TOLERANCE_M`` and ``IK_SOLVE_TOLERANCE_DEG``) comes before any
    that did not converge; among converged candidates one that stays clear of the limits (every
    joint at least ``IK_MIN_LIMIT_MARGIN_RAD`` inside its interval) comes before a saturated
    one.  Then, with an empty gripper, the candidate that moves the arm least from its current
    joints wins -- consecutive moves stay on one IK branch, so the open fingers descend onto
    the target instead of sweeping through it.  While an object is held (``holding``) the
    widest limit margin wins instead: the held body is rigidly attached and on MuJoCo the
    fingers' squeeze leaves the pads sunk into it, so a lift whose joint path starts by
    dragging it along the table stalls the arm, whereas the wide-margin branch lifts cleanly
    (measured over the catalog).  The remaining keys are the FK error and the travel.  A
    candidate that did not converge is ranked by its FK position error alone, which is what
    the move gate judges.
    """

    joints: tuple[float, ...]
    position_error_m: float
    orientation_error_deg: float
    limit_margin_rad: float
    travel_rad: float
    holding: bool = False

    @property
    def converged(self) -> bool:
        return (self.position_error_m <= IK_SOLVE_TOLERANCE_M
                and self.orientation_error_deg <= IK_SOLVE_TOLERANCE_DEG)

    @property
    def clear_of_limits(self) -> bool:
        return self.limit_margin_rad >= IK_MIN_LIMIT_MARGIN_RAD

    @property
    def rank(self) -> tuple[int, int, float, float, float]:
        if not self.converged:
            return (1, 0, self.position_error_m, self.travel_rad, -self.limit_margin_rad)
        continuity = (-self.limit_margin_rad, self.travel_rad) if self.holding else (self.travel_rad, -self.limit_margin_rad)
        return (0, 0 if self.clear_of_limits else 1, *continuity, self.position_error_m)


# ----------------------------------------------------------------------------------------
# The backend
# ----------------------------------------------------------------------------------------

class CoppeliaTableSim:
    """``TableSim``-compatible tabletop scene running inside a CoppeliaSim application.

    The PyBullet backend stays the default; this class is duck-typed against
    :class:`roboarm.sim.TableSim` so ``evaluate_scenario(..., sim_factory=...)`` and the
    shared placement oracle run unchanged.  Differences that matter to callers:

    * construction connects to a running app (``host``/``port``) and builds the scene while
      the simulation is stopped; ``gui`` is accepted for signature parity but the app's
      display mode is decided by how it was launched;
    * ``physics_engine`` is ``"mujoco"`` (default) or ``"bullet"`` (either case is accepted for
      ``engine``) and ``simulator_version`` is the application version string;
    * segmentation ids are CoppeliaSim object handles (``segmentation_scheme="coded_handle"``);
    * ``client`` is the remote API client (or an injected test double);
    * ``read_state()``/``get_body_pose``/``get_body_velocity``/``grasp_constraint_active``
      mirror ``TableSim`` (``step_count`` counts the steps taken through ``_step`` -- the
      single stepping path used by ``_advance``, the ``p`` shim and the placement oracle --
      and ``sim_time_s`` is the application clock since the arm reset); ``ee_quaternion_xyzw``
      follows PyBullet's EE-link frame convention at every pose reached through the IK, but
      not at the home pose, and ``joint_positions_rad`` is the native model's (see the module
      docstring), while the move gate and the fingertip guard judge the EE dummy's own
      orientation;
    * every IK round solves from several seeds and keeps the best candidate by
      :attr:`IKCandidate.rank` -- a converged candidate clear of the joint limits, then the
      least joint travel with an empty gripper or the widest limit margin while holding, the
      FK error last -- because a solve seeded only from the current joints saturates at the
      limits for most catalog targets;
    * ``home_settle_converged`` records whether the arm reset reached ``HOME_JOINTS`` within
      ``RESET_JOINT_TOLERANCE_RAD`` before the ``RESET_SETTLE_MAX_S`` cap; when it did not,
      the build still proceeds and a ``RuntimeWarning`` names the residual joint error;
    * ``reset()`` rebuilds the scene; ``close()`` removes exactly the handles this instance
      created (the gripper rig's included), leaves the rest of the application's scene alone,
      and can be repeated after a failed cleanup.
    """

    backend = "coppeliasim"
    physics_engine = "mujoco"
    width_cm = WORKSPACE_WIDTH_CM
    height_cm = WORKSPACE_HEIGHT_CM
    table_z = TABLE_Z_M
    move_tolerance_m = 0.02
    move_max_rounds = 4        # IK rounds per commanded move
    move_settle_blocks = 3     # 0.75 s blocks per round
    move_stall_cm = 0.1        # <0.1 cm improvement over a block/round = stalled
    min_tip_clearance_cm = 0.2
    move_orientation_tolerance_deg = 10.0
    time_step_s = TIME_STEP_S  # seconds per physics step, handed to the app while stopped
    step_count = 0             # physics steps taken through _step since the build/reset (reset steps excluded)

    def __init__(self, objects=None, *, gui: bool = False, client=None, host: str = DEFAULT_HOST,
                 port: int = DEFAULT_PORT, engine: str = "mujoco", panda_model: str | None = None,
                 auto_launch: bool = False, coppelia_bin: str = ""):
        self.physics_engine = str(engine).lower()   # "mujoco" | "bullet" (canonical lower case)
        engine_code(engine)  # validate before touching the application
        self.gui = gui
        self._scene_spec = [tuple(entry) for entry in objects] if objects is not None else [
            ("blue-cube", "blue", 35, 16, 5), ("red-cube", "red", 42, 42, 8)]
        self._panda_model = panda_model
        self._session = _CoppeliaSession(client, host, port, auto_launch=auto_launch, coppelia_bin=coppelia_bin)
        self.p = _PyBulletShim(self._session, self._step)
        self.objects: list[SimObject] = []
        self.body_colors: dict[int, str] = {}
        self.held: SimObject | None = None
        self._grasp_constraint: int | None = None
        self._attached_body_id: int | None = None   # body carried by the grasp sensor, if any
        self._tracked: list[int] = []      # every handle this instance created, in creation order (the
                                          # loaded model and the IK environment live in robot/_ik)
        self._closed = False
        self.simulator_version: str | None = None   # e.g. "4.10.0 rev0", read from the application
        self.step_count = 0
        self._clock_origin_s = 0.0         # app clock reading when the arm reset finished
        self.home_settle_converged = False   # set by _reset_arm: every arm joint within RESET_JOINT_TOLERANCE_RAD of HOME_JOINTS
        self.robot = None
        self.ee_link = None
        self.arm_joints: list[int] = []
        self._joint_limits: list[tuple[float, float]] = []   # (lower, upper) per arm joint
        self._ik_solution: tuple[float, ...] | None = None    # joints of the last accepted move
        self.gripper_joints: list[int] = []
        self.pads: list[int] = []
        self.hand = None
        self.table = None
        self.camera = None
        self.wrist_camera = None
        self._ik = None
        self._orientation = target_orientation_quaternion((0.0, -1.0, 0.0))
        try:
            self._session.connect()
            self.simulator_version = self._session.version_string(*self._session.program_version())
            self._build()
        except BaseException as exc:
            self._teardown_after_failure(exc)

    @property
    def client(self):
        """The remote API client in use (injected, or created by the backend)."""
        return self._session.client

    @classmethod
    def from_scenario(cls, scenario, *, gui: bool = False, **kwargs) -> "CoppeliaTableSim":
        """Build a simulator from a :class:`roboarm.scenarios.Scenario`."""
        return cls(scenario.objects, gui=gui, **kwargs)

    # -- construction -----------------------------------------------------------------
    def _track(self, handle: int) -> int:
        self._tracked.append(int(handle))
        return int(handle)

    def _untrack(self, handle: int) -> None:
        if int(handle) in self._tracked:
            self._tracked.remove(int(handle))

    def _panda_model_path(self) -> str:
        load_local_env()
        path = (self._panda_model or os.environ.get(PANDA_MODEL_ENV, "")).strip()
        if not path:
            app_path = self._session.string_param("stringparam_application_path")
            base = os.path.dirname(app_path) if os.path.isfile(app_path) else app_path
            path = os.path.join(base, PANDA_MODEL_RELATIVE_PATH)
        if not os.path.isfile(path):
            raise RuntimeError(f"Franka Emika Panda model not found at {path!r}; pass panda_model= or set "
                               f"{PANDA_MODEL_ENV} to the FrankaEmikaPanda.ttm inside the CoppeliaSim 4.10.0 install")
        return path

    def _build(self) -> None:
        session = self._session
        session.stop_and_wait()   # objects created while the simulation runs vanish when it stops
        expected_engine = engine_code(self.physics_engine)
        session.set_engine(expected_engine)
        actual_engine = session.engine_code()
        if actual_engine != expected_engine:
            raise RuntimeError(
                f"CoppeliaSim refused physics engine {self.physics_engine!r} "
                f"(requested code {expected_engine}, active code {actual_engine})"
            )
        session.set_gravity((0.0, 0.0, -9.81))
        session.set_time_step(TIME_STEP_S)
        self.table = session.create_cuboid(TABLE_SIZES_M, TABLE_COLOR_RGB, static=True,
                                           respondable=True, alias="roboarm_table", track=self._track)
        session.set_object_position(self.table, TABLE_CENTRE_M)
        for name, color, x_cm, y_cm, height_cm in self._scene_spec:
            if color not in COLORS:
                raise ValueError(f"unknown scene colour {color!r} for object {name!r}; choose from {sorted(COLORS)}")
            height_m = float(height_cm) / 100
            handle = session.create_cuboid((OBJECT_SIDE_M, OBJECT_SIDE_M, height_m),
                                           COLORS[color][0][:3], static=False, respondable=True,
                                           mass=OBJECT_MASS_KG, track=self._track)
            session.set_object_position(handle, (WORKSPACE_ORIGIN_M[0] + float(x_cm) / 100,
                                                 WORKSPACE_ORIGIN_M[1] + float(y_cm) / 100,
                                                 self.table_z + height_m / 2))
            self.objects.append(SimObject(name, color, handle, float(x_cm), float(y_cm), float(height_cm)))
            self.body_colors[handle] = color
        self._build_robot()
        self._build_cameras()
        session.set_stepping()
        session.start_simulation()
        self.step_count = 0
        self._reset_arm()

    def _build_robot(self) -> None:
        session, sim = self._session, self._session.sim
        self.robot = session.load_model(self._panda_model_path())
        # The model's child script overrides external joint targets; it belongs to the model
        # this instance loaded, so removing it keeps direct joint control possible.
        session.remove_objects([h for h in session.tree_objects(self.robot) if session.alias(h, -1) == "Script"])
        arm = [j for j in session.tree_objects(self.robot, sim.object_joint_type)
               if session.joint_type(j) == sim.joint_revolute]
        if len(arm) != len(HOME_JOINTS):
            raise RuntimeError(f"expected {len(HOME_JOINTS)} revolute arm joints in the Panda model, found {len(arm)}")
        self.arm_joints = arm
        self._joint_limits = [session.joint_interval(j) for j in arm]   # the IK candidates' limit margins
        self._ik_solution = None
        flange = [h for h in session.tree_objects(self.robot, sim.object_forcesensor_type)
                  if session.alias(h).endswith("connection")]
        if len(flange) != 1:
            raise RuntimeError(f"expected one flange force sensor ending in 'connection', found {len(flange)}")
        session.set_object_position(self.robot, ROBOT_ROOT_M)   # joint 2 where the URDF base puts it
        # The rig's objects are tracked from creation: until each is parented into the model tree
        # it sits at scene level, so a failure in between must still let the teardown remove it.
        hand = session.create_cuboid(HAND_SIZES_M, HAND_COLOR_RGB, static=False, respondable=False,
                                     mass=HAND_MASS_KG, alias="roboarm_hand", track=self._track)
        flange_position, flange_quaternion = session.object_pose(flange[0])
        session.set_object_pose(hand, flange_position + flange_quaternion)
        session.set_object_parent(hand, flange[0], True)
        self.hand = hand
        self.ee_link = session.create_dummy(0.005, "roboarm_ee", hand, EE_IN_HAND_M, track=self._track)
        finger_z = PAD_CENTRE_IN_HAND_M
        for side, name in ((+1, "left"), (-1, "right")):
            joint = session.create_prismatic_joint(f"roboarm_finger_{name}", hand, (0.0, 0.0, finger_z),
                                                   (-side * math.pi / 2, 0.0, 0.0), (0.0, FINGER_TRAVEL_M),
                                                   track=self._track)
            pad = session.create_cuboid(PAD_SIZES_M, PAD_COLOR_RGB, static=False, respondable=True,
                                        mass=PAD_MASS_KG, alias=f"roboarm_pad_{name}", track=self._track)
            session.set_object_parent(pad, joint, False)
            session.set_object_position(pad, (0.0, side * PAD_OFFSET_Y_M, finger_z), hand)
            session.set_object_orientation(pad, (0.0, 0.0, 0.0), hand)
            self.gripper_joints.append(joint)
            self.pads.append(pad)
        for joint in self.arm_joints + self.gripper_joints:
            session.set_joint_position_control(joint, ARM_MAX_FORCE_N if joint in self.arm_joints else FINGER_MAX_FORCE_N)
        self.p._robot_root = self.robot
        self.p._robot_shapes = set(session.tree_objects(self.robot, sim.object_shape_type))
        target_dummy = session.create_dummy(0.01, "roboarm_ik_target", sim.handle_world, (0.0, 0.0, 0.0),
                                            track=self._track)
        self._ik = session.ik_setup(self.robot, self.ee_link, target_dummy, self.arm_joints)
        left = session.object_position(self.pads[0], self.ee_link)
        right = session.object_position(self.pads[1], self.ee_link)
        self._orientation = target_orientation_quaternion(tuple(l - r for l, r in zip(left, right)))

    def _build_cameras(self) -> None:
        session = self._session
        workspace = WORKSPACE_CAMERA
        primary = self._create_camera("workspace", workspace["near_m"], workspace["far_m"], workspace["fov_deg"])
        # Looks along world -Z with image right = world +X and image up = world +Y (verified:
        # quaternion (0, 1, 0, 0), i.e. a rotation of pi about world Y).
        session.set_object_pose(primary.rgb_sensor, tuple(workspace["eye"]) + (0.0, 1.0, 0.0, 0.0))
        primary.info = self._camera_info(primary, workspace["eye"], workspace["target"], workspace["up"],
                                         workspace["fov_deg"], workspace["near_m"], workspace["far_m"])
        self.camera = primary
        self.wrist_camera = self._create_camera("wrist", WRIST_CAMERA["near_m"], WRIST_CAMERA["far_m"],
                                                WRIST_CAMERA["fov_deg"])
        # Mounted once in the EE frame (TableSim's eye local (0.05, 0, -0.105), optical axis
        # along the approach axis, image up = hand +X); it then follows the EE without per-capture
        # pose calls.  Verified live: quaternion (0, 0, -sqrt(0.5), sqrt(0.5)) = Rz(-pi/2).
        for handle in (self.wrist_camera.rgb_sensor, self.wrist_camera.coded_sensor):
            session.set_object_parent(handle, self.ee_link, False)
            session.set_object_pose(handle, WRIST_CAMERA["eye_local_m"] + WRIST_SENSOR_QUATERNION, self.ee_link)

    def _create_camera(self, name: str, near: float, far: float, fov_deg: float) -> _Camera:
        rgb = self._session.create_vision_sensor(FRAME_WIDTH, FRAME_HEIGHT, near, far, fov_deg,
                                                 f"roboarm_{name}_rgb", track=self._track)
        # Tracked like their parent: removing a parent in CoppeliaSim does NOT remove its children
        # (they are re-parented to the scene), so every created handle is removed explicitly.
        coded = self._session.create_vision_sensor(FRAME_WIDTH, FRAME_HEIGHT, near, far, fov_deg,
                                                   f"roboarm_{name}_coded", track=self._track)
        self._session.set_render_mode(coded, CODED_RENDER_MODE)
        self._session.set_object_parent(coded, rgb, False)          # co-located coded twin
        self._session.set_object_pose(coded, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), rgb)
        return _Camera(rgb, coded, self._camera_info(None, (0.0, 0.0, 0.0), (0.0, 0.0, -0.1), (0.0, 1.0, 0.0),
                                                     fov_deg, near, far))

    def _camera_info(self, camera, eye, target, up, fov_deg, near, far) -> CameraInfo:
        return CameraInfo(
            FRAME_WIDTH, FRAME_HEIGHT, float(near), float(far),
            look_at(eye, target, up), perspective(fov_deg, FRAME_WIDTH / FRAME_HEIGHT, near, far),
            tuple(float(v) for v in eye), tuple(float(v) for v in target), float(fov_deg), self.table_z,
            WORKSPACE_ORIGIN_M, segmentation_scheme="coded_handle",
            instance_colors=tuple((o.body_id, o.color) for o in self.objects))

    def _home_error_rad(self) -> float:
        """Largest distance of any arm joint from ``HOME_JOINTS``."""
        return max(abs(self._session.joint_position(j) - q) for j, q in zip(self.arm_joints, HOME_JOINTS))

    def _reset_arm(self) -> None:
        """Drive the arm to the home pose with open fingers and let it settle there.

        ``TableSim._reset_arm`` writes the pose directly and steps 60 x 1/240 s; here the
        position controller carries the arm from the model's default pose, so the reset
        steps ``RESET_SETTLE_S`` blocks until every arm joint is within
        ``RESET_JOINT_TOLERANCE_RAD`` of ``HOME_JOINTS`` and at most ``RESET_SETTLE_MAX_S``
        (the model's position controller needed about 0.5 s in practice; 0.25 s left joint 4
        0.23 rad short).  Hitting the cap does not fail the build: the outcome is recorded
        in ``home_settle_converged`` and, when the arm did not settle, a ``RuntimeWarning``
        names the residual error once per build.  Like ``TableSim._reset_arm``, the reset
        steps bypass the ``step_count`` clock, so a fresh simulator reports 0 steps and
        ``sim_time_s`` 0.
        """
        for joint, q in zip(self.arm_joints, HOME_JOINTS):
            self._session.set_joint_target(joint, q)
        for joint in self.gripper_joints:
            self._session.set_joint_target(joint, GRIPPER_OPEN_M)
        settled_s = 0.0
        while True:
            self._advance(RESET_SETTLE_S, self._raw_steps)
            settled_s += RESET_SETTLE_S
            error = self._home_error_rad()
            if error < RESET_JOINT_TOLERANCE_RAD or settled_s >= RESET_SETTLE_MAX_S - 1e-9:
                break
        self.home_settle_converged = error < RESET_JOINT_TOLERANCE_RAD
        if not self.home_settle_converged:
            warnings.warn(f"CoppeliaSim arm did not settle at the home pose within {RESET_SETTLE_MAX_S:g} s "
                          f"(max joint error {error:.3g} rad)", RuntimeWarning)
        self.step_count = 0
        self._clock_origin_s = self._session.simulation_time()

    # -- stepping ---------------------------------------------------------------------
    def _raw_steps(self, count: int, *, _check_running: bool = True) -> None:
        """Trigger ``count`` remote simulation steps without touching the step clock."""
        steps = int(count)
        if _check_running and steps > 0 and not (self._session.simulation_state() & self._session.sim.simulation_advancing):
            raise RuntimeError("CoppeliaSim simulation is not running; cannot step simulation")
        for _ in range(steps):
            self._session.step()

    def _step(self, count: int, *, _check_running: bool = True) -> None:
        """Advance ``count`` physics steps of 1/240 s; the stepping choke point ``_advance``,
        the shim and the placement oracle's settle all go through (and it feeds ``step_count``)."""
        steps = _validate_step_count(count)
        self._raw_steps(steps, _check_running=_check_running)
        self.step_count += steps

    def _advance(self, seconds: float, stepper=None) -> int:
        """Step until the simulation clock advances by ``seconds`` (guard: expected steps + 40)."""
        stepper = self._step if stepper is None else stepper
        if seconds > 0 and not (self._session.simulation_state() & self._session.sim.simulation_advancing):
            raise RuntimeError("CoppeliaSim simulation is not running; cannot advance simulation clock")
        start = self._session.simulation_time()
        last_time = start
        limit = int(seconds / TIME_STEP_S) + 40
        steps = 0
        while last_time - start < seconds - 1e-9 and steps < limit:
            if stepper in (self._step, self._raw_steps):
                stepper(1, _check_running=False)
            else:
                stepper(1)
            steps += 1
            now = self._session.simulation_time()
            if now <= last_time:
                if not (self._session.simulation_state() & self._session.sim.simulation_advancing):
                    raise RuntimeError("CoppeliaSim simulation stopped while advancing")
                raise RuntimeError(f"CoppeliaSim simulation clock did not advance after step {steps}")
            last_time = now
        if seconds > 0 and steps > 0 and last_time <= start:
            raise RuntimeError(f"CoppeliaSim simulation clock did not advance after {steps} steps")
        return steps

    # -- state ------------------------------------------------------------------------
    def read_state(self) -> SimState:
        """Backend-neutral snapshot of the simulator state (see :mod:`roboarm.state`).

        Simulator ground truth for diagnostics and GUI display only; never model-visible.
        ``sim_time_s`` is the application's simulation clock (``sim.getSimulationTime()``)
        measured from the end of the arm reset, and ``step_count`` the steps taken through
        ``_step`` since then.  Poses and velocities are world-frame, JSON-plain tuples.
        ``ee_quaternion_xyzw`` is the EE dummy's orientation composed with a 180 degree
        rotation about the approach axis, which expresses it in PyBullet's EE-link frame
        convention at every pose reached through the IK: a reached move target reads
        (1, 0, 0, 0) exactly like the PyBullet backend.  At the home pose it is not
        comparable with the PyBullet backend's (the two models' joint zeros differ; see
        the module docstring).
        """
        self._ensure_usable("read_state")
        position, quaternion = self._session.object_pose(self.ee_link)
        held_id = int(self.held.body_id) if self.held is not None else None
        objects = []
        for obj in self.objects:
            obj_position, obj_quaternion = self.get_body_pose(obj.body_id)
            linear, angular = self.get_body_velocity(obj.body_id)
            objects.append(ObjectState(int(obj.body_id), obj.object_id, obj.color, obj_position, obj_quaternion,
                                       linear, angular, obj.body_id == held_id))
        return SimState(
            backend=self.backend,
            physics_engine=self.physics_engine,
            sim_time_s=self._session.simulation_time() - self._clock_origin_s,
            step_count=self.step_count,
            joint_positions_rad=tuple(self._session.joint_position(j) for j in self.arm_joints),
            finger_positions=tuple(self._session.joint_position(j) for j in self.gripper_joints),
            ee_position_m=tuple(float(v) for v in position),
            ee_quaternion_xyzw=quaternion_multiply(quaternion, EE_PYBULLET_FRAME_QUATERNION),
            objects=tuple(objects),
            held_id=held_id,
        )

    def get_body_pose(self, body_id: int) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """World-frame ``(position_m, quaternion_xyzw)`` of a scene object as plain floats.

        Raises ``ValueError`` naming the id when the application knows no such object and
        the session is still connected; a transport failure keeps its ``RuntimeError``.
        """
        self._ensure_usable("get_body_pose")
        bid = _coerce_body_id(body_id)
        try:
            position, quaternion = self._session.object_pose(bid)
        except RuntimeError as exc:
            if not self._session.open or "did not answer" in str(exc):
                raise   # transport failure: keep the backend's own error
            raise ValueError(f"unknown body_id {body_id!r}") from exc
        return tuple(float(v) for v in position), tuple(float(v) for v in quaternion)

    def get_body_velocity(self, body_id: int) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """World-frame ``(linear_m_s, angular_rad_s)`` of a scene object (same contract as
        :meth:`get_body_pose`)."""
        self._ensure_usable("get_body_velocity")
        bid = _coerce_body_id(body_id)
        try:
            linear, angular = self._session.object_velocity(bid)
        except RuntimeError as exc:
            if not self._session.open or "did not answer" in str(exc):
                raise
            raise ValueError(f"unknown body_id {body_id!r}") from exc
        return tuple(float(v) for v in linear), tuple(float(v) for v in angular)

    def get_body_aabb(self, body_id: int) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """World-frame axis-aligned bounding box ``(min_m, max_m)`` of a scene shape
        (same contract as :meth:`get_body_pose`)."""
        self._ensure_usable("get_body_aabb")
        bid = _coerce_body_id(body_id)
        try:
            return self.p.getAABB(bid, -1)
        except RuntimeError as exc:
            if not self._session.open or "did not answer" in str(exc):
                raise
            raise ValueError(f"unknown body_id {body_id!r}") from exc

    @property
    def grasp_constraint_active(self) -> bool:
        """True while the gripper holds an object through the grasp attachment."""
        return self._grasp_constraint is not None

    # -- sensing ----------------------------------------------------------------------
    def capture(self) -> CameraFrame:
        """Render the fixed workspace view and the EE-mounted wrist view (RGB, depth, coded handles)."""
        self._ensure_usable("capture")
        position, quaternion = self._session.object_pose(self.ee_link)
        rotation = quat_to_matrix(quaternion)
        eye, target, up = (tuple(rotation @ np.asarray(WRIST_CAMERA[key])) for key in
                           ("eye_local_m", "target_local_m", "up_local"))
        eye = tuple(float(position[i]) + eye[i] for i in range(3))
        target = tuple(float(position[i]) + target[i] for i in range(3))
        primary = self._capture_view(self.camera)
        wrist = self._capture_view(self.wrist_camera, eye, target, up)
        return replace(primary, auxiliary_frames=(wrist,))

    def _capture_view(self, camera: _Camera, eye=None, target=None, up=None) -> CameraFrame:
        session = self._session
        if eye is not None:
            camera.info = self._camera_info(camera, eye, target, up, camera.info.fov_deg,
                                            camera.info.near_m, camera.info.far_m)
        # Depth is read right after the NORMAL sensor is handled (a coded render leaves a
        # different depth buffer behind); rendering needs the simulation to be advancing.
        if not self._session.simulation_state() & self._session.sim.simulation_advancing:
            raise RuntimeError("CoppeliaTableSim.capture needs a running simulation (vision sensors only render while advancing)")
        session.render(camera.rgb_sensor)
        depth = session.vision_depth(camera.rgb_sensor)
        rgb = session.vision_image(camera.rgb_sensor)
        session.render(camera.coded_sensor)
        segmentation = decode_coded_image(session.vision_image(camera.coded_sensor))
        camera.frame_id += 1
        return CameraFrame(camera.frame_id, time.time(), rgb, depth, segmentation, camera.info)

    # -- actions ----------------------------------------------------------------------
    def _ee_pose(self):
        return self._session.object_pose(self.ee_link)

    def _limit_margin(self, joints) -> float:
        """Smallest distance of any arm joint in ``joints`` to an end of its interval
        (negative when outside; a cyclic joint's interval is infinite)."""
        return min(min(float(q) - lower, upper - float(q)) for q, (lower, upper) in zip(joints, self._joint_limits))

    def _ik_seeds(self, current) -> list[list[float]]:
        """The seeds of one IK round in tie-break order: the current joints, the previous
        accepted solution, ``HOME_JOINTS`` and ``IK_SEEDS``; a seed equal to an earlier one
        is skipped."""
        seeds = [[float(v) for v in current]]
        earlier = (self._ik_solution,) if self._ik_solution is not None else ()
        for seed in earlier + (HOME_JOINTS,) + IK_SEEDS:
            candidate = [float(v) for v in seed]
            if candidate not in seeds:
                seeds.append(candidate)
        return seeds

    def _ik_candidate(self, target, orientation, current) -> IKCandidate | None:
        """Score the IK world's current joint vector against the target (forward kinematics
        in the IK world) and its travel from ``current``.  ``None`` when the IK world cannot
        be read: the fingertip guard, which needs the same read, then reports the failure as
        a closed rejection."""
        env, _group, ik_joints, ik_tip, _ik_target = self._ik
        joints = tuple(self._session.ik_joint_positions(env, ik_joints))
        try:
            position, quaternion = self._session.ik_tip_pose(env, ik_tip)
        except RuntimeError:
            return None
        travel = sum(abs(float(q) - float(c)) for q, c in zip(joints, current))
        return IKCandidate(joints, math.dist(position, target), _orientation_error_deg(quaternion, orientation),
                           self._limit_margin(joints), travel, holding=self.held is not None)

    def _solve_ik(self, target, orientation) -> list[float]:
        """One IK round: solve from every seed (:meth:`_ik_seeds`, the IK world is synced
        from the scene first) and return the best candidate's arm joint positions
        (:attr:`IKCandidate.rank`).  When no candidate could be scored the first seed is
        returned unsolved.  The scene is never written by IK; the IK world is left at the
        returned solution."""
        env, group, ik_joints, _ik_tip, ik_target = self._ik
        self._session.ik_sync(env, group)
        current = self._session.ik_joint_positions(env, ik_joints)
        self._session.ik_set_target_pose(env, ik_target, tuple(target) + tuple(orientation))
        best: IKCandidate | None = None
        first_seed: list[float] | None = None
        for seed in self._ik_seeds(current):
            first_seed = seed if first_seed is None else first_seed
            self._session.ik_set_joint_positions(env, ik_joints, seed)
            self._session.ik_handle_group(env, group)
            candidate = self._ik_candidate(target, orientation, current)
            if candidate is not None and (best is None or candidate.rank < best.rank):
                best = candidate
        joints = list(best.joints) if best is not None else list(first_seed)
        self._session.ik_set_joint_positions(env, ik_joints, [float(q) for q in joints])
        return joints

    def _predicted_min_tip_z_above_table_cm(self, joints) -> float:
        """Lowest pad corner (cm above the table) at the IK candidate pose.

        Forward kinematics runs in the IK world only (the scene is untouched): the IK joints
        are set to the candidate, the EE pose read from the IK tip, and the pads' corner
        points (with the fingers' CURRENT positions) transformed by that pose.
        """
        env, _group, ik_joints, ik_tip, _ik_target = self._ik
        self._session.ik_set_joint_positions(env, ik_joints, [float(q) for q in joints[:len(self.arm_joints)]])
        position, quaternion = self._session.ik_tip_pose(env, ik_tip)
        fingers = [self._session.joint_position(j) for j in self.gripper_joints]
        return (lowest_point_z(position, quaternion, pad_corners_in_ee(fingers)) - self.table_z) * 100

    def preview_move(self, action: Action) -> dict:
        """Shadow rehearsal verdict via the IK world (see ``TableSim.preview_move``).

        The IK solve and the candidate forward kinematics run entirely in
        the IK environment (synced from the scene joints, re-synced by the
        next solve exactly as the fingertip guard already leaves IK joints
        at its candidate); the scene itself is never written and no
        simulation steps are taken. When the IK environment is unavailable
        the verdict says so explicitly (``supported: False``) instead of
        fabricating a prediction.
        """
        if self._ik is None:
            return _unsupported_rehearsal_verdict(
                action, "preview_move unsupported: CoppeliaSim IK environment is not available")
        verdict = _rehearsal_base_verdict(action)
        if action.kind != "move":
            verdict["reasons"] = ["preview_move applies to move actions only"]
            return verdict
        if None in (action.x_cm, action.y_cm, action.z_cm):
            verdict["workspace_ok"] = False
            verdict["feasible"], verdict["would_reject"] = False, True
            verdict["reachable"] = False
            verdict["reasons"] = ["move requires x, y, z in workspace cm"]
            return verdict
        x, y, z = action.x_cm, action.y_cm, action.z_cm
        verdict["workspace_ok"] = bool(
            0 <= x <= self.width_cm and 0 <= y <= self.height_cm and 0 <= z <= WORKSPACE_MAX_Z_CM)
        if not verdict["workspace_ok"]:
            verdict["feasible"], verdict["would_reject"] = False, True
            verdict["reachable"] = False
            verdict["reasons"] = [
                f"target is outside the {WORKSPACE_WIDTH_CM:g} x {WORKSPACE_HEIGHT_CM:g} "
                f"x {WORKSPACE_MAX_Z_CM:g} cm workspace"]
            return verdict
        target = workspace_target_m(x, y, z, self.table_z)
        orientation = self._orientation
        try:
            joints = self._solve_ik(target, orientation)
            if len(joints) < len(self.arm_joints):
                verdict["feasible"], verdict["would_reject"] = False, True
                verdict["reachable"] = False
                verdict["reasons"] = [f"inverse kinematics returned {len(joints)} joints "
                                      f"(expected at least {len(self.arm_joints)})"]
                return verdict
            env, _group, ik_joints, ik_tip, _ik_target = self._ik
            self._session.ik_set_joint_positions(
                env, ik_joints, [float(q) for q in joints[:len(self.arm_joints)]])
            ee_pos, ee_orn = self._session.ik_tip_pose(env, ik_tip)
            min_tip_cm = self._predicted_min_tip_z_above_table_cm(joints)
            fingers = [self._session.joint_position(j) for j in self.gripper_joints]
            rotation = quat_to_matrix(ee_orn)
            corners = []
            for corner in pad_corners_in_ee(fingers):
                rotated = rotation @ np.asarray(corner, dtype=float)
                corners.append(tuple(float(ee_pos[i] + rotated[i]) for i in range(3)))
            gripper_min = [min(corner[i] for corner in corners) for i in range(3)]
            gripper_max = [max(corner[i] for corner in corners) for i in range(3)]
            collisions = []
            for obj in self.objects:
                if obj is self.held:
                    continue  # travels with the gripper; current AABB is not its candidate pose
                obj_min, obj_max = self.p.getAABB(obj.body_id)
                if _aabbs_overlap(gripper_min, gripper_max, obj_min, obj_max):
                    collisions.append(obj.object_id)
        except Exception as exc:
            verdict["feasible"], verdict["would_reject"] = False, True
            verdict["reachable"] = False
            verdict["reasons"] = [f"rehearsal check failed ({type(exc).__name__}: {exc})"]
            return verdict
        position_error_m = math.dist(ee_pos, target)
        orientation_error = _orientation_error_deg(ee_orn, orientation)
        verdict["predicted_position_error_cm"] = round(position_error_m * 100, 3)
        verdict["predicted_orientation_error_deg"] = round(orientation_error, 3)
        verdict["reachable"] = _move_accepted(position_error_m, orientation_error,
                                              self.move_tolerance_m,
                                              self.move_orientation_tolerance_deg)
        verdict["tip_clearance_cm"] = round(min_tip_cm, 3)
        verdict["tip_guard_pass"] = bool(min_tip_cm >= self.min_tip_clearance_cm)
        verdict["predicted_object_collisions"] = collisions
        verdict["candidate_ee_world_m"] = [round(float(v), 6) for v in ee_pos]
        verdict["candidate_gripper_aabb_world_m"] = [
            [round(float(v), 6) for v in gripper_min],
            [round(float(v), 6) for v in gripper_max]]
        reasons = []
        if position_error_m > self.move_tolerance_m:
            reasons.append(f"predicted position error {position_error_m * 100:.2f} cm exceeds "
                           f"{self.move_tolerance_m * 100:.1f} cm")
        elif orientation_error > self.move_orientation_tolerance_deg:
            reasons.append(f"predicted orientation error {orientation_error:.1f} deg exceeds "
                           f"{self.move_orientation_tolerance_deg:.1f} deg")
        if not verdict["tip_guard_pass"]:
            reasons.append(f"predicted fingertip height {min_tip_cm:.2f} cm above the table "
                           f"(minimum {self.min_tip_clearance_cm:.2f} cm)")
        verdict["reasons"] = reasons
        verdict["feasible"] = bool(verdict["reachable"] and verdict["tip_guard_pass"])
        verdict["would_reject"] = not verdict["feasible"]
        return verdict

    def execute(self, action: Action) -> ActionResult:
        """Same protocol, bounds, settle logic and detail strings as ``TableSim.execute``."""
        self._ensure_usable("execute")
        if action.kind == "move":
            if None in (action.x_cm, action.y_cm, action.z_cm):
                return ActionResult(False, "move requires x, y, z in workspace cm")
            x, y, z = action.x_cm, action.y_cm, action.z_cm
            if not all(_is_real_not_bool(v) and math.isfinite(float(v)) for v in (x, y, z)):
                return ActionResult(False, "move requires finite numeric x, y, z in workspace cm")
            if not (0 <= x <= self.width_cm and 0 <= y <= self.height_cm and 0 <= z <= WORKSPACE_MAX_Z_CM):
                return ActionResult(False, f"target is outside the {WORKSPACE_WIDTH_CM:g} x {WORKSPACE_HEIGHT_CM:g} x "
                                           f"{WORKSPACE_MAX_Z_CM:g} cm workspace")
            target = workspace_target_m(x, y, z, self.table_z)
            orientation = self._orientation
            lift = self._lift_before_transport(target)
            if lift is not None:
                result = self._move_to(lift, orientation)
                if not result.accepted:
                    return result
            return self._move_to(target, orientation)
        if action.kind == "gripper" and action.state in ("open", "closed"):
            if action.state == "closed" and (self.held is not None or self._grasp_constraint is not None):
                held_id = self.held.object_id if self.held is not None else "an object"
                return ActionResult(False, f"grasp failed: gripper already holding {held_id}; "
                                           f"open the gripper before closing again")
            width = GRIPPER_OPEN_M if action.state == "open" else GRIPPER_CLOSED_M
            for joint in self.gripper_joints:
                self._session.set_joint_target(joint, width)
            self._advance(GRIPPER_SETTLE_S)
            if action.state == "closed":
                candidates = self._grasp_candidates()
                if len(candidates) == 0:
                    return ActionResult(False, "grasp failed: gripper closed without both fingers "
                                               "contacting a single scene object")
                if len(candidates) > 1:
                    return ActionResult(False, "grasp failed: gripper closed with both fingers contacting "
                                               "multiple scene objects (ambiguous grasp)")
                # Contact is required first; the force sensor then carries the object as a
                # rigid link (a dynamic body, never frozen) exactly like PyBullet's fixed constraint.
                held = candidates[0]
                self._release_grasp()   # defensive: at most one attachment can ever exist
                sensor = self._attach(held)
                self._grasp_constraint = sensor
                self.held = held
            else:
                self._release_grasp()   # fingers open while still attached, then the object is released
            return ActionResult(True, "parallel jaw gripper " + action.state)
        return ActionResult(False, "unknown or malformed action")

    def _lift_before_transport(self, target) -> tuple[float, float, float] | None:
        """While an object is held, a move that raises the end-effector and moves it sideways
        is executed as an in-place lift to the target height first: ``(current EE x, current EE
        y, target z)``, else ``None``.

        The arm moves in joint space between IK solutions, and with the object rigidly attached
        a lateral move from a grasp pose can start by dragging it along the table; on MuJoCo the
        position controller then stalls and the move ends tens of centimetres short (measured on
        4.10.0 rev0: ``edge_to_edge`` seeds 0 and 2, 40 cm, with every grasp and every later
        move otherwise succeeding).  Lifting clear of the table first costs one extra settle
        per transport.  Descents and moves with an empty gripper are not split, so PyBullet's
        action semantics (one target, one acceptance gate) are unchanged: the lift target is
        judged by the same gate, and a failed lift fails the move with the same detail strings.
        A target (nearly) straight above the end-effector (lateral offset below
        ``LIFT_FIRST_MIN_LATERAL_M``) is not split either: the commanded move already is the
        lift, so the separate stage would only settle twice (1.50 s instead of 0.75 s)."""
        if self.held is None:
            return None
        position, _quaternion = self._ee_pose()
        if (target[2] - position[2] < LIFT_FIRST_MIN_RISE_M
                or math.hypot(target[0] - position[0], target[1] - position[1]) < LIFT_FIRST_MIN_LATERAL_M):
            return None
        return (position[0], position[1], target[2])

    def _move_to(self, target, orientation) -> ActionResult:
        """The four-round IK move of ``TableSim.execute`` (tip guard, settle blocks, dual gate,
        stall rule, terminal rejects) toward one world-frame ``target``; the detail strings are
        ``TableSim``'s.  Called once per move, or twice when :meth:`_lift_before_transport`
        splits a move while holding into an in-place lift and the lateral move."""
        prev_round_err_m = None
        error = math.inf
        orientation_error = math.inf
        for _round in range(self.move_max_rounds):
            joints = self._solve_ik(target, orientation)
            if (
                joints is None
                or len(joints) < len(self.arm_joints)
                or not all(
                    isinstance(q, numbers.Real) and not isinstance(q, (bool, np.bool_)) and math.isfinite(float(q))
                    for q in joints[:len(self.arm_joints)]
                )
            ):
                return ActionResult(
                    False,
                    "move rejected before execution: IK returned incomplete or non-finite joint solution",
                )
            try:
                min_tip_cm = self._predicted_min_tip_z_above_table_cm(joints)
            except Exception as exc:  # fail closed: the guard is a safety invariant
                return ActionResult(False, f"move rejected: fingertip clearance check failed "
                                           f"({type(exc).__name__}: {exc})")
            if not math.isfinite(min_tip_cm):
                return ActionResult(
                    False,
                    f"move rejected before execution: predicted fingertip height is non-finite ({min_tip_cm!r})",
                )
            if min_tip_cm < self.min_tip_clearance_cm:
                return ActionResult(False,
                    f"move rejected before execution: predicted fingertip height {min_tip_cm:.2f} cm "
                    f"above the table (minimum {self.min_tip_clearance_cm:.2f} cm); increase z_cm")
            for joint, q in zip(self.arm_joints, joints[:len(self.arm_joints)]):
                self._session.set_joint_target(joint, q)
            prev_block_err_m = None
            for _block in range(self.move_settle_blocks):
                self._advance(MOVE_BLOCK_S)   # first block == the pre-rounds behaviour
                position, quaternion = self._ee_pose()
                error = math.dist(position, target)
                orientation_error = _orientation_error_deg(quaternion, orientation)
                # Both gates must pass; orientation is judged only when position passes.
                if _move_accepted(error, orientation_error, self.move_tolerance_m,
                                  self.move_orientation_tolerance_deg):
                    self._ik_solution = tuple(float(q) for q in joints[:len(self.arm_joints)])   # a seed for later rounds
                    return ActionResult(True, f"Panda arm reached target (position error {error * 100:.1f} cm, "
                                              f"orientation error {orientation_error:.1f} deg)")
                if error <= self.move_tolerance_m:
                    break  # position passes, orientation fails -> next re-IK round
                if prev_block_err_m is not None and (prev_block_err_m - error) * 100 < self.move_stall_cm:
                    break  # settling stalled -> fresh IK round
                prev_block_err_m = error
            if error <= self.move_tolerance_m:
                continue  # orientation-only failure: all rounds before terminal reject
            if prev_round_err_m is not None and (prev_round_err_m - error) * 100 < self.move_stall_cm:
                break  # re-IK stopped helping -> reject below
            prev_round_err_m = error
        if not math.isfinite(error) or error > self.move_tolerance_m:
            return ActionResult(False, f"move failed: end-effector position error {error * 100:.1f} cm "
                                       f"exceeds 2.0 cm")
        return ActionResult(False, f"move failed: end-effector orientation error {orientation_error:.1f} deg "
                                   f"exceeds {self.move_orientation_tolerance_deg:.1f} deg "
                                   f"(position error {error * 100:.1f} cm)")

    def _grasp_candidates(self) -> list[SimObject]:
        """Scene objects contacted by BOTH pads (a single pad touching is not a grasp)."""
        pads = set(self.pads)
        contacting: dict[int, set[int]] = {}
        for pad in self.pads:
            for first, second in self._session.contact_pairs(pad):
                other = second if first == pad else first
                if other in self.body_colors:
                    contacting.setdefault(other, set()).add(pad)
        return [o for o in self.objects if pads <= contacting.get(o.body_id, set())]

    def _attach(self, obj: SimObject) -> int:
        """Rigidly carry ``obj`` through a force sensor parented to the hand; returns the sensor handle."""
        session = self._session
        sensor = session.create_force_sensor(track=self._track)
        try:
            session.set_object_parent(sensor, self.hand, False)
            session.set_object_position(sensor, GRASP_SENSOR_IN_HAND_M, self.hand)
            session.set_object_parent(obj.body_id, sensor, True)
        except Exception:
            try:
                session.remove_objects([sensor])
            except Exception:
                pass
            self._untrack(sensor)
            raise
        self._attached_body_id = int(obj.body_id)
        return sensor

    def _release_grasp(self) -> None:
        """Detach the held object from its force sensor (keep-in-place) and clear the grasp state."""
        if self._grasp_constraint is not None:
            if self._attached_body_id is not None:
                self._session.set_object_parent(self._attached_body_id, self._session.sim.handle_world, True)
                self._attached_body_id = None
                self.held = None
            self._session.remove_objects([self._grasp_constraint])
            self._untrack(self._grasp_constraint)
            self._grasp_constraint = None
        self._attached_body_id = None
        self.held = None

    # -- lifecycle --------------------------------------------------------------------
    def reset(self) -> None:
        """Stop, remove everything this instance created, and rebuild the scene from the same object list.

        If the teardown or the rebuild fails, whatever it created stays registered and is removed
        by the next ``reset()`` or ``close()``.
        """
        self._ensure_usable("reset")
        self._teardown(close_session=False)
        self._build()

    def close(self) -> None:
        """Stop the simulation, remove exactly the handles this instance created, and disconnect.

        Idempotent, and repeatable after a failure: a cleanup failure is reported (as
        ``RuntimeError``) after every stage has been attempted, the handles a failed stage was
        to remove stay registered and the session stays connected, so a second ``close()``
        removes what is left and disconnects.
        """
        if self._closed and not self._cleanup_pending():
            return
        self._closed = True
        self._teardown()

    def _handles_pending(self) -> bool:
        """True while handles this instance created may still be in the application."""
        return bool(self._tracked) or self.robot is not None or self._ik is not None

    def _cleanup_pending(self) -> bool:
        """True while a ``close()`` still has work: handles that may be in the application, or a
        session that is not disconnected yet."""
        return self._handles_pending() or self._session.sim is not None

    def _ensure_usable(self, operation: str) -> None:
        if self._closed:
            raise RuntimeError(f"cannot {operation} a closed CoppeliaTableSim")

    def _teardown_after_failure(self, exc: BaseException) -> None:
        try:
            self._teardown()
        except RuntimeError as cleanup_exc:
            try:
                self._session.close()   # nobody can repeat the cleanup of a constructor that failed
            except RuntimeError as close_exc:
                cleanup_exc = RuntimeError(f"{cleanup_exc}; {close_exc}")
            raise RuntimeError(f"{exc}; cleanup after this failure also failed: {cleanup_exc}") from exc
        raise exc

    def _teardown(self, close_session: bool = True) -> None:
        """Run every teardown stage, then forget the scene state.

        A stage that fails keeps the handles it was to remove (so a repeated call removes them)
        and its error.  The session is disconnected only when every stage succeeded: a failed
        ``close()`` keeps it so that the call can be repeated against the application.
        """
        session = self._session
        errors: list[str] = []
        if self._handles_pending():
            if session.sim is None:
                errors.append("the session is closed, so the registered handles cannot be removed")
            else:
                for name, stage in self._teardown_stages():
                    try:
                        stage()
                    except RuntimeError as cleanup_exc:
                        errors.append(f"{name}: {cleanup_exc}")
        self.objects, self.body_colors = [], {}
        self.held = self._grasp_constraint = self._attached_body_id = None
        self.ee_link = self.hand = self.table = None
        self.arm_joints, self.gripper_joints, self.pads = [], [], []
        self._joint_limits, self._ik_solution = [], None
        self.camera = self.wrist_camera = None
        self.p._robot_root = None
        self.p._robot_shapes = set()
        if close_session and not errors:
            session.close()
        if errors:
            raise RuntimeError("CoppeliaTableSim cleanup failed: " + "; ".join(errors))

    def _teardown_stages(self):
        """``(name, stage)`` pairs in execution order.  A stage that succeeds forgets its own
        handles; one that fails keeps them, so the teardown can be repeated."""
        session = self._session

        def remove_tracked():
            session.remove_objects(list(reversed(self._tracked)))
            self._tracked = []

        def remove_model():
            session.remove_model(self.robot)
            self.robot = None

        def erase_ik():
            session.ik_erase(self._ik[0])
            self._ik = None

        yield "stop_and_wait", session.stop_and_wait
        # Tracked handles first, newest first (children before their parents): CoppeliaSim
        # re-parents the children of a removed object to the scene instead of removing them, so
        # every handle is listed explicitly -- the wrist sensors, which are parented inside the
        # model tree and would otherwise vanish with it (making a second removal fail), and the
        # gripper rig (hand, EE dummy, finger joints, pads), which lives in that tree as well.
        yield "remove_objects", remove_tracked
        if self.robot is not None:
            yield "remove_model", remove_model
        if self._ik is not None:
            yield "ik_erase", erase_ik

    def __enter__(self) -> "CoppeliaTableSim":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


__all__ = [
    "ARM_MAX_FORCE_N",
    "AUTO_LAUNCH_POLL_INTERVAL_S",
    "AUTO_LAUNCH_TERM_TIMEOUT_S",
    "AUTO_LAUNCH_TIMEOUT_S",
    "BACKGROUND_SEGMENTATION_ID",
    "CLIENT_PACKAGE",
    "CODED_RENDER_MODE",
    "CoppeliaTableSim",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "EE_IN_HAND_M",
    "EE_PYBULLET_FRAME_QUATERNION",
    "ENGINES",
    "FINGER_JOINT_SIZES_M",
    "FINGER_MAX_FORCE_N",
    "FINGER_TRAVEL_M",
    "FRAME_HEIGHT",
    "FRAME_WIDTH",
    "GRASP_SENSOR_IN_HAND_M",
    "GRIPPER_CLOSED_M",
    "GRIPPER_OPEN_M",
    "GRIPPER_SETTLE_S",
    "HAND_COLOR_RGB",
    "HAND_MASS_KG",
    "HAND_SIZES_M",
    "HOME_JOINTS",
    "IKCandidate",
    "IK_DAMPING",
    "IK_MAX_ITERATIONS",
    "IK_METHOD",
    "IK_MIN_LIMIT_MARGIN_RAD",
    "IK_SEEDS",
    "IK_SOLVE_TOLERANCE_DEG",
    "IK_SOLVE_TOLERANCE_M",
    "INSTALL_HINT",
    "LIFT_FIRST_MIN_LATERAL_M",
    "LIFT_FIRST_MIN_RISE_M",
    "MOVE_BLOCK_S",
    "OBJECT_MASS_KG",
    "OBJECT_SIDE_M",
    "PAD_CENTRE_IN_HAND_M",
    "PAD_COLOR_RGB",
    "PAD_MASS_KG",
    "PAD_OFFSET_Y_M",
    "PAD_SIZES_M",
    "PAD_TIP_PAST_EE_M",
    "PANDA_MODEL_ENV",
    "PANDA_MODEL_RELATIVE_PATH",
    "PANDA_ROOT_IN_URDF_BASE_M",
    "PORT_CHECK_TIMEOUT_S",
    "RECEIVE_TIMEOUT_MS",
    "RESET_JOINT_TOLERANCE_RAD",
    "RESET_SETTLE_MAX_S",
    "RESET_SETTLE_S",
    "ROBOT_BASE_M",
    "ROBOT_ROOT_M",
    "STOP_TIMEOUT_S",
    "TABLE_CENTRE_M",
    "TABLE_COLOR_RGB",
    "TABLE_SIZES_M",
    "TIME_STEP_S",
    "WORKSPACE_CAMERA",
    "WRIST_CAMERA",
    "WRIST_SENSOR_QUATERNION",
    "decode_coded_image",
    "engine_code",
    "euler_from_quaternion",
    "invert_transform",
    "look_at",
    "lowest_point_z",
    "matrix_to_quat",
    "multiply_transforms",
    "pad_corners_in_ee",
    "perspective",
    "port_open",
    "quat_to_matrix",
    "quaternion_conjugate",
    "quaternion_multiply",
    "rotate_vector",
    "sensor_angle_rad",
    "sensor_pose",
    "target_orientation_quaternion",
    "workspace_target_m",
]
