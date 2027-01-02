"""Fake remote client tests for ``roboarm.coppelia_sim`` (no CoppeliaSim app, no zmq package).

``FakeRemoteClient`` is a compact in-memory model of the CoppeliaSim surface the backend
uses: a handle registry with a parent/pose hierarchy (removing a parent re-parents its
children; objects created while running vanish at stop, as in the application), a code-built
Panda chain with pybullet_data's ``panda.urdf`` joint origins and a damped-least-squares
``simIK`` stand-in, a stepping clock, AABB contacts, gravity-settled cuboids and pinhole
ray-cast vision buffers (RGB, planar depth and colour-coded handles) rendered in CoppeliaSim's
sensor convention (bottom-up rows, image right = sensor -x, image up = sensor +y).  Every
remote call is recorded in ``client.calls`` as ``(function, args)`` so tests assert call order
and step accounting.  The scripted ``evaluate_scenario`` episodes run end to end through
``capture()`` and the real ``perceive()`` (nothing patched).
"""
from __future__ import annotations

from pathlib import Path
import tempfile

from dataclasses import asdict, replace
import json
import math
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, patch
import warnings

import numpy as np

from benchmarks import coppelia_smoke
from roboarm.backends.coppelia import sim as cs
from roboarm.backends import sim_factory_for
from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.evaluation import evaluate_scenario
from roboarm.perception import BACKGROUND_SEGMENTATION_ID, perceive
from roboarm.scenarios import make_scenario
from roboarm.settings import CoppeliaSettings
from roboarm.state import SimState
from roboarm.types import Action, ActionResult
from roboarm.verification import PLACEMENT_SETTLE_STEPS, verify_placement

DEFAULT_SCENE = (("blue-cube", "blue", 35, 16, 5), ("red-cube", "red", 42, 42, 8))
# A fake application directory holding an (empty) Panda model file, so the backend's
# local "model file exists" check passes without a CoppeliaSim install.
APP_DIR = tempfile.mkdtemp(prefix="roboarm-fake-coppelia-")
PANDA_MODEL = os.path.join(APP_DIR, cs.PANDA_MODEL_RELATIVE_PATH)
os.makedirs(os.path.dirname(PANDA_MODEL), exist_ok=True)
open(PANDA_MODEL, "wb").close()
open(os.path.join(APP_DIR, "coppeliaSim"), "wb").close()   # the reported executable path exists


# --------------------------------------------------------------------------------------
# Quaternion/transform helpers for the fake (xyzw, matching the remote API)
# --------------------------------------------------------------------------------------

def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_to_quat(R):
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s])


def _euler_quat(euler):
    """CoppeliaSim Euler angles (alpha, beta, gamma) -> Rx(alpha) * Ry(beta) * Rz(gamma)."""
    alpha, beta, gamma = euler
    qx = np.array([math.sin(alpha / 2), 0, 0, math.cos(alpha / 2)])
    qy = np.array([0, math.sin(beta / 2), 0, math.cos(beta / 2)])
    qz = np.array([0, 0, math.sin(gamma / 2), math.cos(gamma / 2)])
    return _quat_mul(_quat_mul(qx, qy), qz)


def _transform(pos, quat):
    T = np.eye(4)
    T[:3, :3] = _quat_to_mat(quat)
    T[:3, 3] = pos
    return T


def _rotvec(R):
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2)))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(angle))
    return axis * angle


def _joint_motion(joint_type, q, revolute, prismatic):
    T = np.eye(4)
    if joint_type == prismatic:
        T[2, 3] = q
    else:
        T[:3, :3] = _quat_to_mat(_euler_quat((0, 0, q)))
    return T


# --------------------------------------------------------------------------------------
# The fake remote client
# --------------------------------------------------------------------------------------

class _Const:
    """Remote-API constants with their simConst.h values."""
    handle_world, handle_all, handle_scene = -1, -2, -12
    handleflag_axis = 0x0040000000000000
    object_shape_type, object_joint_type, object_dummy_type = 0, 1, 4
    object_visionsensor_type, object_forcesensor_type, object_script_type = 9, 12, 17
    joint_revolute, joint_prismatic = 10, 11
    jointmode_dynamic, jointdynctrl_position = 5, 8
    jointintparam_dynctrlmode = 2039
    shapeintparam_static, shapeintparam_respondable = 3003, 3004
    colorcomponent_ambient_diffuse = 0
    primitiveshape_cuboid = 3
    visionintparam_render_mode = 1017
    simulation_stopped, simulation_advancing, simulation_advancing_abouttostop = 0x00, 0x10, 0x10 | 0x05
    simulation_advancing_running = 0x11
    intparam_dynamic_engine, intparam_program_full_version = 8, 39
    intparam_program_version, intparam_program_revision = 1, 30
    floatparam_simulation_time_step = 1
    arrayparam_gravity = 0
    stringparam_application_path = 0


class _ZmqAgain(Exception):
    """Stand-in for ``zmq.error.Again`` (receive timeout) without importing zmq."""
    __module__ = "zmq.error"


_ZmqAgain.__name__ = _ZmqAgain.__qualname__ = "Again"


class _Obj:
    def __init__(self, type_, alias, parent=-1, pos=(0, 0, 0), quat=(0, 0, 0, 1)):
        self.type, self.alias, self.parent = type_, alias, parent
        self.local_pos, self.local_quat = np.array(pos, dtype=float), np.array(quat, dtype=float)
        self.int_params: dict[int, int] = {}
        self.float_params: dict[int, float] = {}
        self.mass, self.color, self.sizes = 0.0, (0.5, 0.5, 0.5), (0.0, 0.0, 0.0)
        self.joint_type, self.interval, self.joint_pos, self.joint_target = None, (0.0, 1.0), 0.0, 0.0
        self.cyclic = False
        self.joint_vel, self.velocity, self.free_velocity_z = 0.0, (np.zeros(3), np.zeros(3)), 0.0
        self.explicit, self.render_mode, self.image, self.depth = 0, 0, None, None
        self.res, self.near, self.far, self.angle = (256, 256), 0.01, 1.0, math.pi / 2

    @property
    def is_joint(self):
        return self.type == _Const.object_joint_type

    @property
    def is_shape(self):
        return self.type == _Const.object_shape_type and self.sizes[2] > 0

    @property
    def respondable(self):
        return self.is_shape and bool(self.int_params.get(_Const.shapeintparam_respondable, 1))

    @property
    def static(self):
        return bool(self.int_params.get(_Const.shapeintparam_static, 1))


class _FakeSimIK:
    """Damped-least-squares IK over the fake's Panda chain; never writes the scene.

    Like simIK, every step respects the joints' intervals.  Two knobs reproduce the
    application's limit-saturated branch: ``ik_saturate_from_current`` freezes joint 2 at its
    lower and joint 7 at its upper interval end whenever the solve is seeded from the scene's
    own joint positions (the home-seeded solve lands there on the application and stops short
    of the target); ``ik_pin_joint7_upper`` freezes joint 7 at its upper end for every seed
    (the remaining six joints still converge, on a branch that rides the limit).
    """
    constraint_pose, handle_world, method_damped_least_squares = 1, -1, 0
    result_success = 0

    def __init__(self, client):
        self._client = client
        self.env = None

    def createEnvironment(self):
        self.env = SimpleNamespace(q=None, joints=None, tip=None, target=None, flange=None, calc=None)
        return 7

    def createGroup(self, env):
        return 3

    def addElementFromScene(self, env, group, base, tip, target, constraints):
        sim = self._client.sim
        arm = [j for j in sim.getObjectsInTree(base, _Const.object_joint_type, 0)
               if sim.getJointType(j) == _Const.joint_revolute]
        self.env.joints = arm
        self.env.q = {j: sim.objects[j].joint_pos for j in arm}
        self.env.flange = np.linalg.inv(sim.fk(arm[-1])) @ sim.fk(tip)   # rigid: last joint frame -> tip
        self.env.target = None
        sim_to_ik = {h: 1000 + h for h in arm + [tip, target]}
        return 0, sim_to_ik, {v: k for k, v in sim_to_ik.items()}

    def setGroupCalculation(self, env, group, method, damping, max_iterations):
        self.env.calc = (method, damping, max_iterations)

    def syncFromSim(self, env, groups):
        for j in self.env.joints:
            self.env.q[j] = self._client.sim.objects[j].joint_pos

    def setObjectPose(self, env, handle, pose, rel):
        self.env.target = _transform(pose[:3], pose[3:7])

    def handleGroup(self, env, group, options=None):
        sim, knobs = self._client.sim, self._client.knobs
        if knobs.get("ik_fail"):
            return 1, 0, [1.0, 1.0]
        target = self.env.target
        p_target = target[:3, 3] + np.asarray(knobs.get("ik_position_bias_m", (0.0, 0.0, 0.0)))
        R_target = target[:3, :3]
        if knobs.get("ik_orientation_bias_deg"):
            angle = math.radians(knobs["ik_orientation_bias_deg"])
            about_z = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
            R_target = about_z @ R_target
        q = dict(self.env.q)
        arm = self.env.joints
        seeded_from_scene = all(abs(q[j] - sim.objects[j].joint_pos) < 1e-12 for j in arm)
        frozen = set()
        if knobs.get("ik_saturate_from_current") and seeded_from_scene:
            frozen |= {arm[1], arm[6]}
        if knobs.get("ik_pin_joint7_upper"):
            frozen.add(arm[6])
        for j in frozen:
            q[j] = sim.objects[j].interval[1] if j == arm[6] else sim.objects[j].interval[0]
        _method, damping, max_iterations = self.env.calc
        for _ in range(max_iterations):
            T = self._tip(q)
            error = np.concatenate([p_target - T[:3, 3], _rotvec(R_target @ T[:3, :3].T)])
            if np.linalg.norm(error[:3]) < 1e-6 and np.linalg.norm(error[3:]) < 1e-5:
                break
            J = np.zeros((6, len(q)))
            for i, j in enumerate(arm):
                frame = sim.fk(j, q)
                J[:3, i] = np.cross(frame[:3, 2], T[:3, 3] - frame[:3, 3])
                J[3:, i] = frame[:3, 2]
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), error)
            for j, step in zip(arm, np.clip(dq, -0.3, 0.3)):
                if j not in frozen:
                    lower, upper = sim.objects[j].interval
                    q[j] = float(np.clip(q[j] + step, lower, upper))
        self.env.q = q
        T = self._tip(q)
        return 0, 0, [float(np.linalg.norm(p_target - T[:3, 3])), 0.0]

    def _tip(self, q):
        last = self.env.joints[-1]
        return self._client.sim.fk(last, q) @ self.env.flange

    def getJointPosition(self, env, handle):
        return self.env.q[handle - 1000]

    def setJointPosition(self, env, handle, position):
        self.env.q[handle - 1000] = float(position)

    def getObjectPose(self, env, handle, rel):
        T = self._tip(self.env.q)
        return list(T[:3, 3]) + list(_mat_to_quat(T[:3, :3]))

    def eraseEnvironment(self, env):
        self.env = None


class _FakeSim:
    """The remote ``sim`` namespace over an in-memory scene."""
    # Panda joint origins of pybullet_data's franka_panda/panda.urdf ((xyz), roll about x): each
    # joint frame is the child link's frame and the next link rides on the joint's Rz(q) motion.
    # Like the native model, the chain hangs off the root (the centre of the base pedestal) with
    # joint 2 at root + (0.0413, 0, 0.263) instead of the URDF's base + (0, 0, 0.333).
    _PANDA_JOINT_ORIGINS = (((0.0413, 0.0, 0.263), 0.0), ((0.0, 0.0, 0.0), -math.pi / 2),
                            ((0.0, -0.316, 0.0), math.pi / 2), ((0.0825, 0.0, 0.0), math.pi / 2),
                            ((-0.0825, 0.384, 0.0), -math.pi / 2), ((0.0, 0.0, 0.0), math.pi / 2),
                            ((0.088, 0.0, 0.0), math.pi / 2))
    _PANDA_FLANGE_IN_LAST_JOINT = (0.0, 0.0, 0.107)   # panda_joint8 (fixed)
    # Joint intervals of the native model: the real Panda's, tighter than the URDF's (read on 4.10.0 rev0).
    _PANDA_JOINT_INTERVALS = ((-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698),
                              (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973))

    def __init__(self, client):
        self._client = client
        self.objects: dict[int, _Obj] = {}
        self._next_handle = 1
        self.state = _Const.simulation_stopped
        self.time, self.dt, self.stepping, self.engine = 0.0, 0.05, 0, 0
        self.gravity = [0.0, 0.0, -9.81]
        self.int_params = {_Const.intparam_program_full_version: 4010000, _Const.intparam_program_version: 41000,
                           _Const.intparam_program_revision: 0}
        self.string_params = {_Const.stringparam_application_path: os.path.join(client.app_dir, "coppeliaSim")}
        self._prev_world: dict[int, tuple] = {}
        self.stop_polls = 0

    # -- registry -----------------------------------------------------------------------
    def _new(self, obj):
        handle = self._next_handle
        self._next_handle += 1
        obj.vanishes_at_stop = self.state != _Const.simulation_stopped   # like the application
        self.objects[handle] = obj
        return handle

    def _get(self, handle):
        try:
            return self.objects[int(handle)]
        except KeyError:
            raise Exception("Object does not exist. (in function 'sim.getObject')") from None

    def _children(self, handle):
        return [h for h, o in self.objects.items() if o.parent == int(handle)]

    def _descendants(self, handle):
        out = []
        for child in self._children(handle):
            out.append(child)
            out.extend(self._descendants(child))
        return out

    def fk(self, handle, joint_positions=None):
        """World transform of ``handle``; a joint's frame is its MOVING frame and its children
        ride on it.  ``joint_positions`` overrides joint positions (used by the IK stand-in)."""
        chain, h = [], int(handle)
        while h != -1:
            chain.append(h)
            h = self.objects[h].parent
        T = np.eye(4)
        for h in reversed(chain):
            o = self.objects[h]
            local = _transform(o.local_pos, o.local_quat)
            if o.is_joint:
                q = o.joint_pos if joint_positions is None or h not in joint_positions else joint_positions[h]
                local = local @ _joint_motion(o.joint_type, q, _Const.joint_revolute, _Const.joint_prismatic)
            T = T @ local
        return T

    def world_pose(self, handle):
        T = self.fk(handle)
        return T[:3, 3].copy(), _mat_to_quat(T[:3, :3])

    def _set_world(self, handle, position, quat):
        o = self.objects[handle]
        parent = np.eye(4) if o.parent == -1 else self.fk(o.parent)
        local = np.linalg.inv(parent) @ _transform(position, quat)
        o.local_pos, o.local_quat = local[:3, 3].copy(), _mat_to_quat(local[:3, :3])

    def world_aabb(self, handle):
        position, quat = self.world_pose(handle)
        rotation = _quat_to_mat(quat)
        half = np.asarray(self.objects[handle].sizes) / 2
        corners = np.array([rotation @ (half * np.array(sign)) + position for sign in
                            ((sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))])
        return corners.min(axis=0), corners.max(axis=0)

    # -- lifecycle -----------------------------------------------------------------------
    def getSimulationState(self):
        if self.stop_polls > 0:
            self.stop_polls -= 1
            if self.stop_polls == 0:
                self._finish_stop()
            return _Const.simulation_advancing_abouttostop
        return self.state

    def getSimulationTime(self):
        return self.time

    def setStepping(self, enable):
        self.stepping += 1 if enable else -1
        return self.stepping - 1

    def startSimulation(self):
        if self.state != _Const.simulation_stopped:
            raise Exception("Simulation is already running.")
        self.state = _Const.simulation_advancing_running
        self.time = 0.0
        self._snapshot()

    def stopSimulation(self):
        if self.state == _Const.simulation_stopped:
            return
        self.stepping = 0
        self.stop_polls = self._client.knobs.get("stop_delay_polls", 0)
        self.state = _Const.simulation_advancing_abouttostop if self.stop_polls else _Const.simulation_stopped
        if self.state == _Const.simulation_stopped:
            self._finish_stop()

    def _finish_stop(self):
        """Objects created while the simulation ran vanish when it stops; their children are
        re-parented to the scene."""
        self.state = _Const.simulation_stopped
        for handle, o in list(self.objects.items()):
            if o.vanishes_at_stop:
                for child in self._children(handle):
                    self.objects[child].parent = -1
                del self.objects[handle]

    def step(self):
        if self.state == _Const.simulation_stopped or self.stepping <= 0:
            return
        rate = self._client.knobs.get("converge_rate", 0.5)
        for o in self.objects.values():
            if o.is_joint:
                new = o.joint_pos + rate * (o.joint_target - o.joint_pos)
                o.joint_vel, o.joint_pos = (new - o.joint_pos) / self.dt, new
        for handle, o in self.objects.items():
            if o.is_shape and not o.static and o.parent == -1:   # free dynamic cuboid: settle onto the table
                position, quat = self.world_pose(handle)
                over_table = abs(position[0] - 0.45) <= 0.30 and abs(position[1]) <= 0.30
                if over_table and position[2] - o.sizes[2] / 2 > TABLE_Z_M + 1e-9:
                    o.free_velocity_z -= 9.81 * self.dt
                    position = position.copy()
                    position[2] += o.free_velocity_z * self.dt
                    if position[2] - o.sizes[2] / 2 <= TABLE_Z_M:
                        position[2], o.free_velocity_z = TABLE_Z_M + o.sizes[2] / 2, 0.0
                    self._set_world(handle, position, quat)
        self.time += self.dt
        self._snapshot()

    def _snapshot(self):
        for handle, o in self.objects.items():
            position, quat = self.world_pose(handle)
            previous = self._prev_world.get(handle)
            if previous is not None and self.state != _Const.simulation_stopped:
                o.velocity = ((position - previous[0]) / self.dt,
                              _rotvec(_quat_to_mat(quat) @ _quat_to_mat(previous[1]).T) / self.dt)
            self._prev_world[handle] = (position, quat)

    def setFloatParam(self, param, value):
        if param != _Const.floatparam_simulation_time_step:
            raise Exception("unknown float parameter")
        self.dt = float(value)

    def getFloatParam(self, param):
        return self.dt

    def setInt32Param(self, param, value):
        if param != _Const.intparam_dynamic_engine:
            raise Exception("unknown int32 parameter")
        self.engine = int(value)

    def getInt32Param(self, param):
        return self.engine if param == _Const.intparam_dynamic_engine else self.int_params[param]

    def setArrayParam(self, param, value):
        if param != _Const.arrayparam_gravity:
            raise Exception("unknown array parameter")
        self.gravity = [float(v) for v in value]

    def getArrayParam(self, param):
        if param != _Const.arrayparam_gravity:
            raise Exception("unknown array parameter")
        return list(self.gravity)

    def getStringParam(self, param):
        return self.string_params[param]

    # -- creation / removal ------------------------------------------------------------
    def createPrimitiveShape(self, primitive_type, sizes, options):
        if primitive_type != _Const.primitiveshape_cuboid:
            raise Exception("unsupported primitive in the fake")
        obj = _Obj(_Const.object_shape_type, "Cuboid")
        obj.sizes = tuple(float(s) for s in sizes)
        return self._new(obj)

    def createDummy(self, size):
        return self._new(_Obj(_Const.object_dummy_type, "Dummy"))

    def createJoint(self, joint_type, mode, options, sizes):
        obj = _Obj(_Const.object_joint_type, "Joint")
        obj.joint_type = joint_type
        return self._new(obj)

    def createForceSensor(self, options, int_params, float_params):
        if len(int_params) != 5 or len(float_params) != 5:
            raise Exception("createForceSensor: wrong parameter count")
        return self._new(_Obj(_Const.object_forcesensor_type, "ForceSensor"))

    def createVisionSensor(self, options, int_params, float_params, buffer):
        if options != 2 or len(int_params) != 6 or len(float_params) != 11:
            raise Exception("createVisionSensor: wrong options or parameter count")
        obj = _Obj(_Const.object_visionsensor_type, "VisionSensor")
        obj.res = (int(int_params[0]), int(int_params[1]))
        obj.near, obj.far = float(float_params[0]), float(float_params[1])
        # The perspective angle is the fov of the LARGER axis; the renderer wants the vertical one.
        larger, smaller = max(obj.res), min(obj.res)
        obj.angle = 2 * math.atan(math.tan(float(float_params[2]) / 2) * smaller / larger)
        return self._new(obj)

    def loadModel(self, path):
        if not path.endswith("FrankaEmikaPanda.ttm"):
            raise Exception(f"Failed to open file '{path}'")
        root = self._new(_Obj(_Const.object_shape_type, "Franka"))
        self._new(_Obj(_Const.object_script_type, "Script", root))
        parent = root
        for index, (xyz, roll) in enumerate(self._PANDA_JOINT_ORIGINS):
            link = self._new(_Obj(_Const.object_shape_type, f"link{index + 1}_resp", parent))
            joint = _Obj(_Const.object_joint_type, f"joint{index + 1}", link, xyz, _euler_quat((roll, 0, 0)))
            joint.joint_type = _Const.joint_revolute
            joint.interval = self._PANDA_JOINT_INTERVALS[index]
            parent = self._new(joint)
        self._new(_Obj(_Const.object_forcesensor_type, "connection", parent, self._PANDA_FLANGE_IN_LAST_JOINT))
        return root

    def removeObjects(self, handles):
        # Like the application: removing an object re-parents its children to the scene instead of
        # removing them (only removeModel takes the whole tree), so a backend that wants a child
        # gone must remove it explicitly.
        for handle in handles:
            self._get(handle)
        for handle in handles:
            for child in self._children(int(handle)):
                self.objects[child].parent = -1
            del self.objects[int(handle)]

    def removeModel(self, root):
        self._get(root)
        for h in [int(root)] + self._descendants(int(root)):
            del self.objects[h]

    def getObjectsInTree(self, tree_base, object_type, options):
        handles = list(self.objects) if tree_base == _Const.handle_scene else [int(tree_base)] + self._descendants(int(tree_base))
        return [h for h in handles if object_type == _Const.handle_all or self.objects[h].type == object_type]

    # -- properties ---------------------------------------------------------------------
    def setObjectAlias(self, handle, alias):
        self._get(handle).alias = alias

    def getObjectAlias(self, handle, options=-1):
        o = self._get(handle)
        if options in (-1, 0):
            return o.alias
        names, h = [], int(handle)
        while h != -1:
            names.append(self.objects[h].alias)
            h = self.objects[h].parent
        return "/" + "/".join(reversed(names))

    def getObjectType(self, handle):
        return self._get(handle).type

    def getJointType(self, handle):
        return self._get(handle).joint_type

    def setJointInterval(self, handle, cyclic, interval):
        o = self._get(handle)
        o.interval = (float(interval[0]), float(interval[0]) + float(interval[1]))

    def getJointInterval(self, handle):
        o = self._get(handle)
        return o.cyclic, [o.interval[0], o.interval[1] - o.interval[0]]

    def setJointMode(self, handle, mode):
        self._get(handle).int_params["mode"] = mode

    def setJointMaxForce(self, handle, force):
        self._get(handle).int_params["max_force"] = float(force)

    def setJointTargetPosition(self, handle, position):
        self._get(handle).joint_target = float(position)

    def getJointPosition(self, handle):
        return self._get(handle).joint_pos

    def getJointVelocity(self, handle):
        return self._get(handle).joint_vel

    def setShapeMass(self, handle, mass):
        self._get(handle).mass = float(mass)

    def getShapeMass(self, handle):
        return self._get(handle).mass

    def setShapeColor(self, handle, color_name, component, rgb):
        if color_name is not None or component != _Const.colorcomponent_ambient_diffuse or len(rgb) != 3:
            raise Exception("setShapeColor: unsupported arguments in the fake")
        self._get(handle).color = tuple(float(c) for c in rgb)

    def setObjectInt32Parameter(self, handle, param, value):
        self._get(handle).int_params[int(param)] = int(value)

    def getObjectInt32Parameter(self, handle, param):
        value = self._get(handle).int_params.get(int(param))
        return (0, 0) if value is None else (1, value)

    def setObjectFloatParameter(self, handle, param, value):
        self._get(handle).float_params[int(param)] = float(value)

    def getObjectFloatParameter(self, handle, param):
        value = self._get(handle).float_params.get(int(param))
        return (0, 0.0) if value is None else (1, value)

    def getShapeBB(self, handle):
        return list(self._get(handle).sizes), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    # -- poses --------------------------------------------------------------------------
    def getObjectPosition(self, handle, relative_to):
        position, _quat = self.world_pose(handle)
        if relative_to == _Const.handle_world:
            return list(position)
        base_pos, base_quat = self.world_pose(relative_to)
        return list(_quat_to_mat(_quat_conj(base_quat)) @ (position - base_pos))

    def getObjectQuaternion(self, handle, relative_to):
        _position, quat = self.world_pose(handle)
        if relative_to == _Const.handle_world:
            return list(quat)
        _p, base_quat = self.world_pose(relative_to)
        return list(_quat_mul(_quat_conj(base_quat), quat))

    def getObjectPose(self, handle, relative_to):
        return self.getObjectPosition(handle, relative_to) + self.getObjectQuaternion(handle, relative_to)

    def setObjectPosition(self, handle, position, relative_to):
        current_pos, current_quat = self.world_pose(handle)
        position = np.asarray(position, dtype=float)
        if relative_to != _Const.handle_world:
            base_pos, base_quat = self.world_pose(relative_to)
            position = base_pos + _quat_to_mat(base_quat) @ position
        self._set_world(int(handle), position, current_quat)

    def setObjectOrientation(self, handle, euler, relative_to):
        current_pos, _q = self.world_pose(handle)
        quat = _euler_quat(euler)
        if relative_to != _Const.handle_world:
            _p, base_quat = self.world_pose(relative_to)
            quat = _quat_mul(base_quat, quat)
        self._set_world(int(handle), current_pos, quat)

    def setObjectPose(self, handle, pose, relative_to):
        position, quat = np.asarray(pose[:3], dtype=float), np.asarray(pose[3:7], dtype=float)
        if relative_to != _Const.handle_world:
            base_pos, base_quat = self.world_pose(relative_to)
            position = base_pos + _quat_to_mat(base_quat) @ position
            quat = _quat_mul(base_quat, quat)
        self._set_world(int(handle), position, quat)

    def setObjectParent(self, handle, parent, keep_in_place):
        o = self._get(handle)
        world = self.world_pose(handle) if keep_in_place else None
        if int(parent) != -1:
            self._get(parent)
        o.parent = int(parent)
        if world is not None:
            self._set_world(int(handle), world[0], world[1])

    def getObjectVelocity(self, handle):
        if handle & _Const.handleflag_axis:
            handle &= ~_Const.handleflag_axis
        linear, angular = self._get(handle).velocity
        return list(linear), list(angular)

    # -- contacts -----------------------------------------------------------------------
    def getContactInfo(self, dynamic_pass, object_handle, index):
        lo, hi = self.world_aabb(object_handle)
        pairs = []
        for other, o in self.objects.items():
            if other == int(object_handle) or not o.respondable:
                continue
            olo, ohi = self.world_aabb(other)
            if np.all(lo - 5e-4 <= ohi) and np.all(olo <= hi + 5e-4):
                pairs.append(sorted((int(object_handle), other)))
        pairs.sort()
        if index >= len(pairs):
            return [], [], [], []
        other_lo, other_hi = self.world_aabb(pairs[index][1])
        mid = (np.maximum(lo, other_lo) + np.minimum(hi, other_hi)) / 2
        return pairs[index], list(mid), [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]

    # -- vision -------------------------------------------------------------------------
    def setExplicitHandling(self, handle, flags):
        self._get(handle).explicit = int(flags)

    def handleVisionSensor(self, handle):
        o = self._get(handle)
        o.render_mode = o.int_params.get(_Const.visionintparam_render_mode, 0)
        width, height = o.res
        T = self.fk(handle)
        focal = (height / 2) / math.tan(o.angle / 2)
        rows, cols = np.indices((height, width))
        u = (cols + 0.5 - width / 2) / focal
        v = (height / 2 - rows - 0.5) / focal
        origin, x_axis, y_axis, z_axis = T[:3, 3], T[:3, 0], T[:3, 1], T[:3, 2]
        directions = z_axis + u[..., None] * -x_axis + v[..., None] * y_axis   # directions . z_axis == 1
        best_t = np.full((height, width), np.inf)
        best_handle = np.full((height, width), -1)
        for h, obj in self.objects.items():
            if not obj.is_shape:
                continue
            lo, hi = self.world_aabb(h)
            # Slab test: the ray enters the box at the last slab entry and leaves at the first slab
            # exit; a ray parallel to a slab must already be inside it.  ``t`` is the distance along
            # the optical axis (every direction has a unit component along it), i.e. the planar depth.
            safe = np.where(directions == 0.0, 1e-12, directions)
            t1, t2 = (lo - origin) / safe, (hi - origin) / safe
            t_enter = np.fmin(t1, t2).max(axis=-1)
            t_exit = np.fmax(t1, t2).min(axis=-1)
            inside_parallel = np.all((directions != 0.0) | ((lo <= origin) & (origin <= hi)), axis=-1)
            t_near = np.maximum(t_enter, 0.0)
            in_range = (t_near >= o.near) & (t_near <= o.far)   # clipped by the near/far planes
            hit = inside_parallel & (t_exit >= t_enter) & (t_exit >= 0.0) & in_range & (t_near < best_t)
            best_t, best_handle = np.where(hit, t_near, best_t), np.where(hit, h, best_handle)
        visible = np.isfinite(best_t)
        o.depth = np.where(visible, best_t, o.far).astype(np.float32)
        image = np.full((height, width, 3), (255, 255, 255) if o.render_mode == 2 else (235, 235, 240), dtype=np.uint8)
        for h, obj in self.objects.items():
            mask = best_handle == h
            if mask.any():
                color = ((h & 255, (h >> 8) & 255, (h >> 16) & 255) if o.render_mode == 2
                         else tuple(int(round(c * 255)) for c in obj.color))
                image[mask] = color
        o.image = image

    def getVisionSensorImg(self, handle, options=0, rgba_cut_off=0.0, pos=(0, 0), size=(0, 0)):
        o = self._get(handle)
        if o.image is None:
            raise Exception("vision sensor image read before handleVisionSensor")
        return o.image[::-1].tobytes(), [o.res[0], o.res[1]]

    def getVisionSensorDepth(self, handle, options=0, pos=(0, 0), size=(0, 0)):
        o = self._get(handle)
        if o.depth is None:
            raise Exception("vision sensor depth read before handleVisionSensor")
        depth = o.depth if options & 1 else o.depth / o.far
        return depth[::-1].astype("<f4").tobytes(), [o.res[0], o.res[1]]

    @staticmethod
    def unpackUInt8Table(data, start=0, count=0):
        return list(data[start:start + count] if count else data[start:])

    @staticmethod
    def unpackFloatTable(data, start=0, count=0):
        return list(struct.unpack(f"<{len(data) // 4}f", data))


for _name in dir(_Const):
    if not _name.startswith("_"):
        setattr(_FakeSim, _name, getattr(_Const, _name))
del _name


def _logged(namespace, prefix, client):
    """Proxy over a fake namespace: constants pass through, every call is recorded and may
    be made to fail (``client.fail_on`` or ``client.fail_on_nth``) or time out (``client.timeout_on``)."""
    proxy = SimpleNamespace()
    for name in dir(namespace):
        if name.startswith("__"):
            continue
        attr = getattr(namespace, name)
        if name.startswith("_") or not callable(attr):
            setattr(proxy, name, attr)
            continue

        def call(*args, _name=name, _attr=attr, **kwargs):
            client.calls.append((_name, args))
            key = f"{prefix}.{_name}"
            client.call_counts[key] = client.call_counts.get(key, 0) + 1
            if key in client.fail_always:
                raise client.fail_always[key]
            if key in client.fail_on:
                raise client.fail_on.pop(key)
            if key in client.fail_on_nth and client.call_counts[key] == client.fail_on_nth[key]:
                del client.fail_on_nth[key]
                # What sat at scene level when the failure hit (an object created but not yet parented
                # is there, i.e. it would be orphaned unless its creator registered it).
                client.scene_level_at_failure = {h for h, o in client.sim.objects.items() if o.parent == -1}
                raise Exception(f"injected failure on call #{client.call_counts[key]} of {key}")
            if key in client.timeout_on:
                client.timeout_on.remove(key)
                raise _ZmqAgain("Resource temporarily unavailable")
            return _attr(*args, **kwargs)
        setattr(proxy, name, call)
    return proxy


class FakeRemoteClient:
    """``RemoteAPIClient`` stand-in: ``require("sim")``/``require("simIK")`` return logged fakes.

    ``knobs`` inject behaviour: ``ik_position_bias_m``, ``ik_orientation_bias_deg``, ``ik_fail``,
    ``ik_saturate_from_current``, ``ik_pin_joint7_upper``, ``converge_rate``, ``stop_delay_polls``.
    ``fail_on`` maps a remote call name (``"sim.getObjectPose"``) to an exception raised on its
    next call; ``fail_always`` does the same on every call; ``fail_on_nth`` maps a
    call name to the 1-based ordinal of the call that fails instead (the build and the teardown
    both call ``sim.stopSimulation``, for example); ``timeout_on`` lists call names that raise a
    zmq-style receive timeout once.
    """

    def __init__(self, *, app_dir=None, **knobs):
        self.knobs = knobs
        self.fail_on: dict[str, Exception] = {}
        self.fail_always: dict[str, Exception] = {}
        self.fail_on_nth: dict[str, int] = {}
        self.scene_level_at_failure: set[int] = set()   # filled when a fail_on_nth injection fires
        self.timeout_on: list[str] = []
        self.call_counts: dict[str, int] = {}
        self.calls: list[tuple[str, tuple]] = []
        self.app_dir = app_dir or APP_DIR
        self.sim = _FakeSim(self)
        self.simIK = _FakeSimIK(self)
        self.required: list[str] = []
        # Present so the backend can also create this fake as if it were a real RemoteAPIClient.
        self.terminated = False
        self.socket = SimpleNamespace(RCVTIMEO=None, close=lambda: None)
        self.context = SimpleNamespace(term=lambda: setattr(self, "terminated", True))

    def require(self, name):
        self.required.append(name)
        namespaces = {"sim": (self.sim, "sim"), "simIK": (self.simIK, "simIK")}
        if name not in namespaces:
            raise Exception(f"No such function: require '{name}'")
        namespace, prefix = namespaces[name]
        return _logged(namespace, prefix, self)

    def calls_named(self, name):
        return [args for called, args in self.calls if called == name]


def _build(client=None, objects=DEFAULT_SCENE, **kwargs):
    client = FakeRemoteClient() if client is None else client
    sim = cs.CoppeliaTableSim(objects, client=client, panda_model=PANDA_MODEL, **kwargs)
    return sim, client


def _steps(client):
    return len(client.calls_named("step"))


def tearDownModule():
    shutil.rmtree(APP_DIR, ignore_errors=True)   # the import-time fake application directory


# --------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------

class QuaternionHelperTests(unittest.TestCase):
    def test_matrix_round_trip(self):
        R = cs.quat_to_matrix(cs.target_orientation_quaternion((0, -1, 0)))
        np.testing.assert_allclose(R, np.diag([-1.0, 1.0, -1.0]), atol=1e-12)
        np.testing.assert_allclose(cs.quat_to_matrix(cs.matrix_to_quat(R)), R, atol=1e-12)

    def test_shepperd_branches(self):
        unit = np.array([0.3, -0.4, 0.5, 0.7]) / np.linalg.norm([0.3, -0.4, 0.5, 0.7])
        for R in (np.diag([-1.0, 1.0, -1.0]), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, -1.0, 1.0]),
                  cs.quat_to_matrix(unit)):
            q = cs.matrix_to_quat(R)
            self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=12)
            np.testing.assert_allclose(cs.quat_to_matrix(q), R, atol=1e-12)
            self.assertTrue(all(type(v) is float for v in q))

    def test_transforms_match_pybullet_semantics(self):
        position, quaternion = cs.invert_transform((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))
        np.testing.assert_allclose(position, (-1.0, 2.0, 3.0))           # p.invertTransform gives the same
        self.assertAlmostEqual(abs(sum(a * b for a, b in zip(quaternion, (1, 0, 0, 0)))), 1.0, places=12)
        pos, orn = cs.multiply_transforms((0, 0, 1), (1, 0, 0, 0), (0, 1, 0), (0, 0, 0, 1))
        np.testing.assert_allclose(pos, (0, -1, 1))
        np.testing.assert_allclose(orn, (1, 0, 0, 0))
        self.assertEqual(cs.rotate_vector((1, 0, 0, 0), (0, 1, 0)), (0.0, -1.0, 0.0))

    def test_euler_matches_pybullet_convention(self):
        np.testing.assert_allclose(cs.euler_from_quaternion((1, 0, 0, 0)), (math.pi, 0.0, 0.0), atol=1e-12)
        q = (0.2173228415001287, -0.11317771168247476, 0.4482415174318178, 0.8596750142879865)
        np.testing.assert_allclose(cs.euler_from_quaternion(q), (0.3, -0.4, 0.9), atol=1e-9)

    def test_sensor_pose_looks_down_with_image_up_world_y(self):
        pose = cs.sensor_pose((0.45, 0, 1.45), (0.45, 0, TABLE_Z_M), (0, 1, 0))
        np.testing.assert_allclose(pose[:3], (0.45, 0, 1.45))
        R = cs.quat_to_matrix(pose[3:])
        np.testing.assert_allclose(R @ np.array([0, 0, 1.0]), (0, 0, -1), atol=1e-12)   # looks down
        np.testing.assert_allclose(R @ np.array([0, 1.0, 0]), (0, 1, 0), atol=1e-12)    # image up = world +Y
        np.testing.assert_allclose(R @ np.array([-1.0, 0, 0]), (1, 0, 0), atol=1e-12)   # image right = world +X
        tilted = cs.sensor_pose((0, 0, 1), (0, 0, 0), (1, 0, 0))
        np.testing.assert_allclose(cs.quat_to_matrix(tilted[3:]) @ np.array([0, 1.0, 0]), (1, 0, 0), atol=1e-12)

    def test_target_orientation_maps_approach_and_closing_axis(self):
        q = cs.target_orientation_quaternion((0, -1, 0))
        np.testing.assert_allclose(q, (0, 1, 0, 0), atol=1e-12)
        R = cs.quat_to_matrix(q)
        np.testing.assert_allclose(R @ np.array([0, 0, 1.0]), (0, 0, -1), atol=1e-12)   # approach axis -> -Z
        np.testing.assert_allclose(R @ np.array([0, -1.0, 0]), (0, -1, 0), atol=1e-12)  # closing axis along world Y
        rotated = cs.target_orientation_quaternion((1.0, 0, 0))
        R = cs.quat_to_matrix(rotated)
        np.testing.assert_allclose(R @ np.array([1.0, 0, 0]), (0, 1, 0), atol=1e-12)    # rotated onto +Y
        np.testing.assert_allclose(R @ np.array([0, 0, 1.0]), (0, 0, -1), atol=1e-12)

    def test_pad_corners_tip_is_1_1_cm_past_the_ee_plane(self):
        corners = cs.pad_corners_in_ee((0.0, 0.0))
        self.assertEqual(len(corners), 16)
        self.assertAlmostEqual(max(c[2] for c in corners), 0.011)
        self.assertAlmostEqual(min(c[2] for c in corners), -0.043)
        self.assertEqual(sorted({round(c[1], 4) for c in corners}), [-0.01, 0.0, 0.01])
        opened = cs.pad_corners_in_ee((0.04, 0.04))
        self.assertAlmostEqual(min(c[1] for c in opened), -0.05)
        self.assertAlmostEqual(max(c[1] for c in opened), 0.05)

    def test_lowest_point_and_decode(self):
        z = cs.lowest_point_z((0.3, 0.0, 0.7), (0, 1, 0, 0), cs.pad_corners_in_ee((0, 0)))
        self.assertAlmostEqual(z, 0.7 - 0.011)
        image = np.array([[[255, 255, 255], [43, 0, 0]], [[1, 1, 0], [0, 2, 0]]], dtype=np.uint8)
        np.testing.assert_array_equal(cs.decode_coded_image(image), [[BACKGROUND_SEGMENTATION_ID, 43], [257, 512]])
        self.assertEqual(cs.decode_coded_image(image).dtype, np.int32)

    def test_engine_code_and_workspace_target(self):
        self.assertEqual(cs.engine_code("mujoco"), 4)
        self.assertEqual(cs.engine_code("MuJoCo"), 4)
        self.assertEqual(cs.engine_code("Bullet"), 0)
        with self.assertRaises(ValueError):
            cs.engine_code("ODE")
        np.testing.assert_allclose(cs.workspace_target_m(30, 40, 5), (0.45, 0.1, TABLE_Z_M + 0.03))

    def test_look_at_and_perspective_match_opengl_convention(self):
        view = np.asarray(cs.look_at((0.45, 0, 1.45), (0.45, 0, TABLE_Z_M), (0, 1, 0))).reshape((4, 4), order="F")
        np.testing.assert_allclose(view @ np.array([0.45, 0, 1.45, 1.0]), (0, 0, 0, 1), atol=1e-9)
        np.testing.assert_allclose(view @ np.array([0.45, 0, TABLE_Z_M, 1.0]), (0, 0, -0.825, 1), atol=1e-9)
        np.testing.assert_allclose(view @ np.array([0.55, 0, 1.45, 1.0]), (0.1, 0, 0, 1), atol=1e-9)
        projection = np.asarray(cs.perspective(60.0, 4 / 3, 0.05, 2.0)).reshape((4, 4), order="F")
        focal = 1 / math.tan(math.radians(30))
        np.testing.assert_allclose(projection[0, 0], focal / (4 / 3))
        self.assertEqual(projection[1, 1], focal)
        self.assertEqual(projection[3, 2], -1.0)
        self.assertEqual(projection[2, 2], (2.0 + 0.05) / (0.05 - 2.0))
        self.assertEqual(projection[2, 3], 2 * 2.0 * 0.05 / (0.05 - 2.0))

    def test_sensor_angle_converts_vertical_fov_to_the_larger_axis(self):
        self.assertAlmostEqual(math.degrees(cs.sensor_angle_rad(60.0, 320, 240)), 75.178, places=2)
        self.assertAlmostEqual(math.degrees(cs.sensor_angle_rad(75.0, 320, 240)), 91.309, places=2)
        self.assertAlmostEqual(math.degrees(cs.sensor_angle_rad(60.0, 240, 240)), 60.0)
        self.assertAlmostEqual(math.degrees(cs.sensor_angle_rad(60.0, 240, 320)), 75.178, places=2)

    def test_capture_requires_a_running_simulation(self):
        sim, client = _build()
        try:
            client.sim.stopSimulation()
            with self.assertRaisesRegex(RuntimeError, "running simulation"):
                sim.capture()
        finally:
            sim.close()

    def test_port_open(self):
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        try:
            self.assertTrue(cs.port_open("127.0.0.1", port, 0.5))
            server.close()
            self.assertFalse(cs.port_open("127.0.0.1", port, 0.5))
        finally:
            server.close()


# --------------------------------------------------------------------------------------
# Session connection and error classification
# --------------------------------------------------------------------------------------

class SessionConnectTests(unittest.TestCase):
    def _fake_package(self, client_factory):
        return patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=client_factory)})

    def test_missing_package_is_an_install_hint(self):
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: None}):
            with self.assertRaisesRegex(RuntimeError, "Install requirements-coppelia.txt"):
                cs._CoppeliaSession(None, "127.0.0.1", 1).connect()

    def test_closed_port_names_host_and_port_without_creating_a_client(self):
        class Client:
            def __init__(self, host, port):
                raise AssertionError("the client must not be created before the port probe")

        with self._fake_package(Client), patch.object(cs, "port_open", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "not reachable at 127.0.0.1:23001"):
                cs._CoppeliaSession(None, "127.0.0.1", 23001).connect()

    def test_owned_client_gets_receive_timeout_and_namespaces(self):
        created = {}

        class Client:
            def __init__(self, host, port):
                self.socket, self.context = SimpleNamespace(close=lambda: None), SimpleNamespace()
                self.context.term = lambda: setattr(self, "terminated", True)
                self.required = []
                created["client"] = self

            def require(self, name):
                self.required.append(name)
                return SimpleNamespace(name=name, getSimulationState=lambda: 0)

        with self._fake_package(Client), patch.object(cs, "port_open", return_value=True):
            session = cs._CoppeliaSession(None, "127.0.0.1", 23000)
            session.connect()
            self.assertEqual(created["client"].required, ["sim", "simIK"])
            self.assertEqual(created["client"].socket.RCVTIMEO, 30_000)
            self.assertEqual(session.sim.name, "sim")
            self.assertTrue(session.open)
            session.close()
            self.assertTrue(created["client"].terminated)
            self.assertFalse(session.open)
            session.close()   # idempotent

    def test_injected_client_is_kept_on_close(self):
        client = FakeRemoteClient()
        session = cs._CoppeliaSession(client)
        session.connect()
        self.assertEqual(client.required, ["sim", "simIK"])
        session.close()
        self.assertFalse(session.open)

    def test_client_creation_and_require_failures_are_classified(self):
        class BrokenClient:
            def __init__(self, host, port):
                raise OSError("cannot connect")

        with self._fake_package(BrokenClient), patch.object(cs, "port_open", return_value=True):
            with self.assertRaisesRegex(RuntimeError, f"could not create the ZMQ remote API client for {cs.DEFAULT_HOST}:23000: "
                                                      "OSError: cannot connect"):
                cs._CoppeliaSession(None).connect()

        class NoSim:
            def require(self, name):
                raise Exception("No such function: require")

        with self.assertRaisesRegex(RuntimeError, "could not provide the 'sim' namespace: Exception: No such function"):
            cs._CoppeliaSession(NoSim()).connect()

    def test_remote_errors_keep_server_text_and_timeouts_name_the_app(self):
        client = FakeRemoteClient()
        session = cs._CoppeliaSession(client)
        session.connect()
        client.fail_on["sim.getObjectPose"] = Exception("354: in sim.getObjectPose: one of the function's argument type is not correct.")
        with self.assertRaisesRegex(RuntimeError, "CoppeliaSim remote call object_pose failed: Exception: 354: in sim.getObjectPose"):
            session.object_pose(999)
        client.timeout_on.append("sim.getSimulationTime")
        with self.assertRaisesRegex(RuntimeError, f"the app at {cs.DEFAULT_HOST}:23000 did not answer .*Again"):
            session.simulation_time()
        self.assertTrue(session.open)
        client.fail_on["sim.getSimulationState"] = Exception("boom")
        self.assertFalse(session.open)
        self.assertIn("Exception: boom", session._describe(Exception("boom")))

    def test_joint_interval_reads_limits_and_cyclic_joints(self):
        client = FakeRemoteClient()
        session = cs._CoppeliaSession(client)
        session.connect()
        finger = client.sim.createJoint(_Const.joint_prismatic, _Const.jointmode_dynamic, 0, [0.1, 0.02])
        client.sim.setJointInterval(finger, False, [0.0, 0.04])
        self.assertEqual(session.joint_interval(finger), (0.0, 0.04))
        client.sim.objects[finger].cyclic = True
        self.assertEqual(session.joint_interval(finger), (-math.inf, math.inf))
        client.fail_on["sim.getJointInterval"] = Exception("no such joint")
        with self.assertRaisesRegex(RuntimeError, "remote call joint_interval failed: Exception: no such joint"):
            session.joint_interval(finger)


# --------------------------------------------------------------------------------------
# Construction, scene and lifecycle
# --------------------------------------------------------------------------------------

class ConstructionTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeRemoteClient()
        self.sim, _ = _build(self.client)

    def tearDown(self):
        self.sim.close()

    def test_class_surface_matches_tablesim(self):
        from roboarm.sim import TableSim
        for name in ("width_cm", "height_cm", "table_z", "move_tolerance_m", "move_max_rounds", "move_settle_blocks",
                     "move_stall_cm", "min_tip_clearance_cm", "move_orientation_tolerance_deg", "time_step_s"):
            self.assertEqual(getattr(cs.CoppeliaTableSim, name), getattr(TableSim, name), name)
        self.assertEqual(cs.CoppeliaTableSim.backend, "coppeliasim")
        self.assertEqual(cs.CoppeliaTableSim.physics_engine, "mujoco")
        self.assertEqual(self.sim.backend, "coppeliasim")
        self.assertEqual(self.sim.physics_engine, "mujoco")
        self.assertEqual(self.sim.simulator_version, "4.10.0 rev0")
        self.assertIs(self.sim.client, self.client)

    def test_scene_objects_sit_on_the_table_with_handle_body_ids(self):
        fake = self.client.sim
        self.assertEqual([o.object_id for o in self.sim.objects], ["blue-cube", "red-cube"])
        for obj in self.sim.objects:
            position, _quaternion = fake.world_pose(obj.body_id)
            np.testing.assert_allclose(position, (WORKSPACE_ORIGIN_M[0] + obj.spawn_x_cm / 100,
                                                  WORKSPACE_ORIGIN_M[1] + obj.spawn_y_cm / 100,
                                                  TABLE_Z_M + obj.height_cm / 200), atol=1e-12)
            self.assertEqual(fake.objects[obj.body_id].sizes, (0.05, 0.05, obj.height_cm / 100))
            self.assertEqual(fake.objects[obj.body_id].mass, 0.08)
            self.assertEqual(self.sim.body_colors[obj.body_id], obj.color)
            self.assertFalse(fake.objects[obj.body_id].static)
            self.assertTrue(fake.objects[obj.body_id].respondable)
        table = fake.objects[self.sim.table]
        self.assertEqual(table.sizes, (0.60, 0.60, 0.05))
        np.testing.assert_allclose(fake.world_pose(self.sim.table)[0], (0.45, 0.0, 0.600))
        self.assertTrue(table.static and table.respondable)
        self.assertEqual(table.color, (0.72, 0.70, 0.64))

    def test_from_scenario_and_empty_scene(self):
        scene = make_scenario("four_object_clutter")
        sim = cs.CoppeliaTableSim.from_scenario(scene, client=FakeRemoteClient(), panda_model=PANDA_MODEL)
        try:
            self.assertEqual([o.object_id for o in sim.objects], [entry[0] for entry in scene.objects])
        finally:
            sim.close()
        empty = cs.CoppeliaTableSim([], client=FakeRemoteClient(), panda_model=PANDA_MODEL)
        try:
            self.assertEqual(empty.objects, [])
            self.assertEqual(empty.capture().camera.instance_colors, ())
        finally:
            empty.close()

    def test_engine_selection_and_validation(self):
        self.assertEqual(self.client.sim.engine, 4)
        self.assertEqual(self.client.sim.dt, 1 / 240)
        bullet, client = _build(engine="Bullet")
        try:
            self.assertEqual(client.sim.engine, 0)
            self.assertEqual(bullet.physics_engine, "bullet")
        finally:
            bullet.close()
        with self.assertRaises(ValueError):
            cs.CoppeliaTableSim(client=FakeRemoteClient(), engine="ODE")

    def test_panda_model_resolution(self):
        self.assertEqual(self.client.calls_named("loadModel"), [(PANDA_MODEL,)])
        with patch.dict(os.environ, {cs.PANDA_MODEL_ENV: PANDA_MODEL}):
            sim = cs.CoppeliaTableSim(client=FakeRemoteClient())
            try:
                self.assertEqual(sim.client.calls_named("loadModel"), [(PANDA_MODEL,)])
            finally:
                sim.close()
        empty_app = tempfile.mkdtemp(prefix="roboarm-fake-coppelia-empty-")
        self.addCleanup(shutil.rmtree, empty_app, ignore_errors=True)
        with patch.dict(os.environ, {cs.PANDA_MODEL_ENV: ""}), self.assertRaisesRegex(RuntimeError, cs.PANDA_MODEL_ENV):
            cs.CoppeliaTableSim(client=FakeRemoteClient(app_dir=empty_app))
        sim = cs.CoppeliaTableSim(client=FakeRemoteClient())   # app-path default: <app>/models/...
        try:
            self.assertEqual(sim.client.calls_named("loadModel"), [(PANDA_MODEL,)])
        finally:
            sim.close()
        directory_client = FakeRemoteClient()
        directory_client.sim.string_params[_Const.stringparam_application_path] = APP_DIR
        sim = cs.CoppeliaTableSim(client=directory_client)     # app path reported as a directory
        try:
            self.assertEqual(directory_client.calls_named("loadModel"), [(PANDA_MODEL,)])
        finally:
            sim.close()

    def test_panda_script_removed_and_rig_built(self):
        fake = self.client.sim
        self.assertNotIn("Script", [o.alias for o in fake.objects.values()])
        self.assertEqual(len(self.sim.arm_joints), 7)
        self.assertTrue(all(fake.objects[j].joint_type == _Const.joint_revolute for j in self.sim.arm_joints))
        # The model's root (the centre of its base pedestal) sits 4.13 cm behind and 7 cm above the URDF
        # base, so joint 2 lands where pybullet_data's panda.urdf puts it.
        np.testing.assert_allclose(cs.ROBOT_ROOT_M, (-0.0413, -0.40, TABLE_Z_M + 0.070), atol=1e-12)
        np.testing.assert_allclose(fake.world_pose(self.sim.robot)[0], cs.ROBOT_ROOT_M, atol=1e-12)
        np.testing.assert_allclose(fake.world_pose(self.sim.arm_joints[1])[0], (0.0, -0.40, TABLE_Z_M + 0.333), atol=1e-9)
        np.testing.assert_allclose(self.sim._joint_limits, _FakeSim._PANDA_JOINT_INTERVALS, atol=1e-9)
        self.assertAlmostEqual(self.sim._limit_margin(cs.HOME_JOINTS), -2.3 + 3.0718)   # joint 4 is the closest to a limit
        self.assertAlmostEqual(self.sim._limit_margin((-2.8973, 0.0, 0.0, -3.1416, 0.0, 0.0, 2.8973)), -3.1416 + 3.0718)
        self.assertIsNone(self.sim._ik_solution)
        hand_pos, hand_quat = fake.world_pose(self.sim.hand)
        np.testing.assert_allclose(fake.world_pose(self.sim.ee_link)[0] - hand_pos,
                                   _quat_to_mat(hand_quat) @ np.array([0, 0, 0.105]), atol=1e-9)
        for side, joint, pad in zip((1, -1), self.sim.gripper_joints, self.sim.pads):
            self.assertEqual(fake.objects[joint].joint_type, _Const.joint_prismatic)
            self.assertEqual(fake.objects[joint].interval, (0.0, 0.04))
            self.assertEqual(fake.objects[joint].int_params["max_force"], 40.0)
            self.assertEqual(fake.objects[pad].sizes, (0.02, 0.01, 0.054))
            self.assertEqual(fake.objects[pad].parent, joint)
            self.assertEqual(fake.objects[pad].mass, 0.02)
            np.testing.assert_allclose(fake.getObjectPosition(pad, self.sim.hand), (0.0, side * 0.045, 0.089), atol=1e-9)
        self.assertEqual(fake.objects[self.sim.arm_joints[0]].int_params["max_force"], 120.0)
        self.assertEqual(fake.objects[self.sim.hand].int_params[_Const.shapeintparam_respondable], 0)
        self.assertEqual(fake.objects[self.sim.hand].mass, 0.7)
        self.assertEqual(fake.objects[self.sim.hand].parent,
                         next(h for h, o in fake.objects.items() if o.alias == "connection"))

    def test_simulation_is_stepping_from_the_home_pose(self):
        fake = self.client.sim
        self.assertEqual(fake.state, _Const.simulation_advancing_running)
        self.assertGreater(fake.stepping, 0)
        np.testing.assert_allclose([fake.objects[j].joint_pos for j in self.sim.arm_joints], cs.HOME_JOINTS, atol=1e-6)
        np.testing.assert_allclose([fake.objects[j].joint_pos for j in self.sim.gripper_joints], (0.04, 0.04), atol=1e-6)
        self.assertEqual(self.sim.step_count, 0)
        self.assertAlmostEqual(fake.time, 0.25)

    def test_home_settle_blocks_until_home_and_is_capped(self):
        """The reset steps 0.25 s blocks until every arm joint is within 0.02 rad of HOME_JOINTS
        (a slow controller needs a second block) and never longer than RESET_SETTLE_MAX_S."""
        slow, client = _build(FakeRemoteClient(converge_rate=0.05))   # 0.046 of the initial error after one block
        try:
            self.assertAlmostEqual(client.sim.time, 0.5)               # joint 4: 2.3 * 0.95^60 = 0.106 rad -> one more block
            self.assertLess(slow._home_error_rad(), cs.RESET_JOINT_TOLERANCE_RAD)
            self.assertEqual(slow.step_count, 0)                       # reset steps stay off the clock
            self.assertEqual(slow.read_state().sim_time_s, 0.0)
        finally:
            slow.close()
        with self.assertWarnsRegex(RuntimeWarning, "did not settle at the home pose"):
            stuck, client = _build(FakeRemoteClient(converge_rate=0.0))  # a controller that never moves
        try:
            self.assertAlmostEqual(client.sim.time, cs.RESET_SETTLE_MAX_S)
            self.assertEqual(cs.RESET_SETTLE_MAX_S, 3 * cs.RESET_SETTLE_S)
            self.assertAlmostEqual(stuck._home_error_rad(), 2.3)      # joint 4 never left the model's default pose
        finally:
            stuck.close()

    def test_home_settle_outcome_is_recorded_and_warns_once_per_build(self):
        """Reaching home within the cap sets ``home_settle_converged`` and warns nothing.  Hitting
        the cap keeps the build (the simulator is usable, the clock untouched), records ``False``
        and emits one ``RuntimeWarning`` naming the residual joint error per build -- not per read."""
        home_warning = (RuntimeWarning, "CoppeliaSim arm did not settle at the home pose within 0.75 s "
                                        "(max joint error 2.3 rad)")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            settled, _client = _build(FakeRemoteClient(converge_rate=0.05))   # settles on the second block
            stuck, client = _build(FakeRemoteClient(converge_rate=0.0))
        try:
            self.assertTrue(settled.home_settle_converged)
            self.assertFalse(stuck.home_settle_converged)
            self.assertEqual([(type(w.message), str(w.message)) for w in caught], [home_warning])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(stuck.read_state().step_count, 0)   # a read never warns again
                self.assertEqual(caught, [])
                stuck.reset()                                       # every build judges the settle afresh
                self.assertEqual([(type(w.message), str(w.message)) for w in caught], [home_warning])
                client.knobs["converge_rate"] = 0.5                 # a controller that settles in one block
                stuck.reset()
                self.assertTrue(stuck.home_settle_converged)
                self.assertEqual(len(caught), 1)                    # and a settled build adds none
        finally:
            settled.close()
            stuck.close()


class LifecycleTests(unittest.TestCase):
    def test_close_removes_exactly_the_tracked_handles_and_is_idempotent(self):
        client = FakeRemoteClient()
        sim, _ = _build(client)
        self.assertGreater(len(client.sim.objects), 10)
        sim.close()
        self.assertEqual(client.sim.objects, {})
        self.assertEqual(client.sim.state, _Const.simulation_stopped)
        self.assertEqual(client.simIK.env, None)
        removed = [args[0][0] for name, args in client.calls if name == "removeObjects" and args[0]]
        self.assertEqual(len(removed), len(set(removed)))   # nothing is removed twice
        sim.close()
        self.assertEqual(len([1 for name, _ in client.calls if name == "removeModel"]), 1)

    def test_reset_rebuilds_with_fresh_handles_and_clock(self):
        sim, client = _build()
        try:
            first = [o.body_id for o in sim.objects]
            sim.execute(Action("move", 30, 30, 10))
            self.assertGreater(sim.step_count, 0)
            sim.reset()
            self.assertEqual([o.object_id for o in sim.objects], ["blue-cube", "red-cube"])
            self.assertNotEqual([o.body_id for o in sim.objects], first)
            self.assertEqual(sim.step_count, 0)
            self.assertEqual(sim.read_state().sim_time_s, 0.0)
            self.assertEqual(client.sim.state, _Const.simulation_advancing_running)
            self.assertAlmostEqual(client.sim.time, 0.25)
            self.assertEqual(client.sim.objects[sim.objects[0].body_id].parent, -1)
        finally:
            sim.close()

    def test_closed_sim_rejects_use(self):
        sim, _ = _build()
        sim.close()
        with self.assertRaisesRegex(RuntimeError, "cannot reset a closed"):
            sim.reset()
        self.assertEqual(sim.objects, [])

    def test_cleanup_failures_are_reported_after_every_stage(self):
        client = FakeRemoteClient()
        sim, _ = _build(client)
        client.fail_on["sim.stopSimulation"] = Exception("app died")
        with self.assertRaisesRegex(RuntimeError, "cleanup failed: stop_and_wait: .*app died"):
            sim.close()
        self.assertEqual(sim.objects, [])
        self.assertEqual(client.sim.objects, {})
        self.assertIsNotNone(sim._session.sim)   # a failed close() keeps the session for the repeat
        sim.close()                               # nothing is left to remove: the repeat disconnects
        self.assertIsNone(sim._session.sim)

    def test_build_failure_cleans_up_what_was_created(self):
        client = FakeRemoteClient()
        client.fail_on["sim.startSimulation"] = Exception("cannot start")
        with self.assertRaisesRegex(RuntimeError, "start_simulation failed: Exception: cannot start"):
            cs.CoppeliaTableSim(DEFAULT_SCENE, client=client, panda_model=PANDA_MODEL)
        self.assertEqual(client.sim.objects, {})

    def test_failure_inside_the_gripper_build_leaves_no_orphan(self):
        """Every handle is registered before the next remote call: a failure between the creation
        of the hand, the EE dummy, a finger joint or a pad and its parenting (while it still sits
        at scene level), or inside a creation helper, still removes it -- and only it."""
        # (failing call, ordinal of the failing call) -- the build's own calls come first, so the
        # ordinals count from the start of the construction.
        cases = (("sim.setObjectParent", 1),     # the hand, before it joins the model tree
                 ("sim.setObjectParent", 2),     # the EE dummy
                 ("sim.setObjectParent", 3),     # the left finger joint
                 ("sim.setObjectParent", 4),     # the left pad
                 ("sim.setShapeColor", 4),       # the hand, inside create_cuboid
                 ("sim.setExplicitHandling", 1))  # the workspace RGB sensor
        for call, ordinal in cases:
            with self.subTest(fail=f"{call} #{ordinal}"):
                client = FakeRemoteClient()
                bystander = client.sim.createDummy(0.01)   # the application's own scene is left alone
                client.fail_on_nth[call] = ordinal
                with self.assertRaisesRegex(RuntimeError, f"call #{ordinal} of {call}"):
                    cs.CoppeliaTableSim(DEFAULT_SCENE, client=client, panda_model=PANDA_MODEL)
                # The failure landed where intended: on an object that still sat at scene level (the
                # constructor's own cleanup runs afterwards, so locate the failing call in the log).
                position = [i for i, (name, _args) in enumerate(client.calls) if name == call.split(".")[1]][ordinal - 1]
                self.assertIn(client.calls[position][1][0], client.scene_level_at_failure)
                self.assertEqual(list(client.sim.objects), [bystander])      # scene count back to the baseline

    def test_constructor_failure_whose_cleanup_also_fails_disconnects_and_reports_both(self):
        client = FakeRemoteClient()
        client.fail_on["sim.setObjectParent"] = Exception("transport timeout")
        client.fail_on_nth["sim.stopSimulation"] = 2   # the teardown's stop; the build's was the first
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda host, port: client)}), \
                patch.object(cs, "port_open", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "set_object_parent failed: .*; cleanup after this failure also "
                                                       "failed: CoppeliaTableSim cleanup failed: stop_and_wait: .*injected"):
                cs.CoppeliaTableSim(DEFAULT_SCENE, panda_model=PANDA_MODEL)
        self.assertEqual(client.sim.objects, {})
        self.assertTrue(client.terminated)   # nobody can repeat a constructor's cleanup: the client is released

    def test_constructor_failure_reports_a_failing_client_release_as_well(self):
        client = FakeRemoteClient()
        client.fail_on["sim.setObjectParent"] = Exception("transport timeout")
        client.fail_on_nth["sim.stopSimulation"] = 2

        def stuck_term():
            raise OSError("context stuck")
        client.context = SimpleNamespace(term=stuck_term)
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda host, port: client)}), \
                patch.object(cs, "port_open", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "set_object_parent failed: .*; cleanup after this failure also "
                                                       "failed: .*stop_and_wait: .*injected.*; closing the ZMQ remote API "
                                                       "client .* failed: OSError: context stuck"):
                cs.CoppeliaTableSim(DEFAULT_SCENE, panda_model=PANDA_MODEL)

    def test_close_reports_handles_it_cannot_remove_once_the_session_is_gone(self):
        client = FakeRemoteClient()
        sim, _ = _build(client)
        sim._session.close()   # the owner of an injected client ended the session under the instance
        with self.assertRaisesRegex(RuntimeError, "cleanup failed: the session is closed, so the registered handles "
                                                   "cannot be removed"):
            sim.close()
        self.assertGreater(len(client.sim.objects), 10)   # nothing could be removed; it stays registered

    def test_close_interrupted_at_the_model_is_completed_by_a_second_close(self):
        client = FakeRemoteClient()
        bystander = client.sim.createDummy(0.01)
        sim, _ = _build(client)
        model_tree = set(client.sim.getObjectsInTree(sim.robot, _Const.handle_all, 0))
        in_model = model_tree & set(sim._tracked)   # the rig and the wrist sensors live in the model tree
        client.fail_on["sim.removeModel"] = Exception("transport timeout")
        with self.assertRaisesRegex(RuntimeError, "cleanup failed: remove_model: .*transport timeout"):
            sim.close()
        self.assertEqual(set(client.sim.objects), (model_tree - in_model) | {bystander})   # everything else is gone
        self.assertEqual(sim._tracked, [])
        self.assertIsNotNone(sim.robot)                                      # the model stays registered
        with self.assertRaisesRegex(RuntimeError, "cannot reset a closed"):
            sim.reset()                                                      # closed for use from the first call on
        sim.close()
        self.assertEqual(list(client.sim.objects), [bystander])              # scene count back to the baseline
        self.assertEqual((sim._tracked, sim.robot, sim._ik), ([], None, None))
        self.assertIsNone(sim._session.sim)                                  # disconnected
        calls = len(client.calls)
        sim.close()
        self.assertEqual(len(client.calls), calls)                           # the third call is a no-op

    def test_close_interrupted_at_the_tracked_handles_skips_what_vanished_with_the_model(self):
        """The rig is tracked AND lives in the model tree: when the tracked removal fails and the
        model goes first, the repeat skips the handles that vanished instead of failing on them."""
        client = FakeRemoteClient()
        sim, _ = _build(client)
        model_tree = set(client.sim.getObjectsInTree(sim.robot, _Const.handle_all, 0))
        tracked = list(sim._tracked)
        self.assertTrue(set(sim.gripper_joints + sim.pads + [sim.hand, sim.ee_link]) <= set(tracked))
        client.fail_on["sim.removeObjects"] = Exception("transport timeout")
        with self.assertRaisesRegex(RuntimeError, "cleanup failed: remove_objects: .*transport timeout"):
            sim.close()
        self.assertEqual(sim._tracked, tracked)                               # kept for the repeat
        self.assertIsNone(sim.robot)                                          # the model (and the rig in it) went
        self.assertTrue(model_tree.isdisjoint(client.sim.objects))
        self.assertEqual(set(client.sim.objects), (set(tracked) - model_tree))
        sim.close()
        self.assertEqual(client.sim.objects, {})
        self.assertEqual(sim._tracked, [])

    def test_rebuild_failure_during_reset_is_cleaned_up_by_close(self):
        client = FakeRemoteClient()
        sim, _ = _build(client)
        client.fail_on["sim.setObjectParent"] = Exception("transport timeout")   # the rebuilt hand's parenting
        with self.assertRaisesRegex(RuntimeError, "set_object_parent failed"):
            sim.reset()
        rebuilt = {o.body_id for o in sim.objects}
        self.assertTrue(rebuilt <= set(client.sim.objects))   # the half-built rebuild stays registered
        sim.close()
        self.assertEqual(client.sim.objects, {})

    def test_reset_repeats_a_teardown_that_failed(self):
        client = FakeRemoteClient()
        sim, _ = _build(client)
        client.fail_on["sim.removeObjects"] = Exception("transport timeout")
        with self.assertRaisesRegex(RuntimeError, "cleanup failed: remove_objects"):
            sim.reset()
        sim.reset()
        self.assertEqual([o.object_id for o in sim.objects], ["blue-cube", "red-cube"])
        self.assertEqual(sim.capture().camera.instance_colors, tuple((o.body_id, o.color) for o in sim.objects))
        sim.close()
        self.assertEqual(client.sim.objects, {})

    def test_unknown_colour_fails_before_touching_the_app(self):
        client = FakeRemoteClient()
        with self.assertRaises(ValueError):
            cs.CoppeliaTableSim([("bad", "purple", 1, 1, 5)], client=client, panda_model=PANDA_MODEL)
        self.assertEqual(client.sim.objects, {})

    def test_close_while_holding_cleans_up(self):
        sim, client = _build()
        sim.execute(Action("move", 35, 16, 5.6))
        self.assertTrue(sim.execute(Action("gripper", state="closed")).accepted)
        sensor = sim._grasp_constraint
        sim.close()   # the grasp force sensor was created while running and vanishes at stop
        self.assertEqual(client.sim.objects, {})
        self.assertNotIn(sensor, client.sim.objects)
        self.assertIsNone(sim.held)
        self.assertIsNone(sim._grasp_constraint)

    def test_reset_while_holding_rebuilds_cleanly(self):
        sim, client = _build()
        sim.execute(Action("move", 35, 16, 5.6))
        self.assertTrue(sim.execute(Action("gripper", state="closed")).accepted)
        sim.reset()
        fresh, fresh_client = _build()
        try:
            self.assertEqual(sorted(o.alias for o in client.sim.objects.values()),
                             sorted(o.alias for o in fresh_client.sim.objects.values()))   # same scene as a fresh build
        finally:
            fresh.close()
        self.assertIsNone(sim.held)
        self.assertEqual([o.object_id for o in sim.objects], ["blue-cube", "red-cube"])
        sim.close()
        self.assertEqual(client.sim.objects, {})

    def test_stop_waits_for_the_application(self):
        sim, client = _build(FakeRemoteClient(stop_delay_polls=3))
        before = len(client.calls_named("getSimulationState"))
        sim.close()
        self.assertGreaterEqual(len(client.calls_named("getSimulationState")) - before, 4)


# --------------------------------------------------------------------------------------
# Stepping, state and the placement oracle
# --------------------------------------------------------------------------------------

class SteppingTests(unittest.TestCase):
    def setUp(self):
        self.sim, self.client = _build()

    def tearDown(self):
        self.sim.close()

    def test_step_advances_the_clock_and_counts(self):
        start = self.client.sim.time
        self.sim._step(120)
        self.assertAlmostEqual(self.client.sim.time - start, 120 / 240)
        self.assertEqual(self.sim.step_count, 120)
        self.assertAlmostEqual(self.sim.read_state().sim_time_s, 0.5)

    def test_advance_uses_whole_blocks(self):
        self.assertEqual(self.sim._advance(0.75), 180)
        self.assertEqual(self.sim.step_count, 180)
        self.assertEqual(self.sim._advance(0.5), 120)

    def test_verify_placement_settle_advances_the_clock(self):
        verify_placement(self.sim, "blue-cube", (54, 8))
        self.assertEqual(self.sim.step_count, PLACEMENT_SETTLE_STEPS)
        self.assertAlmostEqual(self.sim.read_state().sim_time_s, PLACEMENT_SETTLE_STEPS / 240)

    def test_advance_guard_stops_when_the_clock_does_not_move(self):
        self.client.sim.stopSimulation()
        with self.assertRaises(RuntimeError):
            self.sim._advance(0.75)

    def test_read_state_is_json_plain_and_complete(self):
        state = self.sim.read_state()
        self.assertIsInstance(state, SimState)
        self.assertEqual(state.backend, "coppeliasim")
        self.assertEqual(state.physics_engine, "mujoco")
        self.assertEqual(state.step_count, 0)
        self.assertEqual(state.sim_time_s, 0.0)
        self.assertEqual(len(state.joint_positions_rad), 7)
        self.assertEqual(len(state.finger_positions), 2)
        np.testing.assert_allclose(state.finger_positions, (0.04, 0.04), atol=1e-6)
        self.assertIsNone(state.held_id)
        self.assertEqual([o.object_id for o in state.objects], ["blue-cube", "red-cube"])
        self.assertTrue(all(not o.held for o in state.objects))
        np.testing.assert_allclose(state.objects[0].position_m, (0.5, -0.14, TABLE_Z_M + 0.025))
        json.dumps(asdict(state))

    def test_get_body_pose_velocity_and_errors(self):
        obj = self.sim.objects[1]
        position, quaternion = self.sim.get_body_pose(obj.body_id)
        np.testing.assert_allclose(position, (WORKSPACE_ORIGIN_M[0] + 0.42, WORKSPACE_ORIGIN_M[1] + 0.42, TABLE_Z_M + 0.04))
        np.testing.assert_allclose(quaternion, (0, 0, 0, 1), atol=1e-12)
        linear, angular = self.sim.get_body_velocity(obj.body_id)
        self.assertEqual(linear, (0.0, 0.0, 0.0))
        self.assertEqual(angular, (0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "unknown body_id 12345"):
            self.sim.get_body_pose(12345)
        with self.assertRaisesRegex(ValueError, "unknown body_id 12345"):
            self.sim.get_body_velocity(12345)
        self.client.fail_on["sim.getObjectPose"] = _ZmqAgain("timeout")
        with self.assertRaisesRegex(RuntimeError, "did not answer"):
            self.sim.get_body_pose(obj.body_id)
        self.client.fail_on["sim.getObjectVelocity"] = _ZmqAgain("timeout")
        with self.assertRaisesRegex(RuntimeError, "did not answer"):
            self.sim.get_body_velocity(obj.body_id)
        self.assertFalse(self.sim.grasp_constraint_active)

    def test_state_tracks_a_move_and_grasp(self):
        before = self.sim.read_state()
        result = self.sim.execute(Action("move", 35, 16, 15.6))
        self.assertTrue(result.accepted, result.detail)
        after = self.sim.read_state()
        self.assertEqual(after.step_count - before.step_count, 180)
        self.assertAlmostEqual(after.sim_time_s, after.step_count / 240)
        np.testing.assert_allclose(after.ee_position_m, cs.workspace_target_m(35, 16, 15.6), atol=1e-4)
        self.sim.execute(Action("move", 35, 16, 5.6))
        self.sim.execute(Action("gripper", state="closed"))
        state = self.sim.read_state()
        blue = self.sim.objects[0]
        self.assertEqual(state.held_id, blue.body_id)
        self.assertTrue(state.objects[0].held and not state.objects[1].held)
        self.assertTrue(self.sim.grasp_constraint_active)
        np.testing.assert_allclose(state.finger_positions, (0.0, 0.0), atol=1e-6)

    def test_read_state_reports_the_ee_in_pybullet_convention(self):
        """``ee_quaternion_xyzw`` is the EE dummy's orientation composed with a 180 degree turn
        about the approach axis, so a reached target reads PyBullet's (1, 0, 0, 0); the move
        gate keeps judging the dummy's own orientation."""
        turn = cs.EE_PYBULLET_FRAME_QUATERNION
        np.testing.assert_allclose(cs.quat_to_matrix(turn), np.diag([-1.0, -1.0, 1.0]), atol=1e-12)   # x -> -x, y -> -y, z -> z
        home = self.sim.read_state()
        raw = self.client.sim.world_pose(self.sim.ee_link)[1]
        np.testing.assert_allclose(home.ee_quaternion_xyzw, cs.quaternion_multiply(raw, turn), atol=1e-12)
        np.testing.assert_allclose(home.ee_position_m, self.sim._ee_pose()[0], atol=1e-12)   # position unchanged
        self.sim.execute(Action("move", 35, 16, 15.6))
        state = self.sim.read_state()
        raw = self.client.sim.world_pose(self.sim.ee_link)[1]
        np.testing.assert_allclose(cs.quat_to_matrix(raw), cs.quat_to_matrix(self.sim._orientation), atol=1e-6)
        np.testing.assert_allclose(cs.quat_to_matrix(state.ee_quaternion_xyzw), cs.quat_to_matrix((1.0, 0.0, 0.0, 0.0)), atol=1e-6)
        dot = abs(sum(a * b for a, b in zip(state.ee_quaternion_xyzw, (1.0, 0.0, 0.0, 0.0))))
        self.assertLess(math.degrees(2.0 * math.acos(min(1.0, dot))), 0.01)


# --------------------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------------------

class CameraTests(unittest.TestCase):
    def setUp(self):
        self.sim, self.client = _build()

    def tearDown(self):
        self.sim.close()

    def test_frame_contract_and_decoded_handles(self):
        frame = self.sim.capture()
        self.assertEqual(frame.rgb.shape, (240, 320, 3))
        self.assertEqual(frame.rgb.dtype, np.uint8)
        self.assertEqual(frame.depth_m.shape, (240, 320))
        self.assertEqual(frame.depth_m.dtype, np.float32)
        self.assertEqual(frame.segmentation_ids.shape, (240, 320))
        self.assertEqual(frame.segmentation_ids.dtype, np.int32)
        self.assertTrue(np.isfinite(frame.depth_m).all())
        handles = {o.body_id for o in self.sim.objects}
        decoded = set(int(v) for v in np.unique(frame.segmentation_ids))
        self.assertLessEqual(decoded - {BACKGROUND_SEGMENTATION_ID}, set(self.client.sim.objects))
        self.assertLessEqual({o.body_id for o in self.sim.objects}, decoded)
        # Everything else that is decoded is the table, a pad or the hand (robot links are not rendered).
        self.assertLessEqual(decoded - {o.body_id for o in self.sim.objects} - {BACKGROUND_SEGMENTATION_ID},
                         {self.sim.table} | set(self.sim.pads) | {self.sim.hand})
        self.assertEqual(frame.camera.segmentation_scheme, "coded_handle")
        self.assertEqual(frame.camera.instance_colors, tuple((o.body_id, o.color) for o in self.sim.objects))
        self.assertEqual((frame.camera.near_m, frame.camera.far_m, frame.camera.fov_deg), (0.05, 2.0, 60.0))
        np.testing.assert_allclose(frame.camera.eye_m, (0.45, 0, 1.45))
        np.testing.assert_allclose(frame.camera.target_m, (0.45, 0, TABLE_Z_M))
        self.assertEqual((frame.frame_id, frame.auxiliary_frames[0].frame_id), (1, 1))
        self.assertAlmostEqual(float(frame.depth_m[120, 160]), 0.825, places=5)   # table plane, metres
        self.assertEqual(frame.depth_m[0, 0], 2.0)                                 # background = far
        self.assertEqual(frame.segmentation_ids[0, 0], BACKGROUND_SEGMENTATION_ID)
        self.assertEqual(frame.captured_at > 0, True)
        second = self.sim.capture()
        self.assertEqual((second.frame_id, second.auxiliary_frames[0].frame_id), (2, 2))
        wrist = frame.auxiliary_frames[0]
        self.assertEqual((wrist.camera.fov_deg, wrist.camera.near_m, wrist.camera.far_m), (75.0, 0.015, 0.8))
        self.assertEqual(wrist.rgb.shape, (240, 320, 3))
        self.assertEqual(wrist.segmentation_ids.dtype, np.int32)
        self.assertTrue(np.isfinite(wrist.depth_m).all())
        self.assertEqual(wrist.depth_m.dtype, np.float32)

    def test_perception_reads_coded_ids_and_colours_from_fake_frames(self):
        observation = perceive(self.sim.capture())
        by_id = {o.segmentation_id: o for o in observation.objects}
        self.assertEqual(set(by_id), {o.body_id for o in self.sim.objects})
        for obj in self.sim.objects:
            estimate = by_id[obj.body_id]
            self.assertEqual(estimate.object_id, f"body-{obj.body_id}")
            self.assertEqual(estimate.color, obj.color)
            self.assertGreater(estimate.visible_px, 0)
            self.assertTrue(estimate.depth_valid)

    def test_wrist_camera_is_mounted_in_the_ee_frame(self):
        frame = self.sim.capture()
        wrist = frame.auxiliary_frames[0].camera
        position, quaternion = self.client.sim.world_pose(self.sim.ee_link)
        R = cs.quat_to_matrix(quaternion)
        np.testing.assert_allclose(wrist.eye_m, position + R @ np.array([0.05, 0.0, -0.105]), atol=1e-9)
        np.testing.assert_allclose(wrist.target_m, position + R @ np.array([0.05, 0.0, 0.095]), atol=1e-9)
        view = np.asarray(wrist.view_matrix).reshape((4, 4), order="F")
        np.testing.assert_allclose(view @ np.array([*wrist.eye_m, 1.0]), (0, 0, 0, 1), atol=1e-9)
        self.sim.execute(Action("move", 35, 16, 15.6))
        moved = self.sim.capture().auxiliary_frames[0].camera
        self.assertFalse(np.allclose(moved.eye_m, wrist.eye_m))
        self.assertFalse(np.allclose(moved.view_matrix, wrist.view_matrix))
        np.testing.assert_allclose(moved.projection_matrix, wrist.projection_matrix)
        self.assertFalse(np.allclose(self.sim.camera.info.projection_matrix, wrist.projection_matrix))

    def test_coded_sensor_is_co_located_and_in_coded_mode(self):
        fake = self.client.sim
        for camera in (self.sim.camera, self.sim.wrist_camera):
            self.assertEqual(fake.objects[camera.coded_sensor].int_params[_Const.visionintparam_render_mode], 2)
            self.assertEqual(fake.objects[camera.coded_sensor].explicit, 1)
            self.assertEqual(fake.objects[camera.rgb_sensor].explicit, 1)
            self.assertEqual(fake.objects[camera.rgb_sensor].int_params.get(_Const.visionintparam_render_mode), None)
            self.assertEqual(fake.objects[camera.rgb_sensor].near, fake.objects[camera.coded_sensor].near)
        self.sim.capture()
        for camera in (self.sim.camera, self.sim.wrist_camera):
            np.testing.assert_allclose(fake.world_pose(camera.coded_sensor)[0], fake.world_pose(camera.rgb_sensor)[0])
            np.testing.assert_allclose(fake.world_pose(camera.coded_sensor)[1], fake.world_pose(camera.rgb_sensor)[1], atol=1e-12)
        # (co-location is asserted through the world poses above)
        self.assertEqual(len(self.client.calls_named("handleVisionSensor")), 4)
        self.assertAlmostEqual(fake.objects[self.sim.camera.rgb_sensor].angle, math.radians(60))
        self.assertAlmostEqual(fake.objects[self.sim.wrist_camera.rgb_sensor].angle, math.radians(75))
        np.testing.assert_allclose(fake.world_pose(self.sim.wrist_camera.rgb_sensor)[0] - fake.world_pose(self.sim.ee_link)[0],
                                   cs.rotate_vector(fake.world_pose(self.sim.ee_link)[1], (0.05, 0, -0.105)), atol=1e-9)
        self.assertEqual(len(self.client.calls_named("getVisionSensorDepth")), 2)

    def test_vision_buffers_are_validated(self):
        session, fake = self.sim._session, self.client.sim
        self.sim.capture()
        self.client.fail_on["sim.getVisionSensorImg"] = Exception("bad buffer")
        with self.assertRaisesRegex(RuntimeError, "bad buffer"):
            session.vision_image(self.sim.camera.rgb_sensor)
        sensor = fake.objects[self.sim.camera.rgb_sensor]
        sensor.image = sensor.image[:100]
        with self.assertRaisesRegex(RuntimeError, "returned 96000 bytes for 320x240 RGB"):
            session.vision_image(self.sim.camera.rgb_sensor)
        fake.handleVisionSensor(self.sim.camera.rgb_sensor)
        sensor.depth = sensor.depth[:, :10]
        with self.assertRaisesRegex(RuntimeError, "depth values for 320x240"):
            session.vision_depth(self.sim.camera.rgb_sensor)


# --------------------------------------------------------------------------------------
# execute(): moves
# --------------------------------------------------------------------------------------

class MoveTests(unittest.TestCase):
    def setUp(self):
        self.sim, self.client = _build()

    def tearDown(self):
        self.sim.close()

    def test_bounds_and_missing_coordinates(self):
        for action, detail in ((Action("move"), "move requires x, y, z in workspace cm"),
                               (Action("move", 61, 20, 5), "target is outside the 60 x 60 x 30 cm workspace"),
                               (Action("move", 20, 61, 5), "target is outside the 60 x 60 x 30 cm workspace"),
                               (Action("move", 20, 20, 31), "target is outside the 60 x 60 x 30 cm workspace"),
                               (Action("move", -1, 20, 5), "target is outside the 60 x 60 x 30 cm workspace")):
            self.assertEqual(self.sim.execute(action), ActionResult(False, detail))
        self.assertEqual(_steps(self.client), 60)

    def test_happy_path_accepts_after_one_block(self):
        result = self.sim.execute(Action("move", 35, 16, 15.6))
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(result.detail, "Panda arm reached target (position error 0.0 cm, orientation error 0.0 deg)")
        self.assertEqual(_steps(self.client) - 60, 180)
        position, _quaternion = self.sim._ee_pose()
        np.testing.assert_allclose(position, cs.workspace_target_m(35, 16, 15.6), atol=1e-4)
        np.testing.assert_allclose(self.sim._ee_pose()[1], self.sim._orientation, atol=1e-5)
        self.assertEqual(self.sim._orientation, (0.0, 1.0, 0.0, 0.0))
        self.assertEqual(cs._CoppeliaSession.version_string(41000, 0), "4.10.0 rev0")

    def test_fingertip_guard_bracket(self):
        for z_cm in (0, 3, 3.2):
            before = _steps(self.client)
            result = self.sim.execute(Action("move", 35, 16, z_cm))
            self.assertFalse(result.accepted)
            self.assertEqual(result.detail, f"move rejected before execution: predicted fingertip height {z_cm - 3.1:.2f} cm "
                                           f"above the table (minimum 0.20 cm); increase z_cm")
            self.assertEqual(_steps(self.client), before)
        for z_cm in (3.4, 5):
            result = self.sim.execute(Action("move", 35, 16, z_cm))
            self.assertTrue(result.accepted, result.detail)

    def test_preview_move_feasible_and_side_effect_free(self):
        before_steps = _steps(self.client)
        before_joints = [self.sim._session.joint_position(j) for j in self.sim.arm_joints]
        verdict = self.sim.preview_move(Action("move", 35, 16, 15.6))
        self.assertTrue(verdict["supported"])
        self.assertTrue(verdict["feasible"], verdict)
        self.assertTrue(verdict["reachable"])
        self.assertTrue(verdict["tip_guard_pass"])
        self.assertGreaterEqual(verdict["tip_clearance_cm"], self.sim.min_tip_clearance_cm)
        self.assertEqual(_steps(self.client), before_steps)
        self.assertEqual([self.sim._session.joint_position(j) for j in self.sim.arm_joints],
                         before_joints)
        self.assertIsNotNone(verdict["candidate_gripper_aabb_world_m"])

    def test_preview_predicts_tip_guard_and_far_corner_rejects(self):
        low = self.sim.preview_move(Action("move", 35, 16, 2.0))
        self.assertFalse(low["tip_guard_pass"])
        self.assertTrue(low["reachable"])  # IK reaches it; the guard rejects it
        self.assertFalse(low["feasible"])
        far = self.sim.preview_move(Action("move", 60, 60, 15))
        self.assertFalse(far["reachable"])
        self.assertGreater(far["predicted_position_error_cm"], 2.0)
        self.assertFalse(far["feasible"])
        missing = self.sim.preview_move(Action("move", 35, 16, None))
        self.assertFalse(missing["workspace_ok"])
        self.assertFalse(missing["feasible"])
        outside = self.sim.preview_move(Action("move", 90, 10, 10))
        self.assertFalse(outside["workspace_ok"])
        self.assertFalse(outside["feasible"])
        self.assertEqual(_steps(self.client), 60)  # previews never step the scene

    def test_preview_predicts_orientation_bias_failure(self):
        sim, client = _build(FakeRemoteClient(ik_orientation_bias_deg=15.0))
        try:
            verdict = sim.preview_move(Action("move", 35, 16, 15))
            self.assertTrue(verdict["supported"])
            self.assertAlmostEqual(verdict["predicted_orientation_error_deg"], 15.0, places=1)
            self.assertFalse(verdict["reachable"])
            self.assertFalse(verdict["feasible"])
            self.assertTrue(any("orientation" in r for r in verdict["reasons"]))
            self.assertEqual(_steps(client), 60)
        finally:
            sim.close()

    def test_preview_unsupported_without_ik_environment(self):
        self.sim._ik = None
        verdict = self.sim.preview_move(Action("move", 35, 16, 15.6))
        self.assertFalse(verdict["supported"])  # explicit, never fabricated
        self.assertIsNone(verdict["feasible"])
        self.assertIn("not available", verdict["reasons"][0])

    def test_guard_failure_is_a_closed_rejection(self):
        # An IK world that cannot be read scores no candidate; the fingertip guard, which needs the
        # same read, then reports it as a closed rejection (the failure is persistent, as an
        # unreadable IK world is on the application).
        self.client.fail_always["simIK.getObjectPose"] = Exception("ik world vanished")
        result = self.sim.execute(Action("move", 35, 16, 15))
        self.assertEqual(result, ActionResult(False, "move rejected: fingertip clearance check failed (RuntimeError: "
                                                     "CoppeliaSim remote call ik_tip_pose failed: Exception: ik world vanished)"))
        self.assertEqual(_steps(self.client), 60)   # nothing was commanded

    def test_position_bias_exhausts_rounds_and_stalls(self):
        sim, client = _build(FakeRemoteClient(ik_position_bias_m=(0.03, 0.0, 0.0)))
        try:
            before = _steps(client)
            result = sim.execute(Action("move", 35, 16, 15))
            self.assertEqual(result, ActionResult(False, "move failed: end-effector position error 3.0 cm exceeds 2.0 cm"))
            self.assertEqual(_steps(client) - before, 4 * 180)
        finally:
            sim.close()

    def test_orientation_failure_tries_every_round(self):
        for bias, expected in ((15.0, "move failed: end-effector orientation error 15.0 deg exceeds 10.0 deg "
                                      "(position error 0.0 cm)"),
                               (5.0, None)):
            sim, client = _build(FakeRemoteClient(ik_orientation_bias_deg=bias))
            try:
                before = _steps(client)
                result = sim.execute(Action("move", 35, 16, 15))
                self.assertEqual(result.detail, expected or "Panda arm reached target (position error 0.0 cm, "
                                                           "orientation error 5.0 deg)")
                self.assertEqual(_steps(client) - before, 4 * 180 if expected else 180)
            finally:
                sim.close()

    def test_failed_ik_command_leads_to_position_failure(self):
        sim, client = _build(FakeRemoteClient(ik_fail=True))
        try:
            result = sim.execute(Action("move", 35, 16, 15))
            self.assertRegex(result.detail, r"^move failed: end-effector position error \d+\.\d cm exceeds 2\.0 cm$")
            self.assertFalse(result.accepted)
        finally:
            sim.close()

    def test_slow_convergence_needs_a_second_block(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # home does not settle either; irrelevant here
            sim, client = _build(FakeRemoteClient(converge_rate=0.01))
        try:
            before = _steps(client)
            result = sim.execute(Action("move", 35, 16, 15.6))
            self.assertTrue(result.accepted, result.detail)
            self.assertIn(_steps(client) - before, (360, 540))   # more than one 0.75 s block
        finally:
            sim.close()


# --------------------------------------------------------------------------------------
# IK rounds: several seeds, scored by FK error and joint-limit margin
# --------------------------------------------------------------------------------------

class IKSeedingTests(unittest.TestCase):
    """A round solves from every seed and keeps the best :class:`IKCandidate`."""

    def test_candidate_rank(self):
        near = cs.IKCandidate((0.0,), 0.004, 0.5, math.radians(3), 1.0)      # converged, clear, little travel
        far = cs.IKCandidate((0.0,), 0.002, 0.5, math.radians(30), 5.0)      # converged, clear, large travel
        exact_saturated = cs.IKCandidate((0.0,), 0.002, 0.5, 0.0, 0.5)
        inexact_clear = cs.IKCandidate((0.0,), 0.05, 1.0, math.radians(30), 1.0)
        inexact_saturated = cs.IKCandidate((0.0,), 0.012, 1.0, 0.0, 2.0)
        self.assertTrue(near.converged and near.clear_of_limits)
        self.assertTrue(exact_saturated.converged and not exact_saturated.clear_of_limits)
        self.assertFalse(inexact_clear.converged or inexact_saturated.clear_of_limits)
        self.assertLess(near.rank, far.rank)                             # continuity: least travel wins, even against a larger margin
        self.assertLess(replace(far, holding=True).rank, replace(near, holding=True).rank)   # holding an object: the widest margin wins instead
        self.assertLess(replace(far, holding=True).rank, replace(exact_saturated, holding=True).rank)   # saturated still loses while holding
        self.assertLess(near.rank, exact_saturated.rank)                 # a valid alternative rejects a saturated branch
        self.assertLess(exact_saturated.rank, inexact_saturated.rank)     # converged (even saturated) beats not converged
        self.assertLess(inexact_saturated.rank, inexact_clear.rank)       # not converged: FK error decides (the move gate's metric)
        ten, twenty = math.radians(10), math.radians(20)
        self.assertLess(cs.IKCandidate((), 0.001, 0.0, ten, 2.0).rank, cs.IKCandidate((), 0.002, 0.0, ten, 2.0).rank)   # then FK error
        self.assertLess(cs.IKCandidate((), 0.001, 0.0, twenty, 2.0).rank, cs.IKCandidate((), 0.001, 0.0, ten, 2.0).rank)  # then margin
        self.assertLess(cs.IKCandidate((), 0.03, 0.0, 0.0, 1.0).rank, cs.IKCandidate((), 0.03, 0.0, twenty, 5.0).rank)   # not converged: travel, then margin
        # tolerance edges: 1 cm / 5 degrees still converged, 2 degrees still clear of the limits
        edge = cs.IK_SOLVE_TOLERANCE_M, cs.IK_SOLVE_TOLERANCE_DEG, cs.IK_MIN_LIMIT_MARGIN_RAD
        self.assertTrue(cs.IKCandidate((), *edge, 0.0).converged)
        self.assertTrue(cs.IKCandidate((), 0.0, 0.0, cs.IK_MIN_LIMIT_MARGIN_RAD, 0.0).clear_of_limits)
        self.assertFalse(cs.IKCandidate((), cs.IK_SOLVE_TOLERANCE_M * 1.01, 0.0, 1.0, 0.0).converged)
        self.assertFalse(cs.IKCandidate((), 0.0, cs.IK_SOLVE_TOLERANCE_DEG * 1.01, 1.0, 0.0).converged)
        self.assertFalse(cs.IKCandidate((), 0.0, 0.0, cs.IK_MIN_LIMIT_MARGIN_RAD * 0.99, 0.0).clear_of_limits)

    def test_candidate_travel_is_measured_from_the_current_joints(self):
        sim, client = _build()
        try:
            env, _group, ik_joints, _tip, _target = sim._ik
            current = [client.simIK.getJointPosition(env, j) for j in ik_joints]
            client.simIK.setJointPosition(env, ik_joints[0], current[0] + 0.1)
            client.simIK.setJointPosition(env, ik_joints[3], current[3] - 0.2)
            candidate = sim._ik_candidate(sim._ee_pose()[0], sim._orientation, current)
            self.assertAlmostEqual(candidate.travel_rad, 0.3)
            self.assertAlmostEqual(candidate.joints[0], current[0] + 0.1)
            self.assertFalse(candidate.holding)   # nothing is held in this scene
            sim.held = sim.objects[0]
            held_candidate = sim._ik_candidate(sim._ee_pose()[0], sim._orientation, current)
            self.assertTrue(held_candidate.holding)
            sim.held = None
            client.fail_always["simIK.getObjectPose"] = Exception("gone")
            self.assertIsNone(sim._ik_candidate(sim._ee_pose()[0], sim._orientation, current))
        finally:
            sim.close()

    def test_seeds_are_current_previous_home_then_fixed_without_duplicates(self):
        sim, _client = _build()
        try:
            current = [0.1] * 7
            self.assertEqual(sim._ik_seeds(current), [[0.1] * 7, list(cs.HOME_JOINTS)] + [list(seed) for seed in cs.IK_SEEDS])
            sim._ik_solution = (0.2,) * 7
            self.assertEqual(sim._ik_seeds(current)[1], [0.2] * 7)                 # the previous accepted solution seeds second
            self.assertEqual(sim._ik_seeds([0.2] * 7), [[0.2] * 7, list(cs.HOME_JOINTS)] + [list(s) for s in cs.IK_SEEDS])  # == current: once
            sim._ik_solution = cs.HOME_JOINTS
            self.assertEqual(len(sim._ik_seeds(current)), 2 + len(cs.IK_SEEDS))  # previous == HOME: once
            self.assertEqual(len(cs.IK_SEEDS), 2)
            for seed in cs.IK_SEEDS:   # every fixed seed lies inside the model's joint intervals
                self.assertGreaterEqual(sim._limit_margin(seed), cs.IK_MIN_LIMIT_MARGIN_RAD)
        finally:
            sim.close()

    def test_round_solves_from_every_seed_and_rejects_the_saturated_branch(self):
        """Seeded from the scene the solve saturates (joints 2 and 7 at their limits, short of the
        target); the round commands the exact solution a fixed seed converges to instead."""
        client = FakeRemoteClient(ik_saturate_from_current=True)
        sim, client = _build(client)
        try:
            self.assertTrue(all(abs(client.sim.objects[j].joint_pos - q) < 1e-6 for j, q in zip(sim.arm_joints, cs.HOME_JOINTS)))
            seeds = sim._ik_seeds([client.sim.objects[j].joint_pos for j in sim.arm_joints])
            before_solves, before_sets = len(client.calls_named("handleGroup")), len(client.calls_named("setJointPosition"))
            result = sim.execute(Action("move", 35, 16, 15.6))
            self.assertTrue(result.accepted, result.detail)
            self.assertEqual(result.detail, "Panda arm reached target (position error 0.0 cm, orientation error 0.0 deg)")
            self.assertEqual(len(client.calls_named("handleGroup")) - before_solves, len(seeds))   # one solve per seed
            self.assertEqual(len(client.calls_named("setJointPosition")) - before_sets, 7 * (len(seeds) + 2))   # each seed, the winner, the guard's read
            commanded = [client.sim.objects[j].joint_target for j in sim.arm_joints]
            lower2, upper2 = client.sim.objects[sim.arm_joints[1]].interval
            upper7 = client.sim.objects[sim.arm_joints[6]].interval[1]
            self.assertGreater(commanded[1], lower2 + math.radians(2))      # not the saturated branch
            self.assertLess(commanded[6], upper7 - math.radians(2))
            self.assertEqual(sim._ik_solution, tuple(commanded))
        finally:
            sim.close()

    def test_saturated_but_exact_solution_is_used_without_an_alternative(self):
        """When every seed rides a limit but converges, the exact solution is commanded (the
        gate judges the reached pose, not the margin)."""
        sim, client = _build(FakeRemoteClient(ik_pin_joint7_upper=True))
        try:
            result = sim.execute(Action("move", 35, 16, 15.6))
            self.assertTrue(result.accepted, result.detail)
            commanded = [client.sim.objects[j].joint_target for j in sim.arm_joints]
            self.assertAlmostEqual(commanded[6], client.sim.objects[sim.arm_joints[6]].interval[1])
            self.assertAlmostEqual(sim._limit_margin(commanded), 0.0)
        finally:
            sim.close()

    def test_previous_accepted_solution_seeds_the_next_move_and_a_reset_clears_it(self):
        sim, client = _build()
        try:
            self.assertTrue(sim.execute(Action("move", 35, 16, 15.6)).accepted)
            self.assertEqual(sim._ik_solution, tuple(client.sim.objects[j].joint_target for j in sim.arm_joints))
            self.assertFalse(sim.execute(Action("move", 61, 20, 5)).accepted)   # a rejected move keeps the last solution
            self.assertEqual(sim._ik_solution, tuple(client.sim.objects[j].joint_target for j in sim.arm_joints))
            sim.reset()
            self.assertIsNone(sim._ik_solution)
        finally:
            sim.close()

    def test_unscored_round_returns_the_first_seed_for_the_guard_to_report(self):
        """No candidate can be scored (the IK world is unreadable): the round yields the first
        seed unsolved, and the fingertip guard's own read reports the failure."""
        sim, client = _build()
        try:
            client.fail_always["simIK.getObjectPose"] = Exception("gone")
            env, _group, ik_joints, _tip, _target = sim._ik
            current = client.simIK.getJointPosition(env, ik_joints[0])
            joints = sim._solve_ik(cs.workspace_target_m(35, 16, 15.6, sim.table_z), sim._orientation)
            self.assertEqual(len(joints), 7)
            self.assertEqual(joints[0], current)
        finally:
            sim.close()


# --------------------------------------------------------------------------------------
# execute(): gripper and grasp
# --------------------------------------------------------------------------------------

class GraspTests(unittest.TestCase):
    def setUp(self):
        self.sim, self.client = _build()

    def tearDown(self):
        self.sim.close()

    def test_close_without_contact_fails(self):
        before = _steps(self.client)
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertEqual(result, ActionResult(False, "grasp failed: gripper closed without both fingers contacting "
                                                     "a single scene object"))
        self.assertEqual(_steps(self.client) - before, 120)
        self.assertIsNone(self.sim.held)
        self.assertIsNone(self.sim._grasp_constraint)

    def test_single_pad_contact_is_not_a_grasp(self):
        self.sim.execute(Action("move", 35, 16, 5.6))
        self.sim.execute(Action("move", 35, 19.0, 5.6))
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertEqual(result, ActionResult(False, "grasp failed: gripper closed without both fingers contacting "
                                                     "a single scene object"))

    def test_grasp_carries_and_open_releases_in_pybullet_order(self):
        blue = self.sim.objects[0]
        self.sim.execute(Action("move", 35, 16, 15.6))
        self.sim.execute(Action("move", 35, 16, 5.6))
        before = _steps(self.client)
        self.assertEqual(self.sim.execute(Action("gripper", state="closed")), ActionResult(True, "parallel jaw gripper closed"))
        self.assertEqual(_steps(self.client) - before, 120)
        self.assertIs(self.sim.held, blue)
        sensor = self.sim._grasp_constraint
        self.assertTrue(self.sim.grasp_constraint_active)
        self.assertEqual(self.client.sim.objects[blue.body_id].parent, sensor)
        self.assertEqual(self.client.sim.objects[sensor].parent, self.sim.hand)
        np.testing.assert_allclose(self.client.sim.getObjectPosition(sensor, self.sim.hand), (0, 0, 0.05), atol=1e-9)
        self.sim.execute(Action("move", 35, 16, 15))
        self.assertGreater(self.sim.get_body_pose(blue.body_id)[0][2], TABLE_Z_M + 0.05)
        # open: the fingers open while the object is still attached, then it is released
        self.client.calls.clear()
        before = _steps(self.client)
        self.assertEqual(self.sim.execute(Action("gripper", state="open")), ActionResult(True, "parallel jaw gripper open"))
        self.assertEqual(_steps(self.client) - before, 120)
        names = [name for name, _args in self.client.calls]
        self.assertLess(names.index("setJointTargetPosition"), names.index("step"))
        self.assertLess(names.index("step"), names.index("setObjectParent"))
        self.assertIsNone(self.sim.held)
        self.assertIsNone(self.sim._grasp_constraint)
        self.assertFalse(self.sim.grasp_constraint_active)
        self.assertEqual(self.client.sim.objects[blue.body_id].parent, -1)
        self.assertNotIn(sensor, self.client.sim.objects)

    def test_already_holding_and_malformed_actions(self):
        self.sim.execute(Action("move", 35, 16, 5.6))
        self.sim.execute(Action("gripper", state="closed"))
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertEqual(result, ActionResult(False, "grasp failed: gripper already holding blue-cube; "
                                                     "open the gripper before closing again"))
        self.assertEqual(self.sim.execute(Action("gripper", state="half")), ActionResult(False, "unknown or malformed action"))
        self.assertEqual(self.sim.execute(Action("done")), ActionResult(False, "unknown or malformed action"))
        self.assertEqual(self.sim.execute(Action("gripper")), ActionResult(False, "unknown or malformed action"))

    def test_ambiguous_grasp(self):
        sim, _client = _build(FakeRemoteClient(), (("blue-cube", "blue", 30, 18, 5), ("red-cube", "red", 30, 21, 5)))
        try:
            sim.execute(Action("move", 30, 19.5, 5.6))
            result = sim.execute(Action("gripper", state="closed"))
            self.assertEqual(result, ActionResult(False, "grasp failed: gripper closed with both fingers contacting "
                                                         "multiple scene objects (ambiguous grasp)"))
            self.assertIsNone(sim.held)
        finally:
            sim.close()

    def test_sentinel_without_a_held_object_reports_an_object(self):
        self.sim._grasp_constraint = 4242
        result = self.sim.execute(Action("gripper", state="closed"))
        self.assertEqual(result, ActionResult(False, "grasp failed: gripper already holding an object; "
                                                     "open the gripper before closing again"))

    def test_release_clears_a_stale_attachment(self):
        self.sim.execute(Action("move", 35, 16, 5.6))
        self.sim.execute(Action("gripper", state="closed"))
        blue = self.sim.objects[0]
        self.sim.held = None
        self.sim._release_grasp()
        self.assertIsNone(self.sim._grasp_constraint)
        self.assertEqual(self.client.sim.objects[blue.body_id].parent, -1)

    def _grasp_blue(self):
        self.sim.execute(Action("move", 35, 16, 15.6))
        self.sim.execute(Action("move", 35, 16, 5.6))
        self.assertEqual(self.sim.execute(Action("gripper", state="closed")),
                         ActionResult(True, "parallel jaw gripper closed"))
        self.assertIs(self.sim.held, self.sim.objects[0])

    def _recorded_moves(self):
        """Wrap ``_move_to`` so every target it is asked to reach is recorded."""
        targets, original = [], self.sim._move_to

        def record(target, orientation):
            targets.append(tuple(float(v) for v in target))
            return original(target, orientation)

        self.sim._move_to = record
        return targets

    def test_transport_while_holding_lifts_in_place_first(self):
        """A move that raises the held object is split into an in-place lift (current EE x/y,
        target z) and the lateral move, so the object never drags along the table."""
        self._grasp_blue()
        targets = self._recorded_moves()
        result = self.sim.execute(Action("move", 54, 8, 15))
        self.assertTrue(result.accepted, result.detail)
        grasp = cs.workspace_target_m(35, 16, 5.6, TABLE_Z_M)
        self.assertEqual(len(targets), 2)
        np.testing.assert_allclose(targets[0], (grasp[0], grasp[1], cs.workspace_target_m(54, 8, 15, TABLE_Z_M)[2]), atol=1e-6)
        np.testing.assert_allclose(targets[1], cs.workspace_target_m(54, 8, 15, TABLE_Z_M), atol=1e-6)

    def test_descent_while_holding_is_not_split(self):
        self._grasp_blue()
        self.sim.execute(Action("move", 54, 8, 15))
        targets = self._recorded_moves()
        result = self.sim.execute(Action("move", 54, 8, 5.6))
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(len(targets), 1)
        np.testing.assert_allclose(targets[0], cs.workspace_target_m(54, 8, 5.6, TABLE_Z_M), atol=1e-6)

    def test_move_with_empty_gripper_is_not_split(self):
        targets = self._recorded_moves()
        self.assertTrue(self.sim.execute(Action("move", 35, 16, 15.6)).accepted)
        self.assertEqual(len(targets), 1)

    def test_failed_lift_fails_the_move_before_the_lateral_stage(self):
        self._grasp_blue()
        calls = []

        def fail_lift(target, orientation):
            calls.append(tuple(target))
            return ActionResult(False, "move failed: end-effector position error 9.9 cm exceeds 2.0 cm")

        self.sim._move_to = fail_lift
        result = self.sim.execute(Action("move", 54, 8, 15))
        self.assertEqual(result, ActionResult(False, "move failed: end-effector position error 9.9 cm exceeds 2.0 cm"))
        self.assertEqual(len(calls), 1)
        self.assertIs(self.sim.held, self.sim.objects[0])

    def test_small_rise_below_threshold_is_not_split(self):
        self._grasp_blue()
        targets = self._recorded_moves()
        result = self.sim.execute(Action("move", 40, 16, 6.0))   # 0.4 cm rise < 1.0 cm threshold
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(len(targets), 1)

    def test_real_lift_failure_via_ik_bias_aborts_before_lateral_move(self):
        self._grasp_blue()
        grasp_xy = self.sim._ee_pose()[0][:2]
        self.client.knobs["ik_position_bias_m"] = (0.05, 0.0, 0.0)
        result = self.sim.execute(Action("move", 54, 8, 15))
        self.assertFalse(result.accepted)
        self.assertIn("exceeds 2.0 cm", result.detail)
        # Arm never executed the lateral stage toward (54, 8)
        self.assertLess(abs(self.sim._ee_pose()[0][0] - grasp_xy[0]), 0.10)

    def test_pure_vertical_lift_while_holding_is_one_move(self):
        """A target (nearly) straight above the EE is not split into a lift and a second stage
        aiming at the same point: the commanded move already is the lift, so it costs one settle
        block like PyBullet (0.75 s, not 1.50 s).  A target further to the side still lifts in
        place first."""
        self._grasp_blue()
        targets = self._recorded_moves()
        before = _steps(self.client)
        result = self.sim.execute(Action("move", 35, 16, 15))          # straight up by 9.4 cm
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(targets, [cs.workspace_target_m(35, 16, 15, TABLE_Z_M)])
        self.assertEqual(_steps(self.client) - before, 180)
        self.assertGreater(self.sim.get_body_pose(self.sim.objects[0].body_id)[0][2], TABLE_Z_M + 0.05)
        before, targets[:] = _steps(self.client), []
        result = self.sim.execute(Action("move", 35.2, 16.3, 20))      # 3.6 mm to the side, 5 cm up
        self.assertTrue(result.accepted, result.detail)
        self.assertEqual(targets, [cs.workspace_target_m(35.2, 16.3, 20, TABLE_Z_M)])
        self.assertEqual(_steps(self.client) - before, 180)
        before, targets[:] = _steps(self.client), []
        result = self.sim.execute(Action("move", 36.2, 16.3, 25))      # 1 cm to the side, 5 cm up
        self.assertTrue(result.accepted, result.detail)
        goal = cs.workspace_target_m(36.2, 16.3, 25, TABLE_Z_M)
        lift = cs.workspace_target_m(35.2, 16.3, 25, TABLE_Z_M)
        self.assertEqual(len(targets), 2)
        np.testing.assert_allclose(targets[0], (lift[0], lift[1], goal[2]), atol=1e-4)
        np.testing.assert_allclose(targets[1], goal, atol=1e-4)
        self.assertEqual(_steps(self.client) - before, 360)


class ScriptedEpisodeTests(unittest.TestCase):
    """The real ``evaluate_scenario`` on the fake: frames come from ``capture()`` and the
    scripted planner reads ``perceive()`` output like it does under PyBullet (nothing patched)."""

    def _run(self, scenario):
        client = FakeRemoteClient()

        def factory(scene, *, gui=False):
            return cs.CoppeliaTableSim(scene.objects, gui=gui, client=client, panda_model=PANDA_MODEL)

        outcome = evaluate_scenario(scenario, seed=0, sim_factory=factory)
        return client, outcome

    def test_fake_frames_localise_every_object_within_1_5_cm(self):
        for scenario in ("two_object_sort", "four_object_clutter"):
            client, outcome = self._run(scenario)
            self.assertNotEqual(outcome.detail, "target not visible to camera/perception", scenario)
        sim, _client = _build(objects=make_scenario("four_object_clutter").objects)
        try:
            observation = perceive(sim.capture())
            estimates = {e.segmentation_id: e for e in observation.objects}
            for obj in sim.objects:
                estimate = estimates[obj.body_id]
                self.assertLess(abs(estimate.x_cm - obj.spawn_x_cm), 1.5, (obj, estimate))
                self.assertLess(abs(estimate.y_cm - obj.spawn_y_cm), 1.5, (obj, estimate))
                self.assertLess(abs(estimate.height_cm - obj.height_cm), 0.6, (obj, estimate))
        finally:
            sim.close()

    def test_real_evaluate_scenario_runs_on_the_fake(self):
        client, outcome = self._run("two_object_sort")
        self.assertTrue(outcome.success, outcome.detail)
        self.assertTrue(outcome.grasped and outcome.released and outcome.placed and outcome.terminated)
        self.assertLess(outcome.distance_cm, 5.0)
        self.assertEqual([event.accepted for event in outcome.trace], [True] * 6)
        self.assertEqual([event.detail for event in outcome.trace][:3], [
            "Panda arm reached target (position error 0.0 cm, orientation error 0.0 deg)",
            "Panda arm reached target (position error 0.0 cm, orientation error 0.0 deg)",
            "parallel jaw gripper closed"])
        self.assertEqual(client.sim.objects, {})
        self.assertEqual(client.sim.state, _Const.simulation_stopped)

    def test_four_object_clutter_episode_succeeds(self):
        _client, outcome = self._run("four_object_clutter")
        self.assertTrue(outcome.success, outcome.detail)
        self.assertEqual([event.accepted for event in outcome.trace], [True] * 6)
        self.assertEqual(outcome.target_id, make_scenario("four_object_clutter").target_id)


# --------------------------------------------------------------------------------------
# Backend selector wiring (roboarm.backends.sim_factory_for)
# --------------------------------------------------------------------------------------

class BackendWiringTests(unittest.TestCase):
    def test_sim_factory_for_builds_a_coppeliasim_from_settings(self):
        client = FakeRemoteClient()
        original = cs.CoppeliaTableSim.from_scenario

        def from_scenario(scene, *, gui=False, **kwargs):   # inject the fake client where the app would be
            return original(scene, gui=gui, client=client, panda_model=PANDA_MODEL, **kwargs)

        settings = CoppeliaSettings(host="127.0.0.1", port=23000, engine="MuJoCo")
        with patch.object(cs.CoppeliaTableSim, "from_scenario", side_effect=from_scenario) as factory:
            sim = sim_factory_for("coppeliasim", settings)(make_scenario("two_object_sort"), gui=False)
        try:
            factory.assert_called_once_with(ANY, gui=False, host="127.0.0.1", port=23000, engine="mujoco")
            self.assertIsInstance(sim, cs.CoppeliaTableSim)
            self.assertEqual((sim.backend, sim.physics_engine, sim.simulator_version),
                             ("coppeliasim", "mujoco", "4.10.0 rev0"))
            self.assertEqual([o.object_id for o in sim.objects], ["blue-cube", "red-cube"])
            self.assertEqual((client.sim.engine, client.required), (4, ["sim", "simIK"]))
            self.assertEqual(sim._session.host, "127.0.0.1")
            self.assertEqual(sim._session.port, 23000)
        finally:
            sim.close()
        self.assertEqual(client.sim.objects, {})


# --------------------------------------------------------------------------------------
# PyBullet shim and smoke
# --------------------------------------------------------------------------------------

class ShimTests(unittest.TestCase):
    def setUp(self):
        self.sim, self.client = _build()
        self.p = self.sim.p

    def tearDown(self):
        self.sim.close()

    def test_pose_velocity_and_link_state(self):
        obj = self.sim.objects[0]
        position, quaternion = self.p.getBasePositionAndOrientation(obj.body_id, physicsClientId=self.sim.client)
        np.testing.assert_allclose(position, self.sim.get_body_pose(obj.body_id)[0])
        self.assertEqual(quaternion, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual(self.p.getBaseVelocity(obj.body_id, physicsClientId=self.sim.client), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        state = self.p.getLinkState(self.sim.robot, self.sim.ee_link, computeForwardKinematics=True, physicsClientId=self.sim.client)
        self.assertEqual(len(state), 6)
        np.testing.assert_allclose(state[4], self.sim._ee_pose()[0])
        np.testing.assert_allclose(state[5], self.sim._ee_pose()[1])
        self.assertEqual(state[2], (0.0, 0.0, 0.0))
        np.testing.assert_allclose(self.p.getEulerFromQuaternion((1, 0, 0, 0)), (math.pi, 0, 0), atol=1e-12)

    def test_aabb_of_a_resting_cube_and_a_pad(self):
        obj = self.sim.objects[1]
        aabb_min, aabb_max = self.p.getAABB(obj.body_id, -1, physicsClientId=self.sim.client)
        np.testing.assert_allclose(aabb_min, (WORKSPACE_ORIGIN_M[0] + 0.42 - 0.025, WORKSPACE_ORIGIN_M[1] + 0.42 - 0.025, TABLE_Z_M))
        np.testing.assert_allclose(aabb_max[:2], (WORKSPACE_ORIGIN_M[0] + 0.42 + 0.025, WORKSPACE_ORIGIN_M[1] + 0.42 + 0.025))
        self.assertAlmostEqual(aabb_max[2] - aabb_min[2], obj.height_cm / 100)
        pad_min, _pad_max = self.p.getAABB(self.sim.robot, self.sim.pads[0])
        self.assertAlmostEqual(pad_min[2] - self.sim._ee_pose()[0][2], -0.011, places=3)

    def test_joint_state_and_transforms(self):
        for joint, home in zip(self.sim.arm_joints, cs.HOME_JOINTS):
            state = self.p.getJointState(self.sim.robot, joint, physicsClientId=self.sim.client)
            self.assertEqual(len(state), 4)
            self.assertAlmostEqual(state[0], home, places=6)
            self.assertEqual(len(state[2]), 6)
        inv_pos, inv_orn = self.p.invertTransform((0.1, 0.2, 0.3), (1, 0, 0, 0))
        np.testing.assert_allclose(inv_pos, (-0.1, 0.2, 0.3))   # p.invertTransform gives the same
        pos, orn = self.p.multiplyTransforms(inv_pos, inv_orn, (0.1, 0.2, 0.3), (1, 0, 0, 0))
        np.testing.assert_allclose(pos, (0, 0, 0), atol=1e-12)
        self.assertAlmostEqual(abs(orn[3]), 1.0, places=12)   # identity rotation (either sign)

    def test_contact_points_in_pybullet_layout_and_step(self):
        self.sim.execute(Action("move", 35, 16, 5.6))
        self.sim.execute(Action("gripper", state="closed"))
        blue = self.sim.objects[0].body_id
        contacts = self.p.getContactPoints(bodyA=self.sim.robot, physicsClientId=self.client)
        self.assertEqual({c[2] for c in contacts if c[2] in self.sim.body_colors}, {blue})
        for c in contacts:
            self.assertEqual(len(c), 14)
            self.assertEqual(c[1], self.sim.robot)
            self.assertIn(c[3], self.sim.pads)
        cube_side = self.p.getContactPoints(bodyA=blue)
        self.assertTrue(all(blue in (c[1], c[2]) for c in cube_side) and cube_side)
        self.assertTrue(all(c[1] == blue and c[3] == -1 for c in cube_side))
        self.assertEqual(self.p.getContactPoints(bodyA=self.sim.robot, bodyB=self.sim.objects[1].body_id), [])
        pad_only = self.p.getContactPoints(bodyA=self.sim.robot, linkIndexA=self.sim.pads[0], bodyB=blue)
        self.assertEqual({c[3] for c in pad_only}, {self.sim.pads[0]})
        before_count, before = self.sim.step_count, self.client.sim.time
        self.p.stepSimulation(physicsClientId=self.sim.client)
        self.assertAlmostEqual(self.client.sim.time - before, 1 / 240)
        self.assertEqual(self.sim.step_count, before_count + 1)   # the shim steps through the _step choke point
        self.assertTrue(self.p.isConnected(self.sim.client))
        self.client.fail_on["sim.getSimulationState"] = Exception("gone")
        self.assertFalse(self.p.isConnected(self.sim.client))


class SmokeTests(unittest.TestCase):
    def test_main_runs_on_the_fake_client_and_reports_the_scene(self):
        client = FakeRemoteClient()
        sim = cs.CoppeliaTableSim(DEFAULT_SCENE, client=client, panda_model=PANDA_MODEL)
        try:
            summary = coppelia_smoke.main(sim=sim)
            self.assertEqual(summary["objects"], ["blue-cube", "red-cube"])
            self.assertEqual(summary["simulator_version"], "4.10.0 rev0")
            decoded = set(summary["decoded_handles"])
            self.assertLessEqual({o.body_id for o in sim.objects} | {sim.table, BACKGROUND_SEGMENTATION_ID}, decoded)
            self.assertLessEqual(decoded, set(client.sim.objects) | {BACKGROUND_SEGMENTATION_ID})
            self.assertEqual(len(client.calls_named("handleVisionSensor")), 4)
            self.assertEqual(client.sim.state, _Const.simulation_advancing_running)   # a borrowed sim stays open
        finally:
            sim.close()
        self.assertEqual(client.sim.objects, {})

    def test_main_builds_and_closes_its_own_simulator(self):
        client = FakeRemoteClient()
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda host, port: client)}), \
                patch.object(cs, "port_open", return_value=True), patch.dict(os.environ, {cs.PANDA_MODEL_ENV: PANDA_MODEL}):
            summary = coppelia_smoke.main(host="127.0.0.1", port=23000)
        self.assertEqual(summary["physics_engine"], "mujoco")
        self.assertEqual(summary["simulator_version"], "4.10.0 rev0")
        self.assertEqual(client.required, ["sim", "simIK"])
        self.assertEqual(client.socket.RCVTIMEO, cs.RECEIVE_TIMEOUT_MS)
        self.assertTrue(client.terminated)
        self.assertEqual(client.sim.objects, {})
        self.assertEqual(client.sim.state, _Const.simulation_stopped)

    def test_help_exits_zero_without_zmq_or_the_app(self):
        script = ("import sys, runpy; sys.modules['zmq'] = None; sys.argv = ['coppelia_smoke', '--help']; "
                  "runpy.run_module('benchmarks.coppelia_smoke', run_name='__main__')")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--host", result.stdout)

class VersionAndLifecycleHardeningTests(unittest.TestCase):
    def test_simulator_version_survives_reset_and_close(self):
        sim, _client = _build()
        self.assertEqual(sim.simulator_version, "4.10.0 rev0")
        sim.reset()
        self.assertEqual(sim.simulator_version, "4.10.0 rev0")
        sim.close()
        self.assertEqual(sim.simulator_version, "4.10.0 rev0")

    def test_session_close_terms_context_and_clears_state_when_socket_close_fails(self):
        closed_events = []

        class BrokenSocket:
            def close(self):
                closed_events.append("socket")
                raise RuntimeError("socket close failed")

        class GoodContext:
            def term(self):
                closed_events.append("context")

        session = cs._CoppeliaSession(client=SimpleNamespace(socket=BrokenSocket(), context=GoodContext()))
        session._owns_client = True
        session.sim = object()
        session.simIK = object()
        with self.assertRaisesRegex(RuntimeError, "socket close failed"):
            session.close()
        self.assertEqual(closed_events, ["socket", "context"])
        self.assertFalse(session._owns_client)
        self.assertIsNone(session.sim)
        self.assertIsNone(session.simIK)

    def test_release_grasp_clears_held_when_remove_objects_fails(self):
        sim, client = _build()
        try:
            sim.held = sim.objects[0]
            sim._grasp_constraint = sim._attach(sim.objects[0])
            client.fail_on["sim.removeObjects"] = RuntimeError("remove failed")
            with self.assertRaisesRegex(RuntimeError, "remove failed"):
                sim._release_grasp()
            self.assertIsNone(sim.held)
            self.assertIsNone(sim._attached_body_id)
            self.assertIsNotNone(sim._grasp_constraint)
        finally:
            sim.close()

    def test_coppelia_smoke_uses_settings_host_default(self):
        from roboarm.settings import COPPELIA_HOST_DEFAULT, COPPELIA_PORT_DEFAULT
        self.assertEqual(coppelia_smoke.HOST_DEFAULT, COPPELIA_HOST_DEFAULT)
        self.assertEqual(coppelia_smoke.PORT_DEFAULT, COPPELIA_PORT_DEFAULT)


class NeutralAABBAndAutoLaunchTests(unittest.TestCase):
    def test_get_body_aabb_returns_bounds_and_rejects_unknown_id(self):
        sim, _client = _build()
        try:
            aabb_min, aabb_max = sim.get_body_aabb(sim.objects[0].body_id)
            self.assertEqual(len(aabb_min), 3)
            self.assertEqual(len(aabb_max), 3)
            self.assertLess(aabb_min[2], aabb_max[2])
            with self.assertRaisesRegex(ValueError, "unknown body_id"):
                sim.get_body_aabb(999999)
        finally:
            sim.close()

    def test_resolve_coppelia_binary_uses_explicit_file_and_rejects_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "coppeliaSim.sh"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            self.assertEqual(cs._resolve_coppelia_binary(str(fake_bin)), str(fake_bin))
            with self.assertRaisesRegex(RuntimeError, "ROBOARM_COPPELIA_BIN"):
                cs._resolve_coppelia_binary(str(Path(tmp) / "missing.sh"))

    def test_auto_launch_spawns_when_port_closed_and_terminates_owned_proc_on_close(self):
        client = FakeRemoteClient()
        port_states = iter([False, True])
        fake_proc = SimpleNamespace(pid=424242, poll=lambda: None, wait=lambda timeout=None: 0,
                                    terminate=lambda: None, kill=lambda: None)
        popen_calls = []
        killed = []

        def fake_popen(cmd, **kwargs):
            popen_calls.append((cmd, kwargs))
            return fake_proc

        session = cs._CoppeliaSession(host="127.0.0.1", port=23000, auto_launch=True, coppelia_bin="/fake/coppeliaSim.sh")
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda host, port: client)}),                 patch.object(cs, "port_open", side_effect=lambda *a, **kw: next(port_states)),                 patch.object(cs, "_resolve_coppelia_binary", return_value="/fake/coppeliaSim.sh"),                 patch.object(cs.subprocess, "Popen", side_effect=fake_popen),                 patch.object(cs.os, "killpg", side_effect=lambda pid, sig: killed.append((pid, sig))):
            session.connect()
            self.assertEqual(len(popen_calls), 1)
            self.assertEqual(popen_calls[0][0], ["/fake/coppeliaSim.sh", "-h", "-GzmqRemoteApi.rpcPort=23000"])
            self.assertTrue(popen_calls[0][1]["start_new_session"])
            session.close()
        self.assertEqual(killed, [(424242, cs.signal.SIGTERM)])

    def test_auto_launch_does_not_spawn_or_kill_when_port_already_open(self):
        client = FakeRemoteClient()
        popen_calls = []
        session = cs._CoppeliaSession(host="127.0.0.1", port=23000, auto_launch=True)
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda host, port: client)}),                 patch.object(cs, "port_open", return_value=True),                 patch.object(cs.subprocess, "Popen", side_effect=lambda *a, **kw: popen_calls.append(a)):
            session.connect()
            self.assertIsNone(session._proc)
            session.close()
        self.assertEqual(popen_calls, [])

    def test_auto_launch_fast_fails_if_spawned_process_exits_early(self):
        client = FakeRemoteClient()
        exited_proc = SimpleNamespace(pid=424243, poll=lambda: 1, wait=lambda timeout=None: 1)
        session = cs._CoppeliaSession(host="127.0.0.1", port=23001, auto_launch=True)
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda host, port: client)}),                 patch.object(cs, "port_open", return_value=False),                 patch.object(cs, "_resolve_coppelia_binary", return_value="/fake/coppeliaSim.sh"),                 patch.object(cs.subprocess, "Popen", return_value=exited_proc):
            with self.assertRaisesRegex(RuntimeError, "exited with code 1"):
                session.connect()
        self.assertIsNone(session._proc)

    def test_auto_launch_rejects_non_loopback_host(self):
        session = cs._CoppeliaSession(host="10.0.0.5", port=23000, auto_launch=True)
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=FakeRemoteClient)}),                 patch.object(cs, "port_open", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "loopback"):
                session.connect()

    def test_auto_launch_passes_non_default_port_flag_and_escalates_to_sigkill(self):
        client = FakeRemoteClient()
        port_states = iter([False, True])
        killed = []
        waits = [cs.subprocess.TimeoutExpired(cmd=["coppeliaSim.sh"], timeout=5.0), 0]

        class StubbornProc:
            pid = 424244
            def poll(self):
                return None
            def wait(self, timeout=None):
                res = waits.pop(0)
                if isinstance(res, Exception):
                    raise res
                return res

        popen_cmds = []
        session = cs._CoppeliaSession(host="127.0.0.1", port=23050, auto_launch=True)
        with patch.dict(sys.modules, {cs.CLIENT_PACKAGE: SimpleNamespace(RemoteAPIClient=lambda host, port: client)}),                 patch.object(cs, "port_open", side_effect=lambda *a, **kw: next(port_states)),                 patch.object(cs, "_resolve_coppelia_binary", return_value="/fake/coppeliaSim.sh"),                 patch.object(cs.subprocess, "Popen", side_effect=lambda cmd, **kw: (popen_cmds.append(cmd), StubbornProc())[1]),                 patch.object(cs.os, "killpg", side_effect=lambda pid, sig: killed.append((pid, sig))):
            session.connect()
            self.assertEqual(popen_cmds, [["/fake/coppeliaSim.sh", "-h", "-GzmqRemoteApi.rpcPort=23050"]])
            session.close()
        self.assertEqual(killed, [(424244, cs.signal.SIGTERM), (424244, cs.signal.SIGKILL)])

if __name__ == "__main__":
    unittest.main()
