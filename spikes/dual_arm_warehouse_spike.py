"""Throwaway dual-Panda warehouse visual spike.

Loads two Franka Panda models into the already-running CoppeliaSim GUI
(warehouse scene), builds a shared table + puck + cube, and runs a scripted
kinematic relay: left arm picks the cube, places it on a central puck,
retreats; right arm picks it from the puck and places it on a target marker.
Captures GUI screenshots at keyframes via capture_gui.py.

No repo core code is used except copied constants/patterns from
roboarm/backends/coppelia/sim.py. All created objects use the `spike2_`
alias prefix so re-runs can clean up exactly what this script created.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

HOST, PORT = "127.0.0.1", 23000
CS_DIR = os.environ.get(
    "COPPELIASIM_DIR", "/home/devansh/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04")
PANDA_PATH = CS_DIR + "/models/robots/non-mobile/FrankaEmikaPanda.ttm"
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
CAPTURE_PY = (str(SCRIPT_DIR / "capture_gui.py")
              if (SCRIPT_DIR / "capture_gui.py").exists()
              else "/tmp/opencode/roboarm-deploy/capture_gui.py")
OUT_DIR = str(REPO_ROOT / "artifacts" / "deploy" / "spike")
FRAMES_DIR = OUT_DIR + "/frames"

HOME_JOINTS = (0.0, -0.5, 0.0, -2.3, 0.0, 1.8, 0.8)
IK_SEEDS = (
    (0.0, 1.0, 0.0, -2.3, 0.0, 1.8, 0.0),
    (0.0, -0.5, 0.0, -2.3, 0.0, 1.8, -1.5),
)
IK_DAMPING = 0.1
IK_MAX_ITERATIONS = 200
ARM_FORCE = 120.0
FINGER_FORCE = 40.0
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0
HAND_SIZES = (0.06, 0.08, 0.09)
EE_IN_HAND = (0.0, 0.0, 0.105)
PAD_SIZES = (0.02, 0.01, 0.054)
PAD_CENTRE_Z = 0.089
PAD_TIP_PAST_EE = 0.011
TOPDOWN = (0.0, 1.0, 0.0, 0.0)  # EE +z -> world -Z (backend default)

TABLE_CENTRE = (0.65, -3.05)
TABLE_TOP_Z = 0.80
PUCK_TOP_Z = 0.90
CUBE_HALF = 0.035
PICK_XY = (0.43, -2.86)
PLACE_XY = (0.92, -3.24)
PUCK_XY = (0.65, -3.05)
LEFT_ROOT = (0.059, -3.05, 0.87)    # yaw 0 (facing +X); joint2 ~= (0.10,-3.05,1.133)
RIGHT_ROOT = (1.241, -3.05, 0.87)   # yaw pi (facing -X); joint2 ~= (1.20,-3.05,1.133)


def log(*args):
    print(*args, flush=True)


def matrix_to_quat(R):
    """Rotation matrix (columns = local axes) -> xyzw quaternion."""
    m = np.asarray(R, dtype=float)
    tr = float(np.trace(m))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    n = np.linalg.norm(q)
    return tuple(float(v) for v in (q / n)) if n else (0.0, 0.0, 0.0, 1.0)


def sensor_pose(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    up = np.asarray(up, dtype=float)
    z = target - eye
    z = z / np.linalg.norm(z)
    y = up - (up @ z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return tuple(float(v) for v in eye) + matrix_to_quat(np.stack([x, y, z], axis=1))


def quat_angle_deg(a, b):
    d = abs(sum(float(x) * float(y) for x, y in zip(a, b)))
    d = min(1.0, d)
    return math.degrees(2.0 * math.acos(d))


class Spike:
    def __init__(self):
        self.client = RemoteAPIClient(HOST, PORT)
        self.client.socket.RCVTIMEO = 20000
        self.sim = self.client.require("sim")
        self.simIK = self.client.require("simIK")
        self.frame_idx = 0
        self.frames = []
        self.failures = []
        self.cube = None
        self.left = None
        self.right = None

    # -- lifecycle ---------------------------------------------------------
    def stop_and_wait(self):
        self.sim.stopSimulation()
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if int(self.sim.getSimulationState()) == int(self.sim.simulation_stopped):
                return
            time.sleep(0.05)
        log("WARNING: simulation did not report stopped")

    def cleanup_spike(self):
        sim = self.sim
        for _ in range(6):
            handles = [int(h) for h in sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)]
            mine = set()
            for h in handles:
                try:
                    alias = str(sim.getObjectAlias(h, 0))
                except Exception:
                    alias = ""
                if alias.startswith("spike2_"):
                    mine.add(h)
            if not mine:
                return
            roots = []
            for h in mine:
                try:
                    parent = int(sim.getObjectParent(h))
                except Exception:
                    parent = -1
                if parent not in mine:
                    roots.append(h)
            removed = 0
            for root in roots:
                # A removeModel(root) above may already have taken this handle
                # (children re-parented into the model tree); skip stale roots.
                try:
                    current = {int(h) for h in sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)}
                except Exception:
                    current = set()
                if current and root not in current:
                    continue
                try:
                    sim.removeModel(root)
                    removed += 1
                    continue
                except Exception:
                    pass
                try:
                    sim.removeObjects([root])
                    removed += 1
                except Exception as exc:
                    log("cleanup remove failed", root, exc)
            if removed == 0:
                log("cleanup made no progress; mine=", sorted(mine)[:20])
                return

    def frame_camera(self):
        sim = self.sim
        cam = None
        try:
            cam = int(sim.getObject("DefaultCamera"))
        except Exception:
            for h in sim.getObjectsInTree(sim.handle_scene, sim.object_camera_type, 0):
                try:
                    alias = str(sim.getObjectAlias(int(h), 0))
                except Exception:
                    alias = ""
                if "DefaultCamera" in alias:
                    cam = int(h)
                    break
        if cam is None:
            log("DefaultCamera not found; leaving viewpoint unchanged")
            return
        eye = (TABLE_CENTRE[0] + 1.95, TABLE_CENTRE[1] - 1.85, 2.45)
        target = (TABLE_CENTRE[0], TABLE_CENTRE[1], 0.95)
        sim.setObjectPose(cam, list(sensor_pose(eye, target)), sim.handle_world)
        log("DefaultCamera framed at eye", eye, "target", target)

    # -- scene building ----------------------------------------------------
    def create_cuboid(self, sizes, color, pos, alias, *, static=False, respondable=True, mass=0.08):
        sim = self.sim
        h = int(sim.createPrimitiveShape(sim.primitiveshape_cuboid, [float(v) for v in sizes], 0))
        sim.setObjectInt32Parameter(h, sim.shapeintparam_static, int(static))
        sim.setObjectInt32Parameter(h, sim.shapeintparam_respondable, int(respondable))
        if mass is not None:
            sim.setShapeMass(h, float(mass))
        sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, [float(c) for c in color])
        sim.setObjectAlias(h, alias)
        sim.setObjectPosition(h, [float(v) for v in pos], sim.handle_world)
        return h

    def build_environment(self):
        cx, cy = TABLE_CENTRE
        self.create_cuboid((1.7, 1.1, 0.74), (0.32, 0.34, 0.38), (cx, cy, 0.37),
                           "spike2_pedestal", static=True, respondable=True, mass=None)
        self.create_cuboid((1.8, 1.2, 0.06), (0.72, 0.70, 0.65), (cx, cy, TABLE_TOP_Z - 0.03),
                           "spike2_tabletop", static=True, respondable=True, mass=None)
        self.create_cuboid((0.20, 0.20, 0.10), (0.85, 0.45, 0.08), (PUCK_XY[0], PUCK_XY[1], TABLE_TOP_Z + 0.05),
                           "spike2_puck", static=True, respondable=True, mass=None)
        self.create_cuboid((0.24, 0.24, 0.006), (0.15, 0.75, 0.25),
                           (PLACE_XY[0], PLACE_XY[1], TABLE_TOP_Z + 0.003),
                           "spike2_target_marker", static=True, respondable=False, mass=None)
        self.cube = self.create_cuboid((0.07, 0.07, 0.07), (1.0, 0.55, 0.05),
                                       (PICK_XY[0], PICK_XY[1], TABLE_TOP_Z + CUBE_HALF),
                                       "spike2_cube", static=False, respondable=True, mass=0.08)
        log("environment built; cube handle", self.cube)

    def build_arm(self, name, root_pos, yaw_quat):
        sim, simIK = self.sim, self.simIK
        root = int(sim.loadModel(PANDA_PATH))
        sim.setObjectAlias(root, f"spike2_{name}_root")
        # Remove the native child script that overrides joint targets (backend-verified).
        scripts = []
        for h in sim.getObjectsInTree(root, sim.handle_all, 0):
            h = int(h)
            try:
                full = str(sim.getObjectAlias(h, 1))
            except Exception:
                full = ""
            if full.endswith("Script") or full.endswith("/Script"):
                scripts.append(h)
        if scripts:
            sim.removeObjects(scripts)
        arm_joints = []
        for h in sim.getObjectsInTree(root, sim.object_joint_type, 0):
            h = int(h)
            if int(sim.getJointType(h)) == int(sim.joint_revolute):
                arm_joints.append(h)
        if len(arm_joints) != 7:
            raise RuntimeError(f"{name}: expected 7 revolute joints, found {len(arm_joints)}")
        sim.setObjectPose(root, [float(v) for v in root_pos] + [float(v) for v in yaw_quat], sim.handle_world)
        flange = None
        for h in sim.getObjectsInTree(root, sim.object_forcesensor_type, 0):
            try:
                full = str(sim.getObjectAlias(int(h), 1))
            except Exception:
                full = ""
            if full.endswith("connection"):
                flange = int(h)
                break
        if flange is None:
            raise RuntimeError(f"{name}: flange force sensor ending in 'connection' not found")

        hand = self.create_cuboid(HAND_SIZES, (0.35, 0.35, 0.38), (0, 0, 0),
                                  f"spike2_{name}_hand", static=False, respondable=False, mass=0.7)
        fpose = sim.getObjectPose(flange, sim.handle_world)
        sim.setObjectPose(hand, [float(v) for v in fpose], sim.handle_world)
        sim.setObjectParent(hand, flange, True)

        ee = int(sim.createDummy(0.005))
        sim.setObjectAlias(ee, f"spike2_{name}_ee")
        sim.setObjectParent(ee, hand, False)
        sim.setObjectPosition(ee, [float(v) for v in EE_IN_HAND], hand)

        gripper_joints = []
        pads = []
        for side, side_name in ((+1, "left"), (-1, "right")):
            joint = int(sim.createJoint(sim.joint_prismatic, sim.jointmode_dynamic, 0, [0.1, 0.02]))
            sim.setObjectAlias(joint, f"spike2_{name}_finger_{side_name}")
            sim.setObjectParent(joint, hand, False)
            sim.setObjectPosition(joint, [0.0, 0.0, PAD_CENTRE_Z], hand)
            sim.setObjectOrientation(joint, [-side * math.pi / 2, 0.0, 0.0], hand)
            sim.setJointInterval(joint, False, [0.0, GRIPPER_OPEN])
            pad = self.create_cuboid(PAD_SIZES, (0.9, 0.9, 0.2), (0, 0, 0),
                                     f"spike2_{name}_pad_{side_name}", static=False, respondable=True, mass=0.02)
            sim.setObjectParent(pad, joint, False)
            sim.setObjectPosition(pad, [0.0, side * 0.005, PAD_CENTRE_Z], hand)
            sim.setObjectOrientation(pad, [0.0, 0.0, 0.0], hand)
            gripper_joints.append(joint)
            pads.append(pad)

        for j in arm_joints:
            sim.setJointMode(j, sim.jointmode_dynamic)
            sim.setObjectInt32Parameter(j, sim.jointintparam_dynctrlmode, sim.jointdynctrl_position)
            sim.setJointMaxForce(j, ARM_FORCE)
        for j in gripper_joints:
            sim.setJointMode(j, sim.jointmode_dynamic)
            sim.setObjectInt32Parameter(j, sim.jointintparam_dynctrlmode, sim.jointdynctrl_position)
            sim.setJointMaxForce(j, FINGER_FORCE)

        limits = []
        for j in arm_joints:
            cyclic, interval = sim.getJointInterval(j)
            if cyclic:
                limits.append((-math.inf, math.inf))
            else:
                limits.append((float(interval[0]), float(interval[0]) + float(interval[1])))

        target_dummy = int(sim.createDummy(0.01))
        sim.setObjectAlias(target_dummy, f"spike2_{name}_ik_target")
        sim.setObjectParent(target_dummy, sim.handle_world, False)
        sim.setObjectPosition(target_dummy, [0.0, 0.0, 0.0], sim.handle_world)

        env = int(simIK.createEnvironment())
        group = int(simIK.createGroup(env))
        _element, sim_to_ik, _ik_to_sim = simIK.addElementFromScene(
            env, group, root, ee, target_dummy, simIK.constraint_pose)
        simIK.setGroupCalculation(env, group, simIK.method_damped_least_squares, IK_DAMPING, IK_MAX_ITERATIONS)

        arm = dict(name=name, root=root, flange=flange, hand=hand, ee=ee,
                   arm_joints=arm_joints, gripper_joints=gripper_joints, pads=pads,
                   limits=limits, last_solution=None,
                   ik=(env, group, [int(sim_to_ik[j]) for j in arm_joints],
                       int(sim_to_ik[ee]), int(sim_to_ik[target_dummy])))
        log(f"arm {name}: root={root} flange={flange} hand={hand} ee={ee} joints={arm_joints}")
        return arm

    # -- motion ------------------------------------------------------------
    def advance(self, seconds):
        start = float(self.sim.getSimulationTime())
        calls = 0
        while float(self.sim.getSimulationTime()) - start < seconds - 1e-9 and calls < 20000:
            self.sim.step()
            calls += 1
        return calls

    def ee_pose(self, arm):
        pose = self.sim.getObjectPose(arm["ee"], self.sim.handle_world)
        return tuple(float(v) for v in pose[:3]), tuple(float(v) for v in pose[3:7])

    def solve_ik(self, arm, target, orientation=TOPDOWN):
        simIK = self.simIK
        env, group, ik_joints, ik_tip, ik_target = arm["ik"]
        simIK.syncFromSim(env, [group])
        current = [float(simIK.getJointPosition(env, j)) for j in ik_joints]
        simIK.setObjectPose(env, ik_target, [float(v) for v in target] + [float(v) for v in orientation],
                            simIK.handle_world)
        seeds = [[float(v) for v in current]]
        extras = []
        if arm["last_solution"] is not None:
            extras.append(arm["last_solution"])
        extras.append(HOME_JOINTS)
        extras.extend(IK_SEEDS)
        for seed in extras:
            cand = [float(v) for v in seed]
            if cand not in seeds:
                seeds.append(cand)
        best = None
        for seed in seeds:
            for j, q in zip(ik_joints, seed):
                simIK.setJointPosition(env, j, float(q))
            simIK.handleGroup(env, group)
            joints = [float(simIK.getJointPosition(env, j)) for j in ik_joints]
            pose = simIK.getObjectPose(env, ik_tip, simIK.handle_world)
            pos = tuple(float(v) for v in pose[:3])
            quat = tuple(float(v) for v in pose[3:7])
            err = math.dist(pos, target)
            oerr = quat_angle_deg(quat, orientation)
            margin = min(min(q - lo, hi - q) for q, (lo, hi) in zip(joints, arm["limits"]))
            travel = sum(abs(a - b) for a, b in zip(joints, current))
            score = err + math.radians(oerr) * 0.05 - min(margin, 0.5) * 0.005 + travel * 0.0005
            item = (score, joints, err, oerr)
            if best is None or item[0] < best[0]:
                best = item
        joints = best[1]
        for j, q in zip(ik_joints, joints):
            simIK.setJointPosition(env, j, float(q))
        return joints, best[2], best[3]

    def move_to(self, arm, target, label, orientation=TOPDOWN):
        target = tuple(float(v) for v in target)
        last_err = math.inf
        for rnd in range(3):
            joints, ik_err, ik_oerr = self.solve_ik(arm, target, orientation)
            for j, q in zip(arm["arm_joints"], joints):
                self.sim.setJointTargetPosition(j, float(q))
            elapsed = 0.0
            since_cap = 0.0
            while elapsed < 3.5:
                self.advance(0.25)
                elapsed += 0.25
                since_cap += 0.25
                pos, quat = self.ee_pose(arm)
                last_err = math.dist(pos, target)
                oerr = quat_angle_deg(quat, orientation)
                if since_cap >= 0.75 and elapsed < 3.0:
                    self.capture(f"{label}-r{rnd}")
                    since_cap = 0.0
                if last_err <= 0.01 and oerr <= 10.0:
                    arm["last_solution"] = tuple(joints)
                    log(f"MOVE {arm['name']} {label}: OK err={last_err*100:.1f}cm oerr={oerr:.1f}deg ik_err={ik_err*100:.1f}cm")
                    return True
            log(f"MOVE {arm['name']} {label}: round {rnd} not settled err={last_err*100:.1f}cm ik_err={ik_err*100:.1f}cm ik_oerr={ik_oerr:.1f}deg")
        self.failures.append(f"move {arm['name']} {label} err={last_err*100:.1f}cm target={target}")
        log(f"MOVE {arm['name']} {label}: FAILED err={last_err*100:.1f}cm")
        return False

    def home(self, arm, label):
        for j, q in zip(arm["arm_joints"], HOME_JOINTS):
            self.sim.setJointTargetPosition(j, float(q))
        self.advance(1.2)
        pos, _ = self.ee_pose(arm)
        log(f"HOME {arm['name']} {label}: ee={tuple(round(v,3) for v in pos)}")
        self.capture(f"home-{arm['name']}-{label}")

    def set_fingers(self, arm, opened, label):
        width = GRIPPER_OPEN if opened else GRIPPER_CLOSED
        for j in arm["gripper_joints"]:
            self.sim.setJointTargetPosition(j, float(width))
        self.advance(0.5)
        log(f"GRIPPER {arm['name']} {label}: {'open' if opened else 'closed'}")
        arm["holding"] = not opened

    def attach_cube(self, arm):
        # Backend-proven carry: a force sensor parented to the hand rigidly
        # carries an object parented to it (direct hand parenting does not).
        sim = self.sim
        sensor = int(sim.createForceSensor(0, [0] * 5, [0.0] * 5))
        sim.setObjectAlias(sensor, f"spike2_{arm['name']}_grasp_sensor")
        sim.setObjectParent(sensor, arm["hand"], False)
        sim.setObjectPosition(sensor, [0.0, 0.0, 0.05], arm["hand"])
        sim.setObjectParent(self.cube, sensor, True)
        arm["grasp_sensor"] = sensor
        self.advance(0.2)
        log(f"ATTACH cube -> {arm['name']} grasp sensor {sensor}")

    def detach_cube(self, arm=None):
        sim = self.sim
        sim.setObjectParent(self.cube, sim.handle_world, True)
        if arm is not None and arm.get("grasp_sensor") is not None:
            try:
                sim.removeObjects([arm["grasp_sensor"]])
            except Exception as exc:
                log("grasp sensor remove failed", exc)
            arm["grasp_sensor"] = None
        self.advance(0.3)
        pos = sim.getObjectPosition(self.cube, sim.handle_world)
        log("DETACH cube world pos", tuple(round(float(v), 3) for v in pos))

    # -- capture -----------------------------------------------------------
    def capture(self, label):
        self.frame_idx += 1
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in label)
        name = f"{self.frame_idx:03d}-{safe}.png"
        path = os.path.join(FRAMES_DIR, name)
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        env.setdefault("XAUTHORITY", "/run/user/1000/.mutter-Xwaylandauth.AKWZ03")
        env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
        try:
            out = subprocess.run([sys.executable, CAPTURE_PY, "--contains", "aws_robomaker",
                                  "--out", path], env=env, capture_output=True, text=True, timeout=40)
            last = (out.stdout.strip().splitlines() or [""])[-1]
            log("CAPTURE", name, last[:220])
            if out.returncode == 0 and os.path.exists(path):
                self.frames.append(path)
                return path
            log("CAPTURE FAILED rc=", out.returncode, (out.stderr or "")[-400:])
        except Exception as exc:
            log("CAPTURE EXC", type(exc).__name__, exc)
        return None

    # -- main sequence -----------------------------------------------------
    def run(self, probe=False):
        sim = self.sim
        os.makedirs(FRAMES_DIR, exist_ok=True)
        try:
            log("version", sim.getInt32Param(sim.intparam_program_version),
                "engine", sim.getInt32Param(sim.intparam_dynamic_engine),
                "state", sim.getSimulationState())
            try:
                log("timestep", sim.getFloatParam(sim.floatparam_simulation_time_step))
            except Exception as exc:
                log("timestep read failed", exc)
            self.stop_and_wait()
            self.cleanup_spike()
            self.frame_camera()
            self.build_environment()
            self.left = self.build_arm("L", LEFT_ROOT, (0.0, 0.0, 0.0, 1.0))
            self.right = self.build_arm("R", RIGHT_ROOT, (0.0, 0.0, 1.0, 0.0))
            sim.setStepping(True)
            sim.startSimulation()
            self.advance(0.3)
            self.set_fingers(self.left, True, "init")
            self.set_fingers(self.right, True, "init")
            self.home(self.left, "init")
            self.home(self.right, "init")
            self.capture("000-built-home")
            if probe:
                log("PROBE DONE")
                return 0

            grasp_z = TABLE_TOP_Z + 0.07           # EE z for a 7 cm cube on the table
            puck_grasp_z = PUCK_TOP_Z + 0.07       # EE z for the cube resting on the puck
            hover_z = 1.18

            # Left arm: pick from the table.
            self.move_to(self.left, (PICK_XY[0], PICK_XY[1], hover_z), "L-hover-pick")
            self.move_to(self.left, (PICK_XY[0], PICK_XY[1], grasp_z), "L-descend-pick")
            self.capture("L-at-pick")
            self.set_fingers(self.left, False, "pick")
            self.attach_cube(self.left)
            self.capture("L-grasped")

            # Left arm: carry to the puck and set the cube down.
            self.move_to(self.left, (PICK_XY[0], PICK_XY[1], hover_z), "L-lift-pick")
            self.move_to(self.left, (PUCK_XY[0], PUCK_XY[1], hover_z), "L-carry-puck")
            self.move_to(self.left, (PUCK_XY[0], PUCK_XY[1], puck_grasp_z), "L-descend-puck")
            self.capture("L-at-puck")
            self.set_fingers(self.left, True, "puck-release")
            self.detach_cube(self.left)
            self.capture("L-released-on-puck")
            self.move_to(self.left, (PUCK_XY[0] - 0.30, PUCK_XY[1] - 0.15, hover_z), "L-retreat")
            self.home(self.left, "after-puck")

            # Right arm: take the cube from the puck.
            self.move_to(self.right, (PUCK_XY[0], PUCK_XY[1], hover_z), "R-hover-puck")
            self.move_to(self.right, (PUCK_XY[0], PUCK_XY[1], puck_grasp_z), "R-descend-puck")
            self.capture("R-at-puck")
            self.set_fingers(self.right, False, "puck-pick")
            self.attach_cube(self.right)
            self.capture("R-grasped")

            # Right arm: place on the target marker.
            self.move_to(self.right, (PUCK_XY[0], PUCK_XY[1], hover_z), "R-lift-puck")
            self.move_to(self.right, (PLACE_XY[0], PLACE_XY[1], hover_z), "R-carry-place")
            self.move_to(self.right, (PLACE_XY[0], PLACE_XY[1], grasp_z), "R-descend-place")
            self.capture("R-at-place")
            self.set_fingers(self.right, True, "place-release")
            self.detach_cube(self.right)
            self.capture("R-released")
            self.move_to(self.right, (PLACE_XY[0] + 0.20, PLACE_XY[1] + 0.20, hover_z), "R-retreat")
            self.home(self.right, "final")
            self.home(self.left, "final")
            self.capture("999-final-home")

            cube_pos = tuple(float(v) for v in sim.getObjectPosition(self.cube, sim.handle_world))
            log("FINAL cube pos", cube_pos, "place_xy", PLACE_XY)
            result = {"frames": self.frames, "failures": self.failures,
                      "final_cube_pos": cube_pos, "place_xy": PLACE_XY}
            with open(os.path.join(OUT_DIR, "spike_result.json"), "w") as fh:
                json.dump(result, fh, indent=2)
            log("RESULT", json.dumps(result)[:800])
            return 1 if self.failures else 0
        finally:
            try:
                self.stop_and_wait()
            except Exception as exc:
                log("stop failed", exc)
            try:
                sim.setStepping(False)
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="build + home + capture only")
    args = ap.parse_args()
    spike = Spike()
    return spike.run(probe=args.probe)


if __name__ == "__main__":
    sys.exit(main())
