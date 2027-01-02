"""Tests for pre-made-asset multi-arm CoppeliaSim scenarios."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from roboarm.backends.coppelia.scenarios import (
    ARM_CATALOG,
    CoppeliaScenarioRunner,
    make_scenario,
    scenario_names,
    validate_scenario,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeSim:
    simulation_stopped = 0
    intparam_dynamic_engine = 1
    floatparam_simulation_time_step = 2
    stringparam_application_path = 3
    sceneobject_joint = 10
    sceneobject_dummy = 11

    def __init__(self, root: Path) -> None:
        self._root = root
        self._next_handle = 100
        self.loaded_scenes: list[str] = []
        self.loaded_models: list[str] = []
        self.saved_scenes: list[str] = []
        self._positions: dict[int, list[float]] = {}
        self._parents: dict[int, int] = {}

    def _alloc(self) -> int:
        self._next_handle += 1
        self._positions[self._next_handle] = [0.0, 0.0, 0.5]
        return self._next_handle

    def getStringParam(self, param: int) -> str:
        return str(self._root)

    def getSimulationState(self) -> int:
        return self.simulation_stopped

    def stopSimulation(self) -> None:
        pass

    def loadScene(self, path: str) -> None:
        self.loaded_scenes.append(path)

    def saveScene(self, path: str) -> None:
        self.saved_scenes.append(path)
        Path(path).write_bytes(b"fake-ttt")

    def setInt32Param(self, param: int, value: int) -> None:
        pass

    def setFloatParam(self, param: int, value: float) -> None:
        pass

    def loadModel(self, path: str) -> int:
        self.loaded_models.append(path)
        return self._alloc()

    def setObjectPosition(self, handle: int, pos: list[float], rel: int) -> None:
        self._positions[handle] = list(pos)

    def setObjectOrientation(self, handle: int, ori: list[float], rel: int) -> None:
        pass

    def setObjectPose(self, handle: int, pose: list[float], rel: int) -> None:
        pass

    def setObjectParent(self, handle: int, parent: int, keep_in_place: bool) -> None:
        self._parents[handle] = parent

    def getObjectPosition(self, handle: int, rel: int) -> list[float]:
        return list(self._positions.get(handle, [0.0, 0.0, 0.5]))

    def getObjectsInTree(self, base: int, obj_type: int, options: int) -> list[int]:
        if obj_type == self.sceneobject_joint:
            return [base + i for i in range(1, 7)]
        if obj_type == self.sceneobject_dummy:
            return [base + 50]
        return []

    def createDummy(self, size: float) -> int:
        return self._alloc()

    def removeObjects(self, handles: list[int]) -> None:
        pass


class _FakeSimIK:
    method_damped_least_squares = 1
    constraint_position = 7
    result_success = 1

    def __init__(self, sim: _FakeSim) -> None:
        self._sim = sim
        self._next_id = 1
        self._pairs: dict[int, tuple[int, int]] = {}
        self.erased_envs: list[int] = []

    def createEnvironment(self) -> int:
        self._next_id += 1
        return self._next_id

    def createGroup(self, env: int) -> int:
        self._next_id += 1
        return self._next_id

    def setGroupCalculation(self, env: int, group: int, method: int, damping: float, max_iters: int) -> None:
        pass

    def addElementFromScene(self, env: int, group: int, base: int, tip: int, target: int, constraints: int) -> None:
        self._pairs[group] = (tip, target)

    def handleGroup(self, env: int, group: int, opts: dict) -> tuple[int, int, list[float]]:
        tip, target = self._pairs[group]
        self._sim._positions[tip] = list(self._sim._positions[target])
        return (self.result_success, 0, [0.0, 0.0])

    def eraseEnvironment(self, env: int) -> None:
        self.erased_envs.append(env)


class _FakeClient:
    def __init__(self, root: Path) -> None:
        self.sim = _FakeSim(root)
        self.sim_ik = _FakeSimIK(self.sim)

    def require(self, name: str):
        if name == "sim":
            return self.sim
        if name == "simIK":
            return self.sim_ik
        raise KeyError(name)


class CoppeliaScenarioSpecTests(unittest.TestCase):
    def test_all_scenarios_are_valid_and_use_premade_assets(self) -> None:
        names = scenario_names()
        self.assertGreaterEqual(len(names), 6)
        for name in names:
            with self.subTest(scenario=name):
                spec = make_scenario(name)
                errors = validate_scenario(spec)
                self.assertEqual(errors, [], f"{name} errors: {errors}")
                self.assertTrue(spec.base_scene_rel_path.endswith(".ttt"))
                self.assertGreaterEqual(len(spec.props), 5)
                self.assertGreaterEqual(len(spec.waypoints), 4)

    def test_required_scenarios_match_constraints(self) -> None:
        # 1 robotic arm in lab
        lab = make_scenario("single_arm_robotics_lab")
        self.assertEqual(len(lab.arms), 1)
        self.assertEqual(lab.category, "lab")

        # 2 arms in assembly (NO Franka!)
        assembly = make_scenario("dual_arm_industrial_assembly")
        self.assertEqual(len(assembly.arms), 2)
        self.assertEqual(assembly.category, "assembly")
        for arm in assembly.arms:
            self.assertFalse(
                ARM_CATALOG[arm.arm_key].is_franka,
                f"dual_arm_industrial_assembly must not use Franka, got {arm.arm_key}",
            )

        # 1 arm in operating theater / hospital
        hospital = make_scenario("hospital_operating_theater")
        self.assertEqual(len(hospital.arms), 1)
        self.assertEqual(hospital.category, "hospital")
        prop_models = [p.model_rel_path for p in hospital.props]
        self.assertTrue(any("mannequin" in m for m in prop_models))
        self.assertTrue(any("signal monitor" in m for m in prop_models))

    def test_unknown_scenario_raises(self) -> None:
        with self.assertRaises(ValueError):
            make_scenario("does_not_exist")

    def test_runner_builds_executes_scripted_ik_and_saves_scene(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_client = _FakeClient(root)
            runner = CoppeliaScenarioRunner(
                "dual_arm_industrial_assembly",
                coppeliasim_root=root,
                client_factory=lambda h, p: fake_client,
            )
            try:
                summary = runner.summary()
                self.assertEqual(summary["scenario"], "dual_arm_industrial_assembly")
                self.assertEqual(len(summary["arms"]), 2)
                self.assertEqual(len(fake_client.sim.loaded_scenes), 1)
                self.assertTrue(fake_client.sim.loaded_scenes[0].endswith("aws_robomaker_warehouse.ttt"))

                reports = runner.run_scripted()
                self.assertEqual(len(reports), len(runner.spec.waypoints))
                self.assertTrue(all(r["ik_converged"] for r in reports))
                self.assertTrue(all(r["error_cm"] == 0.0 for r in reports))

                saved = runner.save_scene(root / "out" / "assembly.ttt")
                self.assertTrue(Path(saved).is_file())
            finally:
                runner.close()
            self.assertEqual(len(fake_client.sim_ik.erased_envs), 2)

    def test_cli_list_and_describe(self) -> None:
        script = REPO_ROOT / "src" / "backend" / "scripts" / "run_coppelia_scenario.py"
        listed = subprocess.run(
            [sys.executable, str(script), "--list"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("single_arm_robotics_lab", listed.stdout)
        self.assertIn("dual_arm_industrial_assembly", listed.stdout)
        self.assertIn("hospital_operating_theater", listed.stdout)

        described = subprocess.run(
            [sys.executable, str(script), "--describe", "hospital_operating_theater"],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(described.stdout)
        self.assertTrue(payload["valid"])
        self.assertEqual(len(payload["arms"]), 1)
        self.assertEqual(payload["arms"][0]["arm_key"], "kuka_iiwa_7")


if __name__ == "__main__":
    unittest.main()
