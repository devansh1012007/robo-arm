"""Unit tests for dual-arm CoppeliaSim labs and single-stage Docker setup."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from roboarm.backends.coppelia import (
    ArmStation,
    CoppeliaLabEnvironment,
    LabFixture,
    LabObject,
    LabSpec,
    arm_base_separation_m,
    lab_names,
    make_lab,
    shared_workspace_overlap,
    validate_lab,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeLabSession:
    """In-memory fake of _CoppeliaSession for offline lab builder tests."""

    def __init__(self, *, engine: int = 4, fail_on_load: bool = False) -> None:
        self.engine = engine
        self.fail_on_load = fail_on_load
        self._next_handle = 1
        self.opened = False
        self.closed = False
        self.running = False
        self.steps = 0
        self.created: list[tuple[str, int]] = []
        self.positions: dict[int, tuple[float, float, float]] = {}
        self.orientations: dict[int, tuple[float, float, float]] = {}
        self.removed: list[int] = []
        self.loaded_models: list[tuple[str, int]] = []

    def _alloc(self, kind: str, track=None) -> int:
        handle = self._next_handle
        self._next_handle += 1
        self.created.append((kind, handle))
        if track is not None:
            track(handle)
        return handle

    def connect(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def stop_and_wait(self) -> None:
        self.running = False

    def set_engine(self, code: int) -> None:
        self.engine = code

    def engine_code(self) -> int:
        return self.engine

    def set_gravity(self, gravity) -> None:
        self.gravity = gravity

    def set_time_step(self, dt: float) -> None:
        self.dt = dt

    def string_param(self, name: str) -> str:
        return "/opt/coppeliaSim/coppeliaSim"

    def create_cuboid(self, sizes, color_rgb, *, static: bool, respondable: bool,
                      mass=None, alias=None, track=None) -> int:
        return self._alloc(f"cuboid:{alias}", track=track)

    def set_object_position(self, handle: int, position, relative_to=None) -> None:
        self.positions[handle] = tuple(position)

    def set_object_orientation(self, handle: int, euler, relative_to=None) -> None:
        self.orientations[handle] = tuple(euler)

    def load_model(self, path: str) -> int:
        if self.fail_on_load:
            raise RuntimeError("simulated load_model failure")
        handle = self._alloc("model")
        self.loaded_models.append((path, handle))
        return handle

    def create_vision_sensor(self, width, height, near, far, fov_deg, *, alias=None, track=None) -> int:
        return self._alloc(f"cam:{alias}", track=track)

    def vision_image(self, handle: int):
        return f"frame-{handle}"

    def set_stepping(self) -> None:
        pass

    def start_simulation(self) -> None:
        self.running = True

    def step(self) -> None:
        self.steps += 1

    def remove_model(self, root: int) -> None:
        self.removed.append(root)

    def remove_objects(self, handles) -> list[int]:
        self.removed.extend(handles)
        return list(handles)


class DualArmLabSpecTests(unittest.TestCase):
    def test_all_builtin_labs_are_valid_dual_arm_scenes(self) -> None:
        names = lab_names()
        self.assertGreaterEqual(len(names), 4)
        for name in names:
            with self.subTest(lab=name):
                spec = make_lab(name)
                errors = validate_lab(spec)
                self.assertEqual(errors, [], f"lab {name} failed validation: {errors}")
                self.assertEqual(len(spec.arms), 2)
                self.assertTrue(shared_workspace_overlap(spec))
                self.assertGreater(arm_base_separation_m(spec), 0.35)
                self.assertGreaterEqual(len(spec.fixtures), 8)
                self.assertGreaterEqual(len(spec.objects), 4)

    def test_unknown_lab_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            make_lab("nonexistent_lab")

    def test_validator_catches_single_arm_overlap_and_bad_material(self) -> None:
        bad = LabSpec(
            name="bad_lab",
            description="invalid test lab",
            arms=(ArmStation("only_one", (0.0, 0.0, 0.75)),),
            fixtures=(
                LabFixture("a", (0.0, 0.0, 0.8), (0.2, 0.2, 0.2), "bogus"),
                LabFixture("b", (0.05, 0.0, 0.8), (0.2, 0.2, 0.2), "steel"),
            ),
            objects=(
                LabObject("o1", "magenta", (0.0, 0.0, 0.8)),
                LabObject("o2", "blue", (0.0, 0.0, 0.8)),
            ),
            overview_eye_m=(0.0, -1.5, 1.5),
            overview_target_m=(0.0, 0.0, 0.75),
            side_eye_m=(1.5, 0.0, 1.2),
            side_target_m=(0.0, 0.0, 0.75),
        )
        errors = validate_lab(bad)
        joined = " | ".join(errors)
        self.assertIn("at least 2 arms", joined)
        self.assertIn("unknown material", joined)
        self.assertIn("solid fixtures overlap", joined)
        self.assertIn("unknown color", joined)
        self.assertIn("objects overlap", joined)

    def test_lab_environment_builds_steps_and_tears_down_cleanly(self) -> None:
        fake = _FakeLabSession(engine=4)
        with tempfile.NamedTemporaryFile(suffix=".ttm", delete=False) as tf:
            model_path = tf.name
        try:
            with patch("roboarm.backends.coppelia.labs._CoppeliaSession", return_value=fake):
                env = CoppeliaLabEnvironment(
                    "dual_arm_handoff_lab",
                    panda_model=model_path,
                    load_arms=True,
                )
                spec = env.spec
                self.assertTrue(fake.opened)
                self.assertEqual(len(env.fixture_handles), len(spec.fixtures))
                self.assertEqual(len(env.object_handles), len(spec.objects))
                self.assertEqual(len(env.arm_handles), 2)
                self.assertEqual(len(fake.loaded_models), 2)
                self.assertEqual(fake.orientations[env.arm_handles["left_arm"]], (0.0, 0.0, 0.0))
                self.assertAlmostEqual(
                    fake.orientations[env.arm_handles["right_arm"]][2],
                    spec.arms[1].yaw_rad,
                )
                env.step(5)
                self.assertEqual(fake.steps, 5)
                self.assertIsNotNone(env.capture_overview())
                summary = env.summary()
                self.assertEqual(summary["arm_count"], 2)
                self.assertEqual(summary["lab"], "dual_arm_handoff_lab")
                created_count = len(fake.created)
                env.close()
                self.assertTrue(fake.closed)
                self.assertEqual(len(fake.removed), created_count)
        finally:
            os.unlink(model_path)

    def test_lab_environment_cleans_up_on_build_failure(self) -> None:
        fake = _FakeLabSession(engine=4, fail_on_load=True)
        with tempfile.NamedTemporaryFile(suffix=".ttm", delete=False) as tf:
            model_path = tf.name
        try:
            with patch("roboarm.backends.coppelia.labs._CoppeliaSession", return_value=fake):
                with self.assertRaises(RuntimeError):
                    CoppeliaLabEnvironment("chemistry_bench_lab", panda_model=model_path)
            self.assertTrue(fake.closed)
            self.assertGreater(len(fake.removed), 0)
        finally:
            os.unlink(model_path)

    def test_lab_cli_list_and_describe(self) -> None:
        script = str(REPO_ROOT / "src" / "backend" / "scripts" / "run_coppelia_lab.py")
        listed = subprocess.run([sys.executable, script, "--list"], check=True, capture_output=True, text=True)
        for name in lab_names():
            self.assertIn(name, listed.stdout)
        described = subprocess.run(
            [sys.executable, script, "--describe", "multi_bay_sorting_lab"],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(described.stdout)
        self.assertTrue(payload["valid"])
        self.assertEqual(payload["arms"], ["west_arm", "east_arm"])


class DockerConfigTests(unittest.TestCase):
    def test_single_stage_dockerfile_is_pinned_non_root_and_no_pybullet(self) -> None:
        dockerfile_path = REPO_ROOT / "docker" / "coppelia.Dockerfile"
        self.assertTrue(dockerfile_path.is_file())
        self.assertFalse((REPO_ROOT / "Dockerfile").exists())
        dockerfile = dockerfile_path.read_text(encoding="utf-8")
        from_lines = [line for line in dockerfile.splitlines() if line.strip().startswith("FROM ")]
        self.assertEqual(len(from_lines), 1, f"expected single-stage Dockerfile, got: {from_lines}")
        self.assertNotIn(":latest", dockerfile)
        self.assertIn("@sha256:", dockerfile)
        self.assertIn("CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04.tar.xz", dockerfile)
        self.assertIn("sha256sum -c -", dockerfile)
        self.assertIn("USER roboarm", dockerfile)
        self.assertNotIn("compgen", dockerfile)
        self.assertIn("install_wheelhouse.sh", dockerfile)
        self.assertIn("requirements-coppelia.txt", dockerfile)
        self.assertNotIn("requirements-pybullet.txt", dockerfile)
        self.assertIn("EXPOSE 23000", dockerfile)

    def test_dockerignore_excludes_secrets_and_artifacts(self) -> None:
        dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("**/.env", dockerignore)
        self.assertIn("**/.env.*", dockerignore)
        self.assertIn("!.env.example", dockerignore)
        self.assertIn("**/__pycache__", dockerignore)
        self.assertIn("**/*.pt", dockerignore)
        self.assertIn("artifacts", dockerignore)
        self.assertIn("src/backend/benchmarks/upstream", dockerignore)

    def test_docker_compose_lives_in_docker_dir_and_targets_docker_dockerfile(self) -> None:
        compose_path = REPO_ROOT / "docker" / "docker-compose.yml"
        self.assertTrue(compose_path.is_file())
        self.assertFalse((REPO_ROOT / "docker-compose.yml").exists())
        compose = compose_path.read_text(encoding="utf-8")
        self.assertIn("context: ..", compose)
        self.assertIn("dockerfile: docker/coppelia.Dockerfile", compose)
        self.assertIn("dockerfile: docker/backend.Dockerfile", compose)
        self.assertNotIn(":latest", compose)
        self.assertIn("@sha256:", compose)
        self.assertIn("../artifacts:/app/artifacts", compose)
        self.assertIn('"127.0.0.1:23000:23000"', compose)
        self.assertNotIn('"23000:23000"', compose)
        dockerfile = (REPO_ROOT / "docker" / "coppelia.Dockerfile").read_text(encoding="utf-8")
        self.assertIn("7449f483f7974a664b036da524e2e45aee0753f30b08580533cc482c0d3129c8", dockerfile)
        self.assertIn("7449f483f7974a664b036da524e2e45aee0753f30b08580533cc482c0d3129c8", compose)

    def test_entrypoint_syntax_is_valid(self) -> None:
        entrypoint = REPO_ROOT / "docker" / "entrypoint.sh"
        self.assertTrue(entrypoint.is_file())
        subprocess.run(["bash", "-n", str(entrypoint)], check=True)


if __name__ == "__main__":
    unittest.main()
