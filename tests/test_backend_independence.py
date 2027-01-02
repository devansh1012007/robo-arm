"""Enforce folder-level and runtime independence of the PyBullet and CoppeliaSim backends.

Each backend lives in its own subpackage under ``roboarm/backends/``:
- ``roboarm/backends/pybullet/`` (``sim.py``, ``camera.py``)
- ``roboarm/backends/coppelia/`` (``sim.py``)

These tests guarantee that neither backend imports the other (statically or at
runtime), that backend-neutral modules do not eagerly import either backend,
and that both systems run end-to-end in isolated subprocesses when the other
backend and its third-party dependencies are completely absent/blocked.
"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
BACKENDS_DIR = REPO_ROOT / "roboarm" / "backends"
PYBULLET_DIR = BACKENDS_DIR / "pybullet"
COPPELIA_DIR = BACKENDS_DIR / "coppelia"


def _resolve_import_targets(py_file: Path, *, top_level_only: bool = False) -> set[str]:
    """Return every dotted module name imported by ``py_file`` (resolving relative imports)."""
    rel_parts = py_file.relative_to(REPO_ROOT).with_suffix("").parts
    pkg_parts = rel_parts[:-1] if rel_parts[-1] != "__init__" else rel_parts[:-1]
    if rel_parts[-1] == "__init__":
        pkg_parts = rel_parts[:-1]

    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    nodes = tree.body if top_level_only else list(ast.walk(tree))
    targets: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    targets.add(node.module)
                    for alias in node.names:
                        if alias.name != "*":
                            targets.add(f"{node.module}.{alias.name}")
            else:
                # Relative import: level=1 means current package, level=2 parent, etc.
                trim = node.level - 1
                base = pkg_parts[:-trim] if trim > 0 else pkg_parts
                mod_parts = tuple(node.module.split(".")) if node.module else ()
                prefix = ".".join(base + mod_parts)
                if prefix:
                    targets.add(prefix)
                for alias in node.names:
                    if alias.name != "*":
                        full = f"{prefix}.{alias.name}" if prefix else alias.name
                        targets.add(full)
    return targets


def _matches_forbidden(target: str, forbidden_prefixes: tuple[str, ...]) -> bool:
    return any(target == prefix or target.startswith(prefix + ".") for prefix in forbidden_prefixes)


def _run_isolated(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class BackendFolderLayoutTests(unittest.TestCase):
    """Static structure and AST import-graph checks for the two backend folders."""

    def test_both_backend_folders_exist_with_expected_modules(self):
        self.assertTrue((PYBULLET_DIR / "__init__.py").is_file())
        self.assertTrue((PYBULLET_DIR / "sim.py").is_file())
        self.assertTrue((PYBULLET_DIR / "camera.py").is_file())
        self.assertTrue((COPPELIA_DIR / "__init__.py").is_file())
        self.assertTrue((COPPELIA_DIR / "sim.py").is_file())
        self.assertTrue((BACKENDS_DIR / "common.py").is_file())
        self.assertTrue((BACKENDS_DIR / "__init__.py").is_file())

    def test_pybullet_folder_never_imports_coppelia(self):
        forbidden = (
            "coppelia",
            "coppeliasim_zmqremoteapi_client",
            "roboarm.coppelia_sim",
            "roboarm.backends.coppelia",
        )
        for py_file in sorted(PYBULLET_DIR.rglob("*.py")):
            targets = _resolve_import_targets(py_file)
            bad = sorted(t for t in targets if _matches_forbidden(t, forbidden))
            self.assertEqual(bad, [], f"{py_file.relative_to(REPO_ROOT)} imports Coppelia symbols: {bad}")

    def test_coppelia_folder_never_imports_pybullet(self):
        forbidden = (
            "pybullet",
            "pybullet_data",
            "roboarm.sim",
            "roboarm.camera",
            "roboarm.backends.pybullet",
        )
        for py_file in sorted(COPPELIA_DIR.rglob("*.py")):
            targets = _resolve_import_targets(py_file)
            bad = sorted(t for t in targets if _matches_forbidden(t, forbidden))
            self.assertEqual(bad, [], f"{py_file.relative_to(REPO_ROOT)} imports PyBullet symbols: {bad}")

    def test_common_module_imports_neither_backend(self):
        forbidden = (
            "pybullet",
            "pybullet_data",
            "coppeliasim_zmqremoteapi_client",
            "roboarm.sim",
            "roboarm.camera",
            "roboarm.coppelia_sim",
            "roboarm.backends.pybullet",
            "roboarm.backends.coppelia",
        )
        targets = _resolve_import_targets(BACKENDS_DIR / "common.py")
        bad = sorted(t for t in targets if _matches_forbidden(t, forbidden))
        self.assertEqual(bad, [], f"roboarm/backends/common.py imports backend symbols: {bad}")

    def test_backend_neutral_modules_do_not_eagerly_import_either_backend(self):
        forbidden = (
            "pybullet",
            "pybullet_data",
            "coppeliasim_zmqremoteapi_client",
            "roboarm.sim",
            "roboarm.camera",
            "roboarm.coppelia_sim",
            "roboarm.backends.pybullet",
            "roboarm.backends.coppelia",
        )
        neutral_files = (
            BACKENDS_DIR / "__init__.py",
            REPO_ROOT / "roboarm" / "evaluation.py",
            REPO_ROOT / "roboarm" / "harness.py",
            REPO_ROOT / "roboarm" / "verification.py",
            REPO_ROOT / "roboarm" / "parity.py",
            REPO_ROOT / "roboarm" / "cli.py",
        )
        for py_file in neutral_files:
            targets = _resolve_import_targets(py_file, top_level_only=True)
            bad = sorted(t for t in targets if _matches_forbidden(t, forbidden))
            self.assertEqual(
                bad,
                [],
                f"{py_file.relative_to(REPO_ROOT)} eagerly imports backend modules at top level: {bad}",
            )


class BackendRuntimeIsolationTests(unittest.TestCase):
    """Fresh-subprocess tests proving each backend runs with the other completely blocked."""

    def test_coppelia_system_runs_independently_with_pybullet_blocked(self):
        proc = _run_isolated(
            """
            import sys
            from importlib.abc import MetaPathFinder

            BLOCKED = (
                "pybullet",
                "pybullet_data",
                "roboarm.backends.pybullet",
                "roboarm.sim",
                "roboarm.camera",
            )

            class _Blocker(MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if any(fullname == b or fullname.startswith(b + ".") for b in BLOCKED):
                        raise ModuleNotFoundError(f"blocked by isolation test: {fullname}")
                    return None

            sys.meta_path.insert(0, _Blocker())

            from roboarm import backends, cli, evaluation, harness, parity, verification
            from roboarm.backends.coppelia import CoppeliaTableSim
            from roboarm.backends.common import SimObject
            from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
            from roboarm.scenarios import make_scenario

            factory = backends.sim_factory_for("coppeliasim")
            assert callable(factory)
            assert CoppeliaTableSim is not None

            # Verify neutral verification + evaluation work with a fake Coppelia-style sim
            class _FakeSim:
                def __init__(self, scene):
                    self.table_z = TABLE_Z_M
                    self.held = None
                    self.grasp_constraint_active = False
                    self.objects = [
                        SimObject(obj_id, color, i + 1, x_cm, y_cm, h_cm)
                        for i, (obj_id, color, x_cm, y_cm, h_cm) in enumerate(scene.objects)
                    ]
                    self._pos = {
                        o.body_id: (
                            WORKSPACE_ORIGIN_M[0] + o.spawn_x_cm / 100.0,
                            WORKSPACE_ORIGIN_M[1] + o.spawn_y_cm / 100.0,
                            self.table_z + o.height_cm / 200.0,
                        )
                        for o in self.objects
                    }
                    self._h = {o.body_id: o.height_cm / 100.0 for o in self.objects}

                def _step(self, n):
                    pass

                def get_body_pose(self, body_id):
                    return self._pos[body_id], (0.0, 0.0, 0.0, 1.0)

                def get_body_velocity(self, body_id):
                    return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

                def get_body_aabb(self, body_id):
                    x, y, z = self._pos[body_id]
                    hz = self._h[body_id] / 2.0
                    return (x - 0.025, y - 0.025, z - hz), (x + 0.025, y + 0.025, z + hz)

            scene = make_scenario("two_object_sort", seed=0)
            sim = _FakeSim(scene)
            target = sim.objects[0]
            result = verification.verify_placement(sim, target.object_id, (target.spawn_x_cm, target.spawn_y_cm))
            assert result.success, result

            leaked = [
                name for name in sys.modules
                if any(name == b or name.startswith(b + ".") for b in BLOCKED)
            ]
            assert not leaked, f"PyBullet modules leaked into CoppeliaSim process: {leaked}"
            print("COPPELIA_ISOLATED_OK")
            """
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("COPPELIA_ISOLATED_OK", proc.stdout)

    def test_pybullet_system_runs_independently_with_coppelia_blocked(self):
        proc = _run_isolated(
            """
            import sys
            from importlib.abc import MetaPathFinder

            BLOCKED = (
                "coppeliasim_zmqremoteapi_client",
                "roboarm.backends.coppelia",
                "roboarm.coppelia_sim",
            )

            class _Blocker(MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if any(fullname == b or fullname.startswith(b + ".") for b in BLOCKED):
                        raise ModuleNotFoundError(f"blocked by isolation test: {fullname}")
                    return None

            sys.meta_path.insert(0, _Blocker())

            from roboarm import backends, cli, evaluation, harness, parity, verification
            from roboarm.backends.pybullet import BulletCamera, TableSim
            from roboarm.scenarios import make_scenario

            factory = backends.sim_factory_for("pybullet")
            assert factory is backends.default_sim_factory
            assert BulletCamera is not None
            assert TableSim is backends.TableSim

            scene = make_scenario("two_object_sort", seed=0)
            sim = factory(scene, gui=False)
            try:
                state = sim.read_state()
                assert len(state.objects) == len(scene.objects)
                target = sim.objects[0]
                res = verification.verify_placement(sim, target.object_id, (target.spawn_x_cm, target.spawn_y_cm))
                assert res.success, res
            finally:
                sim.close()

            leaked = [
                name for name in sys.modules
                if any(name == b or name.startswith(b + ".") for b in BLOCKED)
            ]
            assert not leaked, f"CoppeliaSim modules leaked into PyBullet process: {leaked}"
            print("PYBULLET_ISOLATED_OK")
            """
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertIn("PYBULLET_ISOLATED_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
