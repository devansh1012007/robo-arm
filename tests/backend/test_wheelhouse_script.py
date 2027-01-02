"""Tests for scripts/install_wheelhouse.sh."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "install_wheelhouse.sh"


class WheelhouseScriptTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT), *args],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_bash_syntax_is_valid(self):
        proc = subprocess.run(
            ["bash", "-n", str(SCRIPT)],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_help_prints_usage(self):
        proc = self._run("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Usage: scripts/install_wheelhouse.sh", proc.stdout)
        self.assertIn("coppelia", proc.stdout)
        self.assertIn("pybullet", proc.stdout)
        self.assertIn("perception", proc.stdout)
        self.assertIn("--include-optional", proc.stdout)

    def test_dry_run_build_and_install_all_backends(self):
        expected = {
            "pybullet": ["requirements-pybullet.txt"],
            "coppelia": ["requirements-coppelia.txt"],
            "common": ["requirements-common.txt"],
            "perception": ["requirements-perception.txt"],
            "all": [
                "requirements-pybullet.txt",
                "requirements-coppelia.txt",
                "requirements-perception.txt",
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for backend, reqs in expected.items():
                with self.subTest(mode="build", backend=backend):
                    proc = self._run(
                        "--mode", "build",
                        "--backend", backend,
                        "--wheelhouse", tmp,
                        "--python", "python3",
                        "--dry-run",
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertIn("pip wheel", proc.stdout)
                    self.assertIn(f"--wheel-dir={tmp}", proc.stdout)
                    for req in reqs:
                        self.assertIn(req, proc.stdout)
                    if backend == "coppelia":
                        self.assertNotIn("requirements-pybullet.txt", proc.stdout)

                with self.subTest(mode="install", backend=backend):
                    proc = self._run(
                        "--mode", "install",
                        "--backend", backend,
                        "--wheelhouse", tmp,
                        "--python", "python3",
                        "--dry-run",
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    self.assertIn("pip install --no-index --find-links=", proc.stdout)
                    self.assertIn("--no-cache-dir", proc.stdout)
                    for req in reqs:
                        self.assertIn(req, proc.stdout)

    def test_include_optional_adds_perception_without_pybullet(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run(
                "--mode", "build",
                "--backend", "coppelia",
                "--include-optional",
                "--wheelhouse", tmp,
                "--python", "python3",
                "--dry-run",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("requirements-coppelia.txt", proc.stdout)
            self.assertIn("requirements-perception.txt", proc.stdout)
            self.assertNotIn("requirements-pybullet.txt", proc.stdout)

    def test_invalid_arguments_fail_cleanly(self):
        self.assertNotEqual(self._run("--mode", "bogus").returncode, 0)
        self.assertNotEqual(self._run("--backend", "bogus").returncode, 0)
        self.assertNotEqual(self._run("--unknown-flag").returncode, 0)

    def test_install_rejects_missing_or_empty_wheelhouse(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist"
            proc_missing = self._run("--mode", "install", "--wheelhouse", str(missing))
            self.assertNotEqual(proc_missing.returncode, 0)
            self.assertIn("not found", proc_missing.stderr)

            empty = Path(tmp) / "empty"
            empty.mkdir()
            proc_empty = self._run("--mode", "install", "--wheelhouse", str(empty))
            self.assertNotEqual(proc_empty.returncode, 0)
            self.assertIn("no .whl files", proc_empty.stderr)


if __name__ == "__main__":
    unittest.main()
