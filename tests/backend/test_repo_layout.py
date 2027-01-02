"""Repo-layout guard for the Unbound hackathon checks (rules.md.pdf).

Pins the parts of the required folder structure that this repo can
satisfy on its own: code lives under src/, tests under tests/, exactly
one compose file and the Dockerfile(s) under docker/, and README carries
exactly one Docker run command. The slides link in ppt/ppt.md is an
owner-supplied asset (its anyone-with-the-link sharing is tracked in
docs/TODO.md) and the demo link in demo/demo.md is still pending there,
so this guard only pins that both files exist and are not empty.
"""
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]

# Directories the layout walk must never treat as repo code: VCS/CI
# metadata, virtualenvs and caches, runtime output, and the git-ignored
# third-party benchmark checkouts.
_IGNORED_DIR_NAMES = frozenset({
    ".git", ".github", ".venv", "venv", "__pycache__",
    "node_modules", "dist", "build", "artifacts", "upstream",
})
_CODE_SUFFIXES = frozenset({".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".java", ".rb", ".html"})


def _code_files_outside_allowed_roots() -> list[str]:
    offenders = []
    for path in sorted(REPOSITORY.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _CODE_SUFFIXES:
            continue
        relative = path.relative_to(REPOSITORY)
        if any(part in _IGNORED_DIR_NAMES or part.startswith(".") for part in relative.parts[:-1]):
            continue
        if relative.parts[0] in ("src", "tests"):
            continue
        offenders.append(relative.as_posix())
    return offenders


class RepoLayoutTests(unittest.TestCase):
    def test_code_lives_under_src_and_tests(self):
        self.assertTrue((REPOSITORY / "src" / "backend" / "roboarm").is_dir())
        self.assertTrue((REPOSITORY / "src" / "backend" / "benchmarks").is_dir())
        self.assertEqual(_code_files_outside_allowed_roots(), [])

    def test_tests_mirror_the_backend_service(self):
        backend_tests = sorted((REPOSITORY / "tests" / "backend").glob("test_*.py"))
        self.assertTrue(backend_tests)
        self.assertTrue(all(path.stat().st_size > 0 for path in backend_tests))

    def test_docker_has_exactly_one_nonempty_compose_file(self):
        compose = sorted(
            path for path in (REPOSITORY / "docker").iterdir()
            if path.name in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")
        )
        self.assertEqual([path.name for path in compose], ["docker-compose.yml"])
        self.assertGreater(compose[0].stat().st_size, 0)
        dockerfiles = sorted((REPOSITORY / "docker").glob("*.Dockerfile"))
        self.assertTrue(dockerfiles)
        self.assertTrue(all(path.stat().st_size > 0 for path in dockerfiles))

    def test_readme_carries_exactly_one_docker_run_command(self):
        readme = (REPOSITORY / "README.md").read_text(encoding="utf-8")
        self.assertEqual(
            readme.count("docker compose -f docker/docker-compose.yml up --build"), 1)
        self.assertNotIn("cd docker", readme)

    def test_slides_and_demo_placeholders_exist(self):
        for relative in ("ppt/ppt.md", "demo/demo.md"):
            path = REPOSITORY / relative
            self.assertTrue(path.is_file(), relative)
            self.assertGreater(path.stat().st_size, 0, relative)


if __name__ == "__main__":
    unittest.main()
