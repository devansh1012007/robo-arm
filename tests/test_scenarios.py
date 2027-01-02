"""Property tests for scenario jitter validity (clamp + whole-scene resample)."""
import math
import unittest
from unittest.mock import patch

from roboarm import scenarios
from roboarm.constants import CUBE_SIDE_CM
from roboarm.scenarios import Scenario, make_scenario, scenario_names

_CUBE_SIDE_CM = CUBE_SIDE_CM
_GOAL_XY_CM = (54.0, 8.0)
_EPS = 1e-9


def _aabb_sep_cm(ax, ay, bx, by):
    """Edge-to-edge gap of two axis-aligned 5x5 cm footprints (negative = penetration)."""
    dx = abs(ax - bx)
    dy = abs(ay - by)
    gx = max(dx - _CUBE_SIDE_CM, 0.0)
    gy = max(dy - _CUBE_SIDE_CM, 0.0)
    if gx > 0 or gy > 0:
        return math.hypot(gx, gy)
    return -min(_CUBE_SIDE_CM - dx, _CUBE_SIDE_CM - dy)


class ScenarioJitterTests(unittest.TestCase):
    def test_jittered_scenes_are_valid_deterministic_and_stable(self):
        for name in scenario_names():
            base = make_scenario(name, seed=0, variation_cm=0)
            required_sep = {
                (i, j): min(
                    0.5,
                    _aabb_sep_cm(
                        base.objects[i][2], base.objects[i][3],
                        base.objects[j][2], base.objects[j][3],
                    ),
                )
                for i in range(len(base.objects))
                for j in range(i + 1, len(base.objects))
            }
            for variation_cm in (0, 0.1, 1, 2, 3, 6):
                for seed in range(200):
                    with self.subTest(scenario=name, seed=seed, variation_cm=variation_cm):
                        scene = make_scenario(name, seed=seed, variation_cm=variation_cm)
                        self.assertEqual(scene, make_scenario(name, seed=seed, variation_cm=variation_cm))
                        self.assertEqual(scene.name, base.name)
                        self.assertEqual(scene.target_id, base.target_id)
                        self.assertEqual(scene.goal_xy_cm, _GOAL_XY_CM)
                        self.assertEqual(
                            [(obj[0], obj[1], obj[4]) for obj in scene.objects],
                            [(obj[0], obj[1], obj[4]) for obj in base.objects],
                        )
                        for obj in scene.objects:
                            self.assertGreaterEqual(obj[2], 7.0)
                            self.assertLessEqual(obj[2], 53.0)
                            self.assertGreaterEqual(obj[3], 7.0)
                            self.assertLessEqual(obj[3], 53.0)
                            self.assertGreaterEqual(
                                _aabb_sep_cm(obj[2], obj[3], *_GOAL_XY_CM), 1.0 - _EPS
                            )
                            self.assertGreater(
                                math.hypot(obj[2] - _GOAL_XY_CM[0], obj[3] - _GOAL_XY_CM[1]), 5.0
                            )
                        for (i, j), required in required_sep.items():
                            sep = _aabb_sep_cm(
                                scene.objects[i][2], scene.objects[i][3],
                                scene.objects[j][2], scene.objects[j][3],
                            )
                            self.assertGreaterEqual(sep, required - _EPS)
                            self.assertGreaterEqual(sep, -_EPS)

    def test_variation_zero_golden_scenes_are_frozen(self):
        self.assertEqual(
            make_scenario("two_object_sort", seed=0, variation_cm=0),
            Scenario(
                "two_object_sort",
                (("blue-cube", "blue", 28, 18, 5), ("red-cube", "red", 46, 43, 7)),
                "blue-cube",
                (54.0, 8.0),
            ),
        )
        self.assertEqual(
            make_scenario("edge_to_edge", seed=0, variation_cm=0),
            Scenario(
                "edge_to_edge",
                (
                    ("yellow-cube", "yellow", 9, 10, 4),
                    ("blue-cube", "blue", 51, 14, 7),
                    ("red-cube", "red", 12, 49, 6),
                    ("green-cube", "green", 49, 48, 9),
                ),
                "yellow-cube",
                (54.0, 8.0),
            ),
        )

    def test_cube_side_single_source_value_is_pinned(self):
        # #130: sims and spawn-validity share constants.CUBE_SIDE_CM; pinning
        # the value here means changing the footprint is a deliberate edit
        # that fails loudly instead of silently following the constant.
        self.assertEqual(CUBE_SIDE_CM, 5.0)

    def test_variation_positive_golden_scene_is_frozen(self):
        # #130: a currently-valid var>0 scene (first attempt accepted, clamp
        # inactive -- bit-identical to the pre-#120 single-pass algorithm,
        # verified by reconstructing that algorithm) stays frozen, so an
        # RNG-stream refactor churning valid scenes fails here.
        self.assertEqual(
            make_scenario("two_object_sort", seed=0, variation_cm=2),
            Scenario(
                "two_object_sort",
                (("blue-cube", "blue", 29.126, 19.583, 5), ("red-cube", "red", 47.825, 43.081, 7)),
                "blue-cube",
                (54.0, 8.0),
            ),
        )

    def test_shrink_ladder_descent_is_frozen(self):
        # #130: dense_cluster seed 2223 var 6 exhausts all 32 attempts at
        # scale 6 and is accepted at attempt 2 of scale 3 (replicated
        # externally). Freezing the descended scene pins the ladder: its
        # RNG draws differ if the scale-6 attempts are skipped or reordered.
        self.assertEqual(
            make_scenario("dense_cluster", seed=2223, variation_cm=6),
            Scenario(
                "dense_cluster",
                (
                    ("red-cube", "red", 27.401, 22.976, 5),
                    ("green-cube", "green", 33.305, 25.997, 8),
                    ("blue-cube", "blue", 26.657, 30.046, 3),
                    ("yellow-cube", "yellow", 35.811, 35.074, 10),
                ),
                "red-cube",
                (54.0, 8.0),
            ),
        )

    def test_audit_regression_cases(self):
        occluded = make_scenario("occluded_pair", seed=11, variation_cm=6)
        blue, yellow = occluded.objects[0], occluded.objects[1]
        self.assertGreaterEqual(_aabb_sep_cm(blue[2], blue[3], yellow[2], yellow[3]), -_EPS)

        edge = make_scenario("edge_to_edge", seed=3, variation_cm=6)
        blue = next(obj for obj in edge.objects if obj[0] == "blue-cube")
        self.assertGreaterEqual(_aabb_sep_cm(blue[2], blue[3], *_GOAL_XY_CM), 1.0 - _EPS)
        self.assertGreater(math.hypot(blue[2] - _GOAL_XY_CM[0], blue[3] - _GOAL_XY_CM[1]), 6.0)

        base = make_scenario("dense_cluster", seed=0, variation_cm=0)
        required_sep = {
            (i, j): min(
                0.5,
                _aabb_sep_cm(
                    base.objects[i][2], base.objects[i][3],
                    base.objects[j][2], base.objects[j][3],
                ),
            )
            for i in range(len(base.objects))
            for j in range(i + 1, len(base.objects))
        }
        for seed in range(300):
            with self.subTest(seed=seed):
                scene = make_scenario("dense_cluster", seed=seed, variation_cm=6)
                for (i, j), required in required_sep.items():
                    self.assertGreaterEqual(
                        _aabb_sep_cm(
                            scene.objects[i][2], scene.objects[i][3],
                            scene.objects[j][2], scene.objects[j][3],
                        ),
                        required - _EPS,
                    )

    def test_variation_bounds_and_unknown_scenario_raise(self):
        for variation_cm in (-0.1, 6.1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(variation_cm=variation_cm):
                with self.assertRaises(ValueError):
                    make_scenario("two_object_sort", seed=0, variation_cm=variation_cm)
        with self.assertRaises(ValueError):
            make_scenario("no_such_scenario", seed=0, variation_cm=0)

    def test_attempt_exhaustion_falls_back_to_base_layout(self):
        bases = {name: make_scenario(name, seed=0, variation_cm=0) for name in scenario_names()}
        with patch.object(scenarios, "_MAX_ATTEMPTS_PER_SCALE", 0):
            for name, base in bases.items():
                with self.subTest(scenario=name):
                    self.assertEqual(make_scenario(name, seed=7, variation_cm=6), base)


if __name__ == "__main__":
    unittest.main()
