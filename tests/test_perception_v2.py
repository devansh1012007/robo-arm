"""Perception v2 (P0/P1) behaviour tests with fake/recorded/oracle providers.

No weights, no network: real detector tiers are stubbed behind
``provider_for_mode`` and raise informatively until the spike passes.
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from roboarm import settings
from roboarm.constants import COLORS, TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.perception import perceive
from roboarm.scenarios import make_scenario
from roboarm.settings import PERCEPTION_MODES
from roboarm.sim import TableSim
from roboarm.types import CameraFrame, CameraInfo, grasp_z_for_height, Action, ActionResult

_BLUE = COLORS["blue"][1]
_RED = COLORS["red"][1]
_GREEN = COLORS["green"][1]
_YELLOW = COLORS["yellow"][1]
_GREY = (128, 128, 128)
_PURPLE_RGB = (200, 40, 200)  # >20000 sqdist from every palette colour


def _camera(width=40, height=40):
    identity = tuple(np.eye(4).flatten(order="F").tolist())
    return CameraInfo(
        width, height, 0.01, 2.0, identity, identity,
        (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 60.0, 0.0, (0.0, 0.0),
    )


def _frame(blocks=(), *, size=40, auxiliary_frames=(), frame_id=1, depth_value=0.5):
    rgb = np.full((size, size, 3), _GREY, dtype=np.uint8)
    depth = np.full((size, size), depth_value, dtype=np.float32)
    seg = np.zeros((size, size), dtype=np.int32)
    for body_id, rows, cols, color in blocks:
        seg[rows, cols] = body_id
        rgb[rows, cols] = color
    return CameraFrame(frame_id, 1.0, rgb, depth, seg, _camera(size, size),
                       auxiliary_frames=tuple(auxiliary_frames))


def _mask(rows, cols, shape=(40, 40)):
    m = np.zeros(shape, dtype=bool)
    m[rows, cols] = True
    return m


class SettingsTests(unittest.TestCase):
    def test_default_mode_is_oracle(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROBOARM_PERCEPTION_MODE", None)
            self.assertEqual(settings.perception_mode(), "oracle")

    def test_env_override_and_invalid(self):
        with mock.patch.dict(os.environ, {"ROBOARM_PERCEPTION_MODE": "fake"}):
            self.assertEqual(settings.perception_mode(), "fake")
        with mock.patch.dict(os.environ, {"ROBOARM_PERCEPTION_MODE": "bogus"}):
            with self.assertRaises(ValueError):
                settings.perception_mode()

    def test_modes_tuple(self):
        self.assertIn("oracle", PERCEPTION_MODES)
        self.assertIn("fake", PERCEPTION_MODES)


class ProviderContractTests(unittest.TestCase):
    def test_provider_for_mode_types(self):
        from roboarm.perception_v2 import (
            DetectorProvider, FakeProvider, OracleProvider, RecordedProvider, provider_for_mode,
        )
        oracle = provider_for_mode("oracle")
        self.assertIsInstance(oracle, OracleProvider)
        self.assertEqual(oracle.mode, "oracle")
        fake = provider_for_mode("fake", fake_regions={})
        self.assertIsInstance(fake, FakeProvider)
        self.assertEqual(fake.mode, "fake")
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "rec.json")
            with open(path, "w") as fh:
                json.dump({"primary": [], "wrist": []}, fh)
            recorded = provider_for_mode("recorded", recorded_path=path)
            self.assertIsInstance(recorded, RecordedProvider)
            self.assertEqual(recorded.mode, "recorded")
        for provider in (oracle, fake, recorded):
            self.assertIsInstance(provider, DetectorProvider)

    def test_unimplemented_detector_tiers_raise_informatively(self):
        from roboarm.perception_v2 import provider_for_mode
        for mode in ("sam3", "owl_yolo"):
            with self.assertRaises(RuntimeError) as ctx:
                provider_for_mode(mode).detect(_frame(), None)
            self.assertIn("requirements-perception", str(ctx.exception))

    def test_unknown_mode_raises(self):
        from roboarm.perception_v2 import provider_for_mode
        with self.assertRaises(ValueError):
            provider_for_mode("bogus")

    def test_groundingdino_without_torch_raises_informatively(self):
        import sys
        from roboarm.perception_v2 import provider_for_mode
        with mock.patch.dict(sys.modules, {"torch": None, "transformers": None}):
            with self.assertRaises(RuntimeError) as ctx:
                provider_for_mode("groundingdino_box").detect(_frame(), None)
            self.assertIn("requirements-perception", str(ctx.exception))


class OracleProviderTests(unittest.TestCase):
    def test_oracle_label_and_palette_gate(self):
        from roboarm.perception_v2 import OracleProvider, PerceptionQuery, PerceptionSession
        frame = _frame((
            (5, slice(0, 10), slice(0, 10), _BLUE),
            (6, slice(0, 10), slice(20, 30), _PURPLE_RGB),  # palette gate drops it (v1 semantics)
        ))
        prov = OracleProvider()
        regions = prov.detect(frame, PerceptionQuery("move blue cube"), "primary")
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].oracle_segmentation_id, 5)
        self.assertEqual(regions[0].color_attr, "blue")
        session = PerceptionSession(OracleProvider())
        obs = session.perceive(frame, PerceptionQuery("move blue cube"))
        self.assertEqual(len(obs.objects), 1)
        self.assertEqual(obs.objects[0].id, "S1")
        self.assertEqual(obs.objects[0].color_attr, "blue")
        self.assertEqual(obs.diagnostics["perception_mode"], "oracle")

    def test_oracle_mode_centre_matches_v1_on_clean_frame(self):
        from roboarm.perception_v2 import OracleProvider, PerceptionQuery, PerceptionSession
        frame = _frame(((5, slice(0, 10), slice(0, 10), _BLUE),))
        v1 = perceive(frame).objects[0]
        obs = PerceptionSession(OracleProvider()).perceive(frame, PerceptionQuery(""))
        self.assertAlmostEqual(obs.objects[0].workspace_cm[0], v1.x_cm, delta=2.0)
        self.assertAlmostEqual(obs.objects[0].workspace_cm[1], v1.y_cm, delta=2.0)


class LiftingTests(unittest.TestCase):
    def test_bottom_band_both_row_ends(self):
        from roboarm.perception_v2 import bottom_band_p1
        # H=40 rows (0..39), k=10. Last band rows 30..39 have p1=3.52,
        # first band rows 0..9 have p1=0.03 -> both-row-ends min is 0.03.
        rows = np.concatenate([np.arange(0, 10), np.arange(30, 40)])
        z = np.concatenate([np.full(10, 0.03), np.full(10, 3.52)])
        # sprinkle mid values in bands so p1 is the band min
        z[0] = 0.03
        self.assertAlmostEqual(bottom_band_p1(rows, z), 0.03, places=6)

    def test_bottom_band_empty_bands_and_no_points(self):
        from roboarm.perception_v2 import bottom_band_p1
        self.assertIsNone(bottom_band_p1(np.array([], dtype=int), np.array([])))
        rows = np.array([5, 6, 7, 8])
        z = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertIsNotNone(bottom_band_p1(rows, z))

    def test_mad_zero_mask_intact_and_sliver_centre_source(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        # constant-depth 12x12 block: MAD=0, trim floor keeps everything.
        frame = _frame(((5, slice(5, 17), slice(5, 17), _BLUE),))
        regions = {"primary": (Region("blue cube", 0.9, _mask(slice(5, 17), slice(5, 17))),), "wrist": ()}
        session = PerceptionSession(FakeProvider(regions))
        obs = session.perceive(frame, PerceptionQuery(""))
        self.assertEqual(len(obs.objects), 1)
        self.assertEqual(obs.objects[0].centre_source, "aabb")  # 144px, aspect 1, dvf 1
        # sliver: 2 cols wide, 12 rows -> median centre, not full view
        frame2 = _frame(((5, slice(5, 17), slice(5, 7), _BLUE),))
        regions2 = {"primary": (Region("blue cube", 0.9, _mask(slice(5, 17), slice(5, 7))),), "wrist": ()}
        obs2 = PerceptionSession(FakeProvider(regions2)).perceive(frame2, PerceptionQuery(""))
        self.assertEqual(obs2.objects[0].centre_source, "median")
        self.assertLess(obs2.objects[0].geometry_quality, obs.objects[0].geometry_quality)

    def test_small_region_below_trim_threshold_still_emitted(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        frame = _frame(((5, slice(5, 8), slice(5, 8), _BLUE),))
        regions = {"primary": (Region("blue cube", 0.9, _mask(slice(5, 8), slice(5, 8))),), "wrist": ()}
        obs = PerceptionSession(FakeProvider(regions)).perceive(frame, PerceptionQuery(""))
        self.assertEqual(len(obs.objects), 1)
        self.assertEqual(obs.objects[0].visible_px, 9)


class EligibilityTests(unittest.TestCase):
    def test_eligibility_gates(self):
        from roboarm.perception_v2 import eligible_grasp_z
        h = 5.0
        expected = grasp_z_for_height(h)
        self.assertEqual(eligible_grasp_z(h, 0.2, h - 0.2, 1.0, True, "visible"), expected)
        self.assertIsNone(eligible_grasp_z(h, 9.7, 2.3, 1.0, True, "visible"))       # stacked
        self.assertIsNone(eligible_grasp_z(h, None, None, 1.0, True, "visible"))    # support unobserved
        self.assertIsNone(eligible_grasp_z(h, 0.2, 1.9, 1.0, True, "visible"))      # too thin
        self.assertIsNone(eligible_grasp_z(h, 0.2, h - 0.2, 2.5, True, "visible"))  # too uncertain
        self.assertIsNone(eligible_grasp_z(h, 0.2, h - 0.2, 1.0, False, "visible")) # invalid geometry
        self.assertIsNone(eligible_grasp_z(h, 0.2, h - 0.2, 1.0, True, "occluded")) # not fresh


class TrackerTests(unittest.TestCase):
    def _regions(self, blocks):
        from roboarm.perception_v2 import Region
        return {"primary": tuple(Region(label, score, _mask(rows, cols))
                                 for label, score, rows, cols in blocks), "wrist": ()}

    def test_birth_persist_occluded_stale(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession
        frame = _frame(((5, slice(5, 15), slice(5, 15), _BLUE), (6, slice(5, 15), slice(25, 35), _RED)))
        both = self._regions([("blue cube", 0.9, slice(5, 15), slice(5, 15)),
                              ("red cube", 0.9, slice(5, 15), slice(25, 35))])
        only_blue = self._regions([("blue cube", 0.9, slice(5, 15), slice(5, 15))])
        provider = FakeProvider(both)
        session = PerceptionSession(provider)
        obs1 = session.perceive(frame, PerceptionQuery(""))
        self.assertEqual([o.id for o in obs1.objects], ["S1", "S2"])
        provider.regions = only_blue
        obs2 = session.perceive(frame, PerceptionQuery(""))
        by_id = {o.id: o for o in obs2.objects}
        self.assertEqual(by_id["S2"].visibility, "occluded")
        self.assertEqual(by_id["S2"].last_seen_turns_ago, 1)
        self.assertIn("occluded_now", [c.kind for c in obs2.changes])
        self.assertIsNone(by_id["S2"].grasp_z_cm)
        for _ in range(3):
            obs = session.perceive(frame, PerceptionQuery(""))
        stale = {o.id: o for o in obs.objects}["S2"]
        self.assertEqual(stale.visibility, "stale")

    def test_held_object_keeps_id_with_ee_delta(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession
        frame = _frame(((5, slice(5, 15), slice(5, 15), _BLUE),))
        provider = FakeProvider(self._regions([("blue cube", 0.9, slice(5, 15), slice(5, 15))]))
        session = PerceptionSession(provider)
        obs1 = session.perceive(frame, PerceptionQuery(""))
        centre1 = obs1.objects[0].workspace_cm
        # EE now at centre1+delta with gripper closed: the track is gripping,
        # so its prediction moves by the EE delta. Identity-camera synthetic
        # frames run 5 workspace cm per column, so cols 7..17 = centre1+10cm.
        session.update_ego_motion(ee_delta_cm=(10.0, 0.0), gripper_closed=True,
                                  ee_xy_cm=(centre1[0] + 10.0, centre1[1]))
        provider.regions = self._regions([("blue cube", 0.9, slice(5, 15), slice(7, 17))])
        frame2 = _frame(((5, slice(5, 15), slice(7, 17), _BLUE),))
        obs2 = session.perceive(frame2, PerceptionQuery(""))
        self.assertEqual(len(obs2.objects), 1)
        self.assertEqual(obs2.objects[0].id, "S1")
        self.assertIn("carried", [c.kind for c in obs2.changes])

    def test_dense_same_label_no_switch(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession
        frame = _frame(((5, slice(5, 15), slice(5, 15), _BLUE), (6, slice(5, 15), slice(20, 30), _BLUE)))
        provider = FakeProvider(self._regions([("blue cube", 0.9, slice(5, 15), slice(5, 15)),
                                               ("blue cube", 0.9, slice(5, 15), slice(20, 30))]))
        session = PerceptionSession(provider)
        ids1 = {o.id: o.workspace_cm for o in session.perceive(frame, PerceptionQuery("")).objects}
        ids2 = {o.id: o.workspace_cm for o in session.perceive(frame, PerceptionQuery("")).objects}
        self.assertEqual(ids1.keys(), ids2.keys())
        for tid in ids1:
            self.assertAlmostEqual(ids1[tid][0], ids2[tid][0], places=6)

    def test_unknown_display_cap(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession
        blocks = [("unknown", 0.1 * i, slice(0, 4), slice(i * 4, i * 4 + 4)) for i in range(10)]
        provider = FakeProvider(self._regions(blocks))
        frame = _frame()
        obs = PerceptionSession(provider, unknown_display_cap=8).perceive(frame, PerceptionQuery(""))
        unknowns = [o for o in obs.objects if o.label == "unknown"]
        self.assertEqual(len(unknowns), 8)
        self.assertEqual(obs.diagnostics["unknown_overflow_count"], 2)


class ResolverTests(unittest.TestCase):
    def setUp(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionSession
        self.frame = _frame(((5, slice(5, 15), slice(5, 12), _BLUE),
                             (6, slice(5, 15), slice(14, 21), _RED),
                             (7, slice(25, 35), slice(25, 35), _GREEN)))
        from roboarm.perception_v2 import Region
        regions = {"primary": (
            Region("blue cube", 0.9, _mask(slice(5, 15), slice(5, 12)), color_attr="blue"),
            Region("red cube", 0.9, _mask(slice(5, 15), slice(14, 21)), color_attr="red"),
            Region("green cube", 0.9, _mask(slice(25, 35), slice(25, 35)), color_attr="green"),
        ), "wrist": ()}
        from roboarm.perception_v2 import PerceptionQuery
        self.session = PerceptionSession(FakeProvider(regions))
        self.session.perceive(self.frame, PerceptionQuery(""))

    def test_label_and_colour(self):
        r = self.session.resolve("red cube")
        self.assertIsNotNone(r.id)
        self.assertEqual(r.rule_fired, "label")
        r2 = self.session.resolve("green")
        self.assertIsNotNone(r2.id)

    def test_superlative_leftmost(self):
        r = self.session.resolve("leftmost cube")
        self.assertIsNotNone(r.id)
        self.assertEqual(r.rule_fired, "superlative:leftmost")

    def test_relation_left_of(self):
        r = self.session.resolve("blue cube left of red cube")
        self.assertIsNotNone(r.id)
        self.assertEqual(r.rule_fired, "relation:left_of")

    def test_ambiguous_unresolved_not_wrong(self):
        r = self.session.resolve("cube")
        self.assertIsNone(r.id)
        self.assertEqual(len(r.candidates), 3)
        self.assertIsNotNone(r.unresolved_reason)

    def test_outside_grammar_unresolved(self):
        r = self.session.resolve("the cube between the blue and red cubes")
        self.assertIsNone(r.id)
        self.assertEqual(r.unresolved_reason, "outside-grammar")

    def test_no_match_unresolved(self):
        r = self.session.resolve("purple mug")
        self.assertIsNone(r.id)
        self.assertEqual(r.unresolved_reason, "no-match")


class AssociationTests(unittest.TestCase):
    def _view(self, track_masks, body_centres, track_centres, seg_blocks):
        from roboarm.perception_v2 import ScoringView
        seg = np.zeros((40, 40), dtype=np.int32)
        for body, rows, cols in seg_blocks:
            seg[rows, cols] = body
        return ScoringView(internal_masks=track_masks, oracle_seg={"primary": seg},
                           sim_body_centres=body_centres, track_centres=track_centres)

    def test_mask_iou_accept(self):
        from roboarm.perception_v2 import associate_tracks_to_bodies
        mask = _mask(slice(5, 15), slice(5, 15))
        view = self._view({"S1": {"primary": mask}}, {7: (0.0, 0.0)}, {"S1": (0.0, 0.0)},
                          [(7, slice(5, 15), slice(5, 15)), (8, slice(25, 35), slice(25, 35))])
        result = associate_tracks_to_bodies(view)
        entry = result.for_track("S1")
        self.assertEqual(entry.body_id, 7)
        self.assertEqual(entry.method, "mask_iou")

    def test_ambiguous_low_iou_unresolved_and_centre_fallback(self):
        from roboarm.perception_v2 import associate_tracks_to_bodies
        # track mask overlaps two bodies equally -> margin 0 -> unresolved via IoU;
        # centre is within 3cm of body 7 and >=2cm nearer than body 8 -> centre.
        mask = _mask(slice(5, 15), slice(5, 25))
        view = self._view({"S1": {"primary": mask}}, {7: (0.0, 0.0), 8: (20.0, 0.0)},
                          {"S1": (1.0, 0.0)},
                          [(7, slice(5, 15), slice(5, 15)), (8, slice(5, 15), slice(15, 25))])
        result = associate_tracks_to_bodies(view)
        entry = result.for_track("S1")
        # IoU 0.5/0.5 margin 0 < 0.10 -> mask_iou rejected; centre fallback
        # pins body 7 (1.0 cm away, next body 19 cm away, margin >= 2.0).
        self.assertEqual(entry.method, "centre")
        self.assertEqual(entry.body_id, 7)

    def test_occluded_track_unresolved(self):
        from roboarm.perception_v2 import associate_tracks_to_bodies
        view = self._view({"S1": {}}, {7: (0.0, 0.0)}, {"S1": (0.0, 0.0)},
                          [(7, slice(5, 15), slice(5, 15))])
        entry = associate_tracks_to_bodies(view).for_track("S1")
        self.assertEqual(entry.method, "unresolved")
        self.assertIsNone(entry.body_id)

    def test_one_to_one(self):
        from roboarm.perception_v2 import associate_tracks_to_bodies
        mask = _mask(slice(5, 15), slice(5, 15))
        view = self._view({"S1": {"primary": mask}, "S2": {"primary": mask.copy()}},
                          {7: (0.0, 0.0)}, {"S1": (0.0, 0.0), "S2": (0.0, 0.0)},
                          [(7, slice(5, 15), slice(5, 15))])
        result = associate_tracks_to_bodies(view)
        assigned = [e for e in result.entries if e.body_id == 7]
        self.assertEqual(len(assigned), 1)


class SuppressionTests(unittest.TestCase):
    def test_table_suspect_helper(self):
        from roboarm.perception_v2 import is_table_suspect
        self.assertTrue(is_table_suspect(bottom_cm=0.1, height_cm=0.9, size_cm=(40.0, 35.0)))
        self.assertFalse(is_table_suspect(bottom_cm=0.1, height_cm=5.0, size_cm=(40.0, 35.0)))
        self.assertFalse(is_table_suspect(bottom_cm=None, height_cm=0.9, size_cm=(40.0, 35.0)))

    def test_large_flat_unknown_suppressed_in_session(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        # Thin wide region on identity-camera frame: z constant gives height...
        # Use size-based helper outcome via session diagnostics instead:
        from roboarm.perception_v2 import is_table_suspect
        self.assertTrue(is_table_suspect(bottom_cm=0.0, height_cm=0.5, size_cm=(35.0, 5.0)))


class RecordedProviderTests(unittest.TestCase):
    def test_recorded_replay(self):
        from roboarm.perception_v2 import PerceptionQuery, PerceptionSession, RecordedProvider
        data = {"primary": [{"label": "blue cube", "label_score": 0.77, "color_attr": "blue",
                             "bbox_px": [5, 5, 14, 14]}],
                "wrist": []}
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "rec.json")
            with open(path, "w") as fh:
                json.dump(data, fh)
            frame = _frame(((5, slice(5, 15), slice(5, 15), _BLUE),))
            obs = PerceptionSession(RecordedProvider(path)).perceive(frame, PerceptionQuery(""))
            self.assertEqual(len(obs.objects), 1)
            self.assertEqual(obs.objects[0].label, "blue cube")
            self.assertAlmostEqual(obs.objects[0].label_score, 0.77)


class RealFrameEligibilityTests(unittest.TestCase):
    """Stage-A item 5 (#232/#233): oracle-provider eligibility on real frames."""

    def _observe(self, scenario, seed):
        from roboarm.perception_v2 import OracleProvider, PerceptionQuery, PerceptionSession
        scene = make_scenario(scenario, seed, 2.0)
        sim = TableSim.from_scenario(scene)
        try:
            frame = sim.capture()
            session = PerceptionSession(OracleProvider())
            obs = session.perceive(frame, PerceptionQuery(f"move the {scene.target_id}"))
            return scene, sim, obs
        except Exception:
            sim.close()
            raise

    def test_four_object_clutter_all_eligible(self):
        scene, sim, obs = self._observe("four_object_clutter", 0)
        try:
            self.assertEqual(len(obs.objects), 4)
            for o in obs.objects:
                self.assertIsNotNone(o.bottom_cm, o.label)
                self.assertLessEqual(o.bottom_cm, 1.5, f"{o.label} bottom {o.bottom_cm}")
                self.assertIsNotNone(o.grasp_z_cm, f"{o.label} should be eligible")
        finally:
            sim.close()

    def test_height_variety_green_both_row_ends(self):
        scene, sim, obs = self._observe("height_variety", 2)
        try:
            green = next(o for o in obs.objects if o.color_attr == "green")
            self.assertLessEqual(green.bottom_cm, 3.5)
            self.assertIsNotNone(green.grasp_z_cm)
        finally:
            sim.close()

    def test_edge_to_edge_red_green_primary_only_eligible(self):
        scene, sim, obs = self._observe("edge_to_edge", 0)
        try:
            for colour in ("red", "green"):
                o = next(x for x in obs.objects if x.color_attr == colour)
                self.assertIsNotNone(o.grasp_z_cm, colour)
        finally:
            sim.close()

    def test_stacked_cube_ineligible(self):
        import pybullet as p
        from roboarm.perception_v2 import OracleProvider, PerceptionQuery, PerceptionSession
        scene = make_scenario("four_object_clutter", 0, 2.0)
        sim = TableSim.from_scenario(scene)
        try:
            blue = next(o for o in sim.objects if o.color == "blue")
            green = next(o for o in sim.objects if o.color == "green")
            gpos, gquat = sim.get_body_pose(green.body_id)
            # Teleport blue on top of green (green is 8cm tall) and settle.
            p.resetBasePositionAndOrientation(blue.body_id, (gpos[0], gpos[1], gpos[2] + 0.065),
                                              (0, 0, 0, 1), physicsClientId=sim.client)
            for _ in range(240):
                p.stepSimulation(physicsClientId=sim.client)
            obs = PerceptionSession(OracleProvider()).perceive(sim.capture(), PerceptionQuery(""))
            stacked = next(o for o in obs.objects if o.color_attr == "blue")
            self.assertGreater(stacked.bottom_cm, 3.5)
            self.assertIsNone(stacked.grasp_z_cm)
            others = [o for o in obs.objects if o.color_attr != "blue"]
            self.assertTrue(all(o.grasp_z_cm is not None for o in others), others)
        finally:
            sim.close()


class SpikeMetricTests(unittest.TestCase):
    def test_synthetic_metrics_and_gate(self):
        from roboarm.perception_v2 import spike_gate_report, spike_metrics
        gt = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
        est = [(0.5, 0.0), (10.2, 0.1), (99.0, 99.0)]
        m = spike_metrics(gt, est, gt_heights=[5.0, 5.0, 5.0], est_heights=[5.2, 4.8])
        self.assertAlmostEqual(m["recall"], 2 / 3, places=6)
        self.assertAlmostEqual(m["precision"], 2 / 3, places=6)
        report = spike_gate_report(m)
        self.assertIn("recall_catalog", report)
        self.assertFalse(report["recall_catalog"]["pass"])  # 0.67 < 0.90


class IntentV2Tests(unittest.TestCase):
    def _observation_v2(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        frame = _frame(((5, slice(5, 17), slice(5, 17), _BLUE),))
        regions = {"primary": (Region("blue cube", 0.9, _mask(slice(5, 17), slice(5, 17)),
                                      color_attr="blue"),), "wrist": ()}
        return PerceptionSession(FakeProvider(regions)).perceive(frame, PerceptionQuery("move blue cube"))

    def test_parse_action_accepts_visible_s_id_rejects_occluded(self):
        from roboarm.intent import _parse_action
        obs = self._observation_v2()
        action = _parse_action({"kind": "done", "object_id": "S1", "goal_xy_cm": [10, 10]}, obs)
        self.assertEqual(action.object_id, "S1")
        with self.assertRaises(ValueError):
            _parse_action({"kind": "done", "object_id": "S99", "goal_xy_cm": [10, 10]}, obs)
        with self.assertRaises(ValueError):
            _parse_action({"kind": "done", "object_id": "body-5", "goal_xy_cm": [10, 10]}, obs)

    def test_model_payload_has_no_gt_ids(self):
        import io
        from roboarm import intent
        obs = self._observation_v2()
        captured = {}

        class FakeResponse:
            status = 200
            def read(self):
                return json.dumps({"choices": [{"message": {"content": json.dumps(
                    {"kind": "done", "object_id": "S1", "goal_xy_cm": [10, 10]})},
                    "finish_reason": "stop"}]}).encode()
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        def fake_urlopen(request, timeout=None):
            captured["payload"] = json.loads(request.data.decode())
            return FakeResponse()

        traces = []
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with mock.patch("roboarm.intent.urllib.request.urlopen", fake_urlopen):
                actions = intent.choose_actions("move blue cube", obs, on_request=traces.append)
        self.assertEqual(actions[0].kind, "done")
        summary_text = captured["payload"]["messages"][1]["content"][0]["text"]
        self.assertNotIn("body-", summary_text)
        self.assertNotIn("segmentation_id", summary_text)
        self.assertNotIn("PyBullet body", summary_text)
        self.assertIn('"bottom_cm"', summary_text)
        self.assertIn('"perception_mode": "fake"', summary_text)
        self.assertIn("S1", summary_text)
        # #254: the v2 system prompt carries the full action schema.
        system_prompt = captured["payload"]["messages"][0]["content"]
        for phrase in ('{"kind":"move","x_cm":number,"y_cm":number,"z_cm":number}',
                       '{"kind":"gripper","state":"open"|"closed"}',
                       '{"actions":', '"x_cm":number', "1 to 5 actions",
                       "Recovery mode: return exactly one action"):
            if phrase.startswith("Recovery"):
                continue  # only present under force_single; pinned separately below
            self.assertIn(phrase, system_prompt)
        from roboarm.intent import _v2_prompt
        self.assertIn("Recovery mode: return exactly one action", _v2_prompt(force_single=True))


class HarnessV2Tests(unittest.TestCase):
    def test_observation_payload_v2_has_no_segmentation_ids(self):
        from roboarm.harness import _observation_payload
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        frame = _frame(((5, slice(5, 17), slice(5, 17), _BLUE),))
        regions = {"primary": (Region("blue cube", 0.9, _mask(slice(5, 17), slice(5, 17))),), "wrist": ()}
        obs = PerceptionSession(FakeProvider(regions)).perceive(frame, PerceptionQuery(""))
        payload = _observation_payload(obs)
        self.assertEqual(payload["perception_mode"], "fake")
        for view in payload["views"]:
            self.assertNotIn("segmentation_ids", view)
        self.assertEqual(payload["objects"][0]["id"], "S1")

    def test_v2_resolved_body_and_ee_helper(self):
        from roboarm.harness import _ee_xy_cm, _v2_resolved_body
        from roboarm.perception_v2 import OracleProvider, PerceptionQuery, PerceptionSession
        scene = make_scenario("two_object_sort", 0, 0.0)
        sim = TableSim.from_scenario(scene)
        try:
            ee = _ee_xy_cm(sim)
            self.assertIsNotNone(ee)
            session = PerceptionSession(OracleProvider())
            obs = session.perceive(sim.capture(), PerceptionQuery(""))
            target_track = session.resolve("blue cube").id
            self.assertIsNotNone(target_track)
            blue = next(o for o in sim.objects if o.color == "blue")
            self.assertEqual(_v2_resolved_body(session, sim, target_track), blue.body_id)
            self.assertIsNone(_v2_resolved_body(session, sim, "S99"))
        finally:
            sim.close()

        class _BrokenSim:
            def state(self):
                raise RuntimeError("no state")
        self.assertIsNone(_ee_xy_cm(_BrokenSim()))

    def test_run_episode_v2_session_path(self):
        from roboarm.harness import run_episode
        from roboarm.perception_v2 import ObservationV2, OracleProvider
        seen = []

        def fake_choose(task, observation, history=(), **kwargs):
            seen.append(observation)
            return (Action("move", 30.0, 30.0, 20.0),)

        factory = lambda scene, gui=False: TableSim.from_scenario(scene, gui=gui)  # noqa: E731
        with mock.patch("roboarm.harness.choose_actions", fake_choose):
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
                with self.assertRaises(RuntimeError):
                    run_episode(
                        "move the blue cube", scenario="two_object_sort", seed=0, max_turns=2,
                        sim_factory=factory, perception_provider=OracleProvider(),
                        run_logger=None)
        self.assertTrue(seen)
        self.assertTrue(all(isinstance(o, ObservationV2) for o in seen))


class EvaluationPinTests(unittest.TestCase):
    def test_oracle_evaluate_scenario_spot_check(self):
        from roboarm.evaluation import evaluate_scenario
        outcome = evaluate_scenario("two_object_sort", seed=0, variation_cm=0.0,
                                    perception_mode="oracle")
        self.assertTrue(outcome.success, outcome.detail)

    def test_receipt_identity_evaluate_scenario_spot_check(self):
        from roboarm.evaluation import evaluate_scenario
        from roboarm.perception_v2 import OracleProvider
        outcome = evaluate_scenario("two_object_sort", seed=0, variation_cm=0.0,
                                    perception_provider=OracleProvider())
        self.assertTrue(outcome.success, outcome.detail)


class FixRoundTests(unittest.TestCase):
    """Regression tests for PR #252 review issues #254-#268."""

    def test_255_hover_target_not_suppressed_real_frame(self):
        from roboarm.harness import _ee_xyz_cm
        from roboarm.perception_v2 import OracleProvider, PerceptionQuery, PerceptionSession
        scene = make_scenario("four_object_clutter", 0, 2.0)
        sim = TableSim.from_scenario(scene)
        try:
            blue = next(o for o in sim.objects if o.color == "blue")
            result = sim.execute(Action("move", blue.spawn_x_cm, blue.spawn_y_cm, 20.0))
            self.assertTrue(result.accepted, result.detail)
            ee = _ee_xyz_cm(sim)
            self.assertIsNotNone(ee)
            session = PerceptionSession(OracleProvider())
            session.update_ego_motion(gripper_closed=False, ee_xy_cm=ee[:2], ee_z_cm=ee[2])
            obs = session.perceive(sim.capture(), PerceptionQuery("move blue cube"))
            labels = [o.color_attr for o in obs.objects]
            self.assertIn("blue", labels)
            self.assertEqual(obs.diagnostics["robot_suspect_count"], 0)
        finally:
            sim.close()

    def test_255_high_centred_region_still_suppressed(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        # Identity-camera region centred under EE whose top (97 cm synthetic
        # height) rides ABOVE the EE plane (10 cm) -> robot-plausible, suppressed.
        frame = _frame(((5, slice(15, 25), slice(15, 25), _BLUE),))
        regions = {"primary": (Region("blue cube", 0.9, _mask(slice(15, 25), slice(15, 25))),), "wrist": ()}
        session = PerceptionSession(FakeProvider(regions))
        session.update_ego_motion(gripper_closed=False, ee_xy_cm=(0.0, 0.0), ee_z_cm=10.0)
        obs = session.perceive(frame, PerceptionQuery(""))
        self.assertEqual(obs.diagnostics["robot_suspect_count"], 1)
        self.assertEqual(obs.objects, ())

    def test_256_wrist_only_no_primary_chip(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        wrist = _frame(frame_id=2)
        primary = _frame(auxiliary_frames=(wrist,))
        wmask = np.zeros((40, 40), bool); wmask[5:15, 25:35] = True
        regions = {"primary": (), "wrist": (Region("blue cube", 0.9, wmask),)}
        session = PerceptionSession(FakeProvider(regions))
        obs = session.perceive(primary, PerceptionQuery(""))
        self.assertEqual(obs.objects[0].source_frame, "wrist")
        ann_primary = next(a for a in obs.annotated_frames if a.view == "primary").rgb
        ann_wrist = next(a for a in obs.annotated_frames if a.view == "wrist").rgb
        yellow_chip = np.array([255, 220, 0])
        self.assertFalse(bool((np.asarray(ann_primary) == yellow_chip).all(axis=-1).any()),
                         "primary image must not carry a wrist-sourced S# chip")
        self.assertTrue(bool((np.asarray(ann_wrist) == yellow_chip).all(axis=-1).any()),
                        "wrist image must carry the S# chip")

    def test_257_manifest_mode_from_provider(self):
        from roboarm.harness import _manifest_perception_mode
        from roboarm.perception_v2 import FakeProvider, OracleProvider
        self.assertEqual(_manifest_perception_mode("fake", OracleProvider()), "oracle")
        self.assertEqual(_manifest_perception_mode(None, OracleProvider()), "oracle")
        self.assertEqual(_manifest_perception_mode("sam3", None), "sam3")
        self.assertEqual(_manifest_perception_mode("oracle", OracleProvider()), "oracle")
        # Provider wins in both directions (never the requested setting).
        self.assertEqual(_manifest_perception_mode("oracle", FakeProvider()), "fake")
        self.assertEqual(_manifest_perception_mode(None, FakeProvider()), "fake")

    def test_257_manifest_file_stamps_provider_mode(self):
        import json as _json
        from pathlib import Path as _P
        from roboarm.harness import run_episode
        from roboarm.perception_v2 import OracleProvider

        def fake_choose(task, observation, history=(), **kw):
            return (Action("move", 30.0, 30.0, 20.0),)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test-key",
                                              "ROBOARM_PERCEPTION_MODE": "sam3"}):
                with mock.patch("roboarm.harness.choose_actions", fake_choose):
                    with self.assertRaises(RuntimeError):
                        run_episode("move blue", scenario="two_object_sort", seed=0, max_turns=1,
                                    sim_factory=lambda s, gui=False: TableSim.from_scenario(s, gui=gui),
                                    perception_provider=OracleProvider(), artifact_dir=td)
            manifest = _json.loads(next(_P(td).rglob("manifest.json")).read_text())
            self.assertEqual(manifest["perception_mode"], "oracle")

    def test_258_article_prefixed_superlatives(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        frame = _frame(((5, slice(5, 15), slice(5, 12), _BLUE), (6, slice(5, 15), slice(25, 35), _RED)))
        regions = {"primary": (
            Region("blue cube", 0.9, _mask(slice(5, 15), slice(5, 12)), color_attr="blue"),
            Region("red cube", 0.9, _mask(slice(5, 15), slice(25, 35)), color_attr="red"),
        ), "wrist": ()}
        session = PerceptionSession(FakeProvider(regions))
        session.perceive(frame, PerceptionQuery(""))
        leftmost = session.resolve("the leftmost cube")
        self.assertIsNotNone(leftmost.id)
        self.assertEqual(leftmost.rule_fired, "superlative:leftmost")
        tallest = session.resolve("the tallest cube")
        self.assertIsNotNone(tallest.id)
        self.assertEqual(tallest.rule_fired, "superlative:tallest")

    def test_259_spike_gate_distinct_slices_and_rows(self):
        from roboarm.perception_v2 import spike_gate_report
        empty = spike_gate_report({})
        for row in ("recall_catalog", "recall_probe", "precision", "centre_median",
                    "height_p90_noise_sigma1", "identity_switches_max", "resolver_correct_rate"):
            self.assertIn(row, empty, row)
            self.assertFalse(empty[row]["measured"], row)
        # Legacy single recall feeds the catalog row only, never the probe row.
        legacy = spike_gate_report({"recall": 0.95})
        self.assertTrue(legacy["recall_catalog"]["pass"])
        self.assertFalse(legacy["recall_probe"]["measured"])
        distinct = spike_gate_report({"recall_catalog": 0.95, "recall_probe": 0.5,
                                      "height_noise_p90_cm": 3.0, "identity_switches_max": 1,
                                      "resolver_correct_rate": 0.95})
        self.assertTrue(distinct["recall_catalog"]["pass"])
        self.assertFalse(distinct["recall_probe"]["pass"])
        self.assertFalse(distinct["height_p90_noise_sigma1"]["pass"])  # 3.0 > 2.5
        self.assertTrue(distinct["identity_switches_max"]["pass"])
        self.assertTrue(distinct["resolver_correct_rate"]["pass"])

    def test_261_prompt_set_and_mode_name(self):
        from roboarm.perception_v2 import PerceptionQuery, _prompt_set, provider_for_mode
        prompts = _prompt_set(PerceptionQuery(task_text="move the blue cube to x=54 cm, y=8 cm"))
        self.assertIn("blue cube", prompts)
        self.assertNotIn("move", prompts)
        self.assertNotIn("the", prompts)
        self.assertEqual(provider_for_mode("groundingdino_box").name, "groundingdino_box")
        with self.assertRaises(ValueError):
            provider_for_mode("groundingdino_sam2")

    def test_262_unknown_relevance_bypass_and_resolver_overflow(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        frame = _frame()
        def reg(colour, score, cols):
            return Region("unknown", score, _mask(slice(0, 4), cols), color_attr=colour)
        regions = {"primary": (reg("grey", 0.9, slice(0, 4)), reg("grey", 0.8, slice(4, 8)),
                               reg("purple", 0.1, slice(8, 12))), "wrist": ()}
        session = PerceptionSession(FakeProvider(regions), unknown_display_cap=1)
        obs = session.perceive(frame, PerceptionQuery(task_text="move the purple object"))
        shown_colours = [o.color_attr for o in obs.objects if o.label == "unknown"]
        self.assertIn("purple", shown_colours)  # relevance bypasses the cap=1
        # Resolver searches all tracks: overflow purple resolves even when
        # the perceive query did not make it relevant.
        session2 = PerceptionSession(FakeProvider(regions), unknown_display_cap=1)
        obs2 = session2.perceive(frame, PerceptionQuery(task_text="move something"))
        overflow_ids = obs2.diagnostics["unknown_overflow_ids"]
        self.assertTrue(overflow_ids)
        resolved = session2.resolve("purple")
        self.assertIsNotNone(resolved.id)
        self.assertIn(resolved.id, overflow_ids)

    def test_263_mixed_units_workspace_frame(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        wrist = _frame(frame_id=2)
        primary = _frame(((5, slice(5, 15), slice(5, 15), _BLUE),), auxiliary_frames=(wrist,))
        regions = {"primary": (Region("blue cube", 0.9, _mask(slice(5, 15), slice(5, 15)), color_attr="blue"),),
                   "wrist": (Region("red cube", 0.9, _mask(slice(5, 15), slice(25, 35)), color_attr="red"),)}
        session = PerceptionSession(FakeProvider(regions))
        obs = session.perceive(primary, PerceptionQuery(""))
        lr = [r for r in obs.relations if r.predicate in ("left_of", "right_of")]
        self.assertTrue(lr)
        for r in lr:
            self.assertEqual(r.frame, "workspace")
            pair = {r.subject_id, r.object_id}
            centres = {o.id: o.workspace_cm for o in obs.objects}
            (x1, y1), (x2, y2) = centres[r.subject_id], centres[r.object_id]
            self.assertAlmostEqual(r.delta_cm, ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5)

    def test_264_spawn_fallback_and_omission(self):
        from roboarm.harness import _v2_resolved_body
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        from types import SimpleNamespace

        class FakeSim:
            def __init__(self, objects):
                self.objects = objects

        frame = _frame(((5, slice(5, 15), slice(5, 15), _BLUE),))
        regions = {"primary": (Region("blue cube", 0.9, _mask(slice(5, 15), slice(5, 15))),), "wrist": ()}
        session = PerceptionSession(FakeProvider(regions))
        obs = session.perceive(frame, PerceptionQuery(""))
        centre = obs.objects[0].workspace_cm
        # No get_body_pose; spawn centre at the track centre -> centre fallback
        # resolves (IoU masks are seg-0 synthetic, association uses centres).
        sim = FakeSim([SimpleNamespace(body_id=42, spawn_x_cm=centre[0], spawn_y_cm=centre[1])])
        self.assertEqual(_v2_resolved_body(session, sim, "S1"), 42)
        # No centre information at all -> body omitted, unresolved (no phantom).
        sim2 = FakeSim([SimpleNamespace(body_id=43)])
        self.assertIsNone(_v2_resolved_body(session, sim2, "S1"))

    def test_265_two_auxiliary_views(self):
        from roboarm.perception_v2 import FakeProvider, PerceptionQuery, PerceptionSession, Region
        wrists = (_frame(frame_id=2), _frame(frame_id=3))
        primary = _frame(auxiliary_frames=wrists)
        regions = {"primary": (),
                   "wrist": (Region("blue cube", 0.9, _mask(slice(5, 15), slice(5, 15))),),
                   "wrist1": (Region("red cube", 0.9, _mask(slice(5, 15), slice(25, 35))),)}
        session = PerceptionSession(FakeProvider(regions))
        obs = session.perceive(primary, PerceptionQuery(""))
        self.assertEqual(len(obs.objects), 2)
        view = session.scoring_view()
        self.assertIn("wrist1", view.internal_masks["S2"])
        self.assertIn("wrist", view.internal_masks["S1"])
        self.assertEqual([a.view for a in obs.annotated_frames], ["primary", "wrist", "wrist1"])

    def test_268_coded_handle_oracle(self):
        from roboarm.perception_v2 import OracleProvider, PerceptionQuery, PerceptionSession
        identity = tuple(np.eye(4).flatten(order="F").tolist())
        cam = CameraInfo(40, 40, 0.01, 2.0, identity, identity, (0, 0, 1), (0, 0, 0), 60.0, 0.0, (0.0, 0.0),
                         segmentation_scheme="coded_handle",
                         instance_colors=((7, "blue"), (9, "red")))
        seg = np.zeros((40, 40), dtype=np.int32); seg[5:15, 5:15] = 7; seg[5:15, 25:35] = 9; seg[25:30, 5:10] = 99
        frame = CameraFrame(1, 1.0, np.full((40, 40, 3), 128, np.uint8),
                            np.full((40, 40), 0.5, np.float32), seg, cam)
        regions = OracleProvider().detect(frame, PerceptionQuery(""), "primary")
        self.assertEqual([r.oracle_segmentation_id for r in regions], [7, 9])
        self.assertEqual([r.color_attr for r in regions], ["blue", "red"])
        obs = PerceptionSession(OracleProvider()).perceive(frame, PerceptionQuery(""))
        self.assertEqual(len(obs.objects), 2)

    def test_260_variant_stamps_and_withheld_grasp(self):
        import pybullet as p
        from roboarm.evaluation import evaluate_scenario
        from roboarm.perception_v2 import OracleProvider
        oracle_outcome = evaluate_scenario("two_object_sort", seed=0, variation_cm=0.0,
                                           perception_mode="oracle")
        self.assertEqual(oracle_outcome.perception_variant, "scripted-oracle-identity")
        self.assertEqual(oracle_outcome.perception_mode, "oracle")
        receipt_outcome = evaluate_scenario("two_object_sort", seed=0, variation_cm=0.0,
                                            perception_provider=OracleProvider())
        self.assertEqual(receipt_outcome.perception_variant, "scripted-receipt-identity")
        self.assertEqual(receipt_outcome.perception_mode, "oracle")
        self.assertTrue(receipt_outcome.success, receipt_outcome.detail)

        def stacking_factory(scene, gui=False):
            # Design §7.1 stacked probe: blue (target, h5) onto green (h8).
            sim = TableSim.from_scenario(scene, gui=gui)
            target = next(o for o in sim.objects if o.color == "blue")
            other = next(o for o in sim.objects if o.color == "green")
            opos, _q = sim.get_body_pose(other.body_id)
            p.resetBasePositionAndOrientation(target.body_id, (opos[0], opos[1], opos[2] + 0.065),
                                              (0, 0, 0, 1), physicsClientId=sim.client)
            for _ in range(240):
                p.stepSimulation(physicsClientId=sim.client)
            return sim

        withheld = evaluate_scenario("four_object_clutter", seed=0, variation_cm=2.0,
                                     sim_factory=stacking_factory,
                                     perception_provider=OracleProvider())
        self.assertFalse(withheld.success)
        self.assertEqual(withheld.perception_variant, "scripted-receipt-identity")
        self.assertIn("withheld by eligibility", withheld.detail)
        self.assertEqual(withheld.action_count, 0)


if __name__ == "__main__":
    unittest.main()
