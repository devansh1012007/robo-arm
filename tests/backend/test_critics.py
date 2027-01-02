"""Runtime-critic calibration tests (deep-research delta #3, shadow mode).

Synthetic record sequences pin the fire/no-fire boundaries of each detector;
fake-harness episodes prove the wiring emits ``critic_alert`` events and the
conditional summary ``critics`` block without touching model-visible state;
one real-TableSim scripted sequence calibrates the thresholds against the
physics oracle (repeat-target EE drift, carry offset divergence, and the
intentional-open control). A physical slip cannot be constructed through
``TableSim.execute`` -- the fixed grasp constraint keeps the held offset
within ~0.02 cm across far carries in the probe -- so the slip branch is
calibrated by offset injection on records captured from that real sequence.
"""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from roboarm import harness
from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.critics import (
    GRASP_LOSS_CONFIDENCE,
    GRASP_SLIP_CONFIDENCE,
    GRASP_SLIP_DIVERGENCE_CM,
    NO_CHANGE_CONSECUTIVE,
    NO_CHANGE_EPSILON_CM,
    CriticRecord,
    count_alerts,
    detect_grasp_retention,
    detect_no_change,
    detect_oscillation,
    ee_cm_from_diagnostic,
    evaluate_critics,
    held_id_from_diagnostic,
    held_object_cm_from_diagnostic,
)
from roboarm.harness import capture_diagnostic_ground_truth
from roboarm.types import Action, ActionResult, ObjectEstimate, Observation, grasp_z_for_height
from roboarm.verification import PlacementVerification


def _move(seq, target=None, ee=None, accepted=True, turn=None,
          held_known=False, held_id=None, held_cm=None):
    return CriticRecord(
        turn=seq if turn is None else turn, seq=seq, kind="move", accepted=accepted,
        move_target_cm=target, ee_cm=ee, held_known=held_known,
        held_object_id=held_id, held_object_cm=held_cm)


def _grip(seq, state, accepted=True, turn=None, ee=None,
          held_known=False, held_id=None, held_cm=None):
    return CriticRecord(
        turn=seq if turn is None else turn, seq=seq, kind="gripper", accepted=accepted,
        gripper_state=state, ee_cm=ee, held_known=held_known,
        held_object_id=held_id, held_object_cm=held_cm)


TARGET = (30.0, 30.0, 15.0)
EE_AT_TARGET = (30.0, 30.0, 13.0)


class NoChangeTests(unittest.TestCase):
    def test_fires_at_k_repeats_not_before(self):
        records = [_move(1, TARGET, EE_AT_TARGET)]
        records += [_move(seq, TARGET, EE_AT_TARGET) for seq in (2, 3)]
        self.assertEqual(detect_no_change(records), [])
        records.append(_move(4, TARGET, EE_AT_TARGET))
        alerts = detect_no_change(records)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].critic_kind, "no_change")
        self.assertEqual(alerts[0].evidence_seqs, (2, 3, 4))
        self.assertEqual(alerts[0].evidence_turns, (2, 3, 4))
        self.assertEqual(alerts[0].metrics["consecutive"], NO_CHANGE_CONSECUTIVE)
        self.assertEqual(alerts[0].metrics["measured_delta_cm"], 0.0)
        self.assertTrue(alerts[0].metrics["repeat_target"])

    def test_continuing_streak_does_not_refire(self):
        records = [_move(1, TARGET, EE_AT_TARGET)]
        records += [_move(seq, TARGET, EE_AT_TARGET) for seq in (2, 3, 4, 5, 6)]
        self.assertEqual(len(detect_no_change(records)), 1)

    def test_epsilon_boundary_and_above(self):
        def sequence(step):
            records = [_move(1, TARGET, EE_AT_TARGET)]
            ee_x = 30.0
            for seq in (2, 3, 4):
                ee_x += step
                records.append(_move(seq, TARGET, (ee_x, 30.0, 13.0)))
            return records
        self.assertEqual(len(detect_no_change(sequence(NO_CHANGE_EPSILON_CM))), 1)
        self.assertEqual(detect_no_change(sequence(NO_CHANGE_EPSILON_CM + 0.01)), [])

    def test_commanded_far_branch_with_distinct_targets(self):
        records = [_move(1, (0.0, 0.0, 15.0), (0.0, 0.0, 13.0))]
        for seq, x in ((2, 10.0), (3, 20.0), (4, 30.0)):
            records.append(_move(seq, (x, 0.0, 15.0), (0.0, 0.0, 13.0)))
        alerts = detect_no_change(records)
        self.assertEqual(len(alerts), 1)
        self.assertFalse(alerts[0].metrics["repeat_target"])
        self.assertEqual(alerts[0].metrics["commanded_far_xy_cm"], 30.0)

    def test_near_distinct_targets_do_not_count(self):
        # Three accepted moves, EE unmoved, but each target is > epsilon from
        # the previous target and < 3 cm (command-min) from the EE: no step.
        records = [_move(1, (0.0, 0.0, 15.0), (0.0, 0.0, 13.0))]
        for seq, x in ((2, 0.4), (3, 1.0), (4, 1.6)):
            records.append(_move(seq, (x, 0.0, 15.0), (0.0, 0.0, 13.0)))
        self.assertEqual(detect_no_change(records), [])

    def test_moving_ee_resets_streak(self):
        records = [_move(1, (20.0, 20.0, 15.0), (20.0, 20.0, 13.0)),
                   _move(2, (21.0, 20.0, 15.0), (21.0, 20.0, 13.0)),
                   _move(3, (22.0, 20.0, 15.0), (22.0, 20.0, 13.0)),
                   _move(4, (23.0, 20.0, 15.0), (23.0, 20.0, 13.0))]
        self.assertEqual(detect_no_change(records), [])

    def test_rejected_move_resets_streak(self):
        records = [_move(1, TARGET, EE_AT_TARGET), _move(2, TARGET, EE_AT_TARGET),
                   _move(3, TARGET, EE_AT_TARGET),
                   _move(4, TARGET, EE_AT_TARGET, accepted=False),
                   _move(5, TARGET, EE_AT_TARGET), _move(6, TARGET, EE_AT_TARGET)]
        self.assertEqual(detect_no_change(records), [])
        records.append(_move(7, TARGET, EE_AT_TARGET))
        self.assertEqual(len(detect_no_change(records)), 1)

    def test_unknown_ee_breaks_streak(self):
        records = [_move(1, TARGET, EE_AT_TARGET), _move(2, TARGET, EE_AT_TARGET),
                   _move(3, TARGET, EE_AT_TARGET), _move(4, TARGET, None),
                   _move(5, TARGET, EE_AT_TARGET), _move(6, TARGET, EE_AT_TARGET)]
        self.assertEqual(detect_no_change(records), [])

    def test_gripper_between_repeats_does_not_reset(self):
        records = [_move(1, TARGET, EE_AT_TARGET), _move(2, TARGET, EE_AT_TARGET),
                   _grip(3, "open", ee=EE_AT_TARGET),
                   _move(4, TARGET, EE_AT_TARGET), _move(5, TARGET, EE_AT_TARGET)]
        alerts = detect_no_change(records)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].evidence_seqs, (2, 4, 5))


class OscillationTests(unittest.TestCase):
    A = (20.0, 20.0, 10.0)
    B = (40.0, 20.0, 10.0)

    def _seq(self, targets, accepted=None):
        accepted = accepted or [True] * len(targets)
        return [_move(i + 1, t, accepted=a) for i, (t, a) in enumerate(zip(targets, accepted))]

    def test_abab_fires_once_and_continuation_is_quiet(self):
        alerts = detect_oscillation(self._seq([self.A, self.B, self.A, self.B, self.A, self.B]))
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].evidence_seqs, (1, 2, 3, 4))
        self.assertEqual(alerts[0].metrics["run_length"], 4)

    def test_aba_does_not_fire(self):
        self.assertEqual(detect_oscillation(self._seq([self.A, self.B, self.A])), [])

    def test_adjacent_repeats_do_not_fire(self):
        self.assertEqual(detect_oscillation(self._seq([self.A, self.A, self.B, self.B])), [])
        self.assertEqual(detect_oscillation(self._seq([self.A, self.B, self.B, self.A, self.B])), [])

    def test_within_tolerance_is_same_position(self):
        near_b = (21.5, 20.0, 10.0)  # 1.5 cm from A: inside the 2 cm tolerance
        self.assertEqual(detect_oscillation(self._seq([self.A, near_b, self.A, near_b])), [])

    def test_beyond_tolerance_is_distinct_position(self):
        far_b = (22.5, 20.0, 10.0)  # 2.5 cm from A
        self.assertEqual(len(detect_oscillation(self._seq([self.A, far_b, self.A, far_b]))), 1)

    def test_z_alternation_fires(self):
        low, high = (20.0, 20.0, 5.0), (20.0, 20.0, 20.0)
        self.assertEqual(len(detect_oscillation(self._seq([low, high, low, high]))), 1)

    def test_rejected_moves_do_not_count(self):
        records = self._seq([self.A, self.B, self.A, self.B], accepted=[True, True, True, False])
        self.assertEqual(detect_oscillation(records), [])
        records.append(_move(5, self.B))
        self.assertEqual(len(detect_oscillation(records)), 1)

    def test_break_then_new_pattern_refires(self):
        other = (20.0, 45.0, 10.0)
        targets = [self.A, self.B, self.A, self.B, other, self.A, self.B, self.A, self.B]
        self.assertEqual(len(detect_oscillation(self._seq(targets))), 2)

    def test_gripper_between_moves_does_not_break_pattern(self):
        records = [_move(1, self.A), _move(2, self.B), _grip(3, "open"),
                   _move(4, self.A), _move(5, self.B)]
        self.assertEqual(len(detect_oscillation(records)), 1)


def _close(seq, turn=None, ee=(30.0, 30.0, 5.0), obj=(30.0, 30.0, 4.0),
           held_id="blue-cube", held_known=True, accepted=True):
    return _grip(seq, "closed", accepted=accepted, turn=turn, ee=ee,
                 held_known=held_known, held_id=held_id, held_cm=obj if held_id else None)


def _held_move(seq, ee, obj=None, held_id="blue-cube", accepted=True, turn=None):
    return _move(seq, (ee[0], ee[1], ee[2] + 2.0), ee, accepted=accepted, turn=turn,
                 held_known=True, held_id=held_id, held_cm=obj)


class GraspRetentionTests(unittest.TestCase):
    def test_normal_carry_and_intentional_open_do_not_fire(self):
        records = [
            _close(1),
            _held_move(2, (40.0, 30.0, 13.0), (40.0, 30.0, 12.0)),
            _held_move(3, (50.0, 35.0, 13.0), (50.0, 35.0, 12.0)),
            _grip(4, "open", ee=(50.0, 35.0, 13.0), held_known=True),
            _held_move(5, (50.0, 35.0, 20.0), None, held_id=None),
        ]
        self.assertEqual(detect_grasp_retention(records), [])

    def test_held_loss_fires_once_with_grasp_evidence(self):
        records = [_close(1), _held_move(2, (40.0, 30.0, 13.0), None, held_id=None),
                   _held_move(3, (45.0, 30.0, 13.0), None, held_id=None)]
        alerts = detect_grasp_retention(records)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].confidence, GRASP_LOSS_CONFIDENCE)
        self.assertEqual(alerts[0].evidence_turns, (1, 2))
        self.assertEqual(alerts[0].evidence_seqs, (1, 2))
        self.assertIn("blue-cube", alerts[0].detail)

    def test_rejected_open_does_not_clear_hold(self):
        records = [_close(1),
                   _grip(2, "open", accepted=False, ee=(30.0, 30.0, 5.0),
                         held_known=True, held_id="blue-cube", held_cm=(30.0, 30.0, 4.0)),
                   _held_move(3, (40.0, 30.0, 13.0), None, held_id=None)]
        self.assertEqual(len(detect_grasp_retention(records)), 1)

    def test_loss_on_rejected_move_fires(self):
        records = [_close(1), _held_move(2, (40.0, 30.0, 13.0), None, held_id=None, accepted=False)]
        self.assertEqual(len(detect_grasp_retention(records)), 1)

    def test_slip_boundary_and_rebaseline(self):
        # Offset at grasp is (0, 0, -1); exactly at threshold does not fire.
        records = [_close(1), _held_move(2, (40.0, 30.0, 13.0),
                                         (40.0 + GRASP_SLIP_DIVERGENCE_CM, 30.0, 12.0))]
        self.assertEqual(detect_grasp_retention(records), [])
        records.append(_held_move(3, (50.0, 30.0, 13.0), (51.5, 30.0, 12.0)))
        alerts = detect_grasp_retention(records)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].confidence, GRASP_SLIP_CONFIDENCE)
        self.assertEqual(alerts[0].metrics["divergence_cm"], 1.5)
        # Same offset again: re-baselined at firing, so no second alert...
        records.append(_held_move(4, (55.0, 30.0, 13.0), (56.5, 30.0, 12.0)))
        self.assertEqual(len(detect_grasp_retention(records)), 1)
        # ...until it slips again from the new baseline.
        records.append(_held_move(5, (60.0, 30.0, 13.0), (63.0, 30.0, 12.0)))
        self.assertEqual(len(detect_grasp_retention(records)), 2)

    def test_slip_requires_known_held_state(self):
        # The slip branch judges measured state like loss/swap/adoption:
        # an unknown-state record carrying an id+pose never fires (#245 nit).
        slipped = replace(
            _held_move(2, (40.0, 30.0, 13.0), (41.5, 30.0, 12.0)), held_known=False)
        self.assertEqual(detect_grasp_retention([_close(1), slipped]), [])

    def test_cumulative_slip_from_grasp_baseline_fires(self):
        records = [_close(1),
                   _held_move(2, (40.0, 30.0, 13.0), (40.6, 30.0, 12.0)),
                   _held_move(3, (50.0, 30.0, 13.0), (51.2, 30.0, 12.0))]
        alerts = detect_grasp_retention(records)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].metrics["divergence_cm"], 1.2)

    def test_held_swap_fires_then_loss_of_new_object_fires(self):
        records = [_close(1),
                   _held_move(2, (40.0, 30.0, 13.0), (40.0, 30.0, 12.0), held_id="red-cube"),
                   _held_move(3, (50.0, 30.0, 13.0), None, held_id=None)]
        alerts = detect_grasp_retention(records)
        self.assertEqual(len(alerts), 2)
        self.assertIn("changed", alerts[0].detail)
        self.assertEqual(alerts[1].metrics["held_object_id"], "red-cube")

    def test_believed_hold_loss_fires_at_lower_confidence(self):
        records = [_close(1, held_known=False, held_id=None, obj=None),
                   _held_move(2, (40.0, 30.0, 13.0), None, held_id=None)]
        alerts = detect_grasp_retention(records)
        self.assertEqual(len(alerts), 1)
        self.assertLess(alerts[0].confidence, GRASP_LOSS_CONFIDENCE)
        self.assertTrue(alerts[0].metrics["believed_hold"])
        self.assertEqual(alerts[0].evidence_seqs, (1, 2))

    def test_believed_hold_adoption_then_measured_loss(self):
        records = [_close(1, held_known=False, held_id=None, obj=None),
                   _held_move(2, (40.0, 30.0, 13.0), (40.0, 30.0, 12.0)),
                   _held_move(3, (50.0, 30.0, 13.0), None, held_id=None)]
        alerts = detect_grasp_retention(records)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].confidence, GRASP_LOSS_CONFIDENCE)
        self.assertEqual(alerts[0].evidence_seqs, (1, 3))

    def test_rejected_close_and_empty_close_establish_no_hold(self):
        for close in (_close(1, accepted=False, held_id=None),
                      _close(1, held_id=None)):
            records = [close, _held_move(2, (40.0, 30.0, 13.0), None, held_id=None)]
            self.assertEqual(detect_grasp_retention(records), [])

    def test_baseline_set_on_first_measured_offset_and_nonmove_ignored(self):
        # Close measured the hold but not the object pose: the first move with
        # a measured object pose becomes the slip baseline (no fire), and a
        # done-kind record in between is ignored by this detector.
        records = [_close(1, obj=None),
                   CriticRecord(turn=2, seq=2, kind="done", accepted=True),
                   _held_move(3, (40.0, 30.0, 13.0), (40.0, 30.0, 12.0)),
                   _held_move(4, (50.0, 30.0, 13.0), (51.5, 30.0, 12.0))]
        alerts = detect_grasp_retention(records)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].turn, 4)

    def test_regrasp_after_loss_can_fire_again(self):
        records = [_close(1), _held_move(2, (40.0, 30.0, 13.0), None, held_id=None),
                   _close(3), _held_move(4, (50.0, 30.0, 13.0), None, held_id=None)]
        self.assertEqual(len(detect_grasp_retention(records)), 2)


class DiagnosticExtractionTests(unittest.TestCase):
    GT = {
        "end_effector": {"workspace_cm": [30.0, 31.0], "z_above_table_cm": 13.0},
        "held_object_id": "blue-cube",
        "objects": [
            {"object_id": "blue-cube", "workspace_cm": [30.0, 31.0], "z_above_table_cm": 12.0},
            {"object_id": "red-cube", "workspace_cm": [9.0, 9.0], "z_above_table_cm": 3.0},
        ],
    }

    def test_extracts_ee_held_and_object(self):
        self.assertEqual(ee_cm_from_diagnostic(self.GT), (30.0, 31.0, 13.0))
        self.assertEqual(held_id_from_diagnostic(self.GT), (True, "blue-cube"))
        self.assertEqual(held_object_cm_from_diagnostic(self.GT, "blue-cube"), (30.0, 31.0, 12.0))
        self.assertIsNone(held_object_cm_from_diagnostic(self.GT, "nope"))
        self.assertIsNone(held_object_cm_from_diagnostic(self.GT, None))

    def test_missing_or_malformed_degrades_without_raising(self):
        for gt in (None, {}, {"end_effector": {}}, {"end_effector": {"workspace_cm": ["x", 1], "z_above_table_cm": 1.0}}):
            self.assertIsNone(ee_cm_from_diagnostic(gt))
        self.assertEqual(held_id_from_diagnostic(None), (False, None))
        self.assertEqual(held_id_from_diagnostic({}), (False, None))
        self.assertEqual(held_id_from_diagnostic({"held_object_id": None}), (True, None))

    def test_non_sequence_objects_degrades_without_raising(self):
        # #245 probe: objects=12345 raised TypeError in the iterator.
        for objects in (12345, "blue-cube", {"object_id": "blue-cube"}, 1.5, None):
            gt = {"held_object_id": "blue-cube", "objects": objects}
            self.assertIsNone(held_object_cm_from_diagnostic(gt, "blue-cube"), objects)
        # Missing key degrades the same way; tuple sequences still work.
        self.assertIsNone(
            held_object_cm_from_diagnostic({"held_object_id": "blue-cube"}, "blue-cube"))
        gt = dict(self.GT, objects=tuple(self.GT["objects"]))
        self.assertEqual(held_object_cm_from_diagnostic(gt, "blue-cube"), (30.0, 31.0, 12.0))
        # Non-dict entries are skipped, a later valid entry still matches.
        gt = {"objects": [12345, "x", self.GT["objects"][0]]}
        self.assertEqual(held_object_cm_from_diagnostic(gt, "blue-cube"), (30.0, 31.0, 12.0))

    def test_huge_int_poses_degrade_without_raising(self):
        # #245 probe: 10**400 raised OverflowError in float().
        huge = 10**400
        for gt in (
            {"end_effector": {"workspace_cm": [huge, 1], "z_above_table_cm": 1.0}},
            {"end_effector": {"workspace_cm": [1, huge], "z_above_table_cm": 1.0}},
            {"end_effector": {"workspace_cm": [1, 2], "z_above_table_cm": huge}},
        ):
            self.assertIsNone(ee_cm_from_diagnostic(gt), gt)
        for entry in (
            {"object_id": "blue-cube", "workspace_cm": [huge, 1], "z_above_table_cm": 1.0},
            {"object_id": "blue-cube", "workspace_cm": [1, 2], "z_above_table_cm": huge},
        ):
            self.assertIsNone(
                held_object_cm_from_diagnostic({"objects": [entry]}, "blue-cube"), entry)

    def test_string_bool_and_nonfinite_numbers_degrade(self):
        # String numbers are malformed measured values, not values to parse.
        for gt in (
            {"end_effector": {"workspace_cm": ["30", 31], "z_above_table_cm": 13.0}},
            {"end_effector": {"workspace_cm": [30, 31], "z_above_table_cm": "13"}},
            {"end_effector": {"workspace_cm": [True, 31], "z_above_table_cm": 13.0}},
            {"end_effector": {"workspace_cm": [float("nan"), 31], "z_above_table_cm": 13.0}},
            {"end_effector": {"workspace_cm": [30, 31], "z_above_table_cm": float("inf")}},
            {"end_effector": {"workspace_cm": [30, 31], "z_above_table_cm": float("-inf")}},
            None,
            {},
            {"end_effector": None},
            {"end_effector": {"workspace_cm": None, "z_above_table_cm": 13.0}},
            {"end_effector": {"workspace_cm": [30], "z_above_table_cm": 13.0}},
        ):
            self.assertIsNone(ee_cm_from_diagnostic(gt), gt)
        entry = {"object_id": "blue-cube", "workspace_cm": ["30", 31],
                 "z_above_table_cm": 12.0}
        self.assertIsNone(held_object_cm_from_diagnostic({"objects": [entry]}, "blue-cube"))


class EvaluateCriticsTests(unittest.TestCase):
    def test_merged_order_and_counts(self):
        records = [
            _close(1),
            _held_move(2, (40.0, 30.0, 13.0), None, held_id=None),  # grasp loss at seq 2
            _move(3, (20.0, 20.0, 10.0)), _move(4, (40.0, 20.0, 10.0)),
            _move(5, (20.0, 20.0, 10.0)), _move(6, (40.0, 20.0, 10.0)),  # oscillation at seq 6
        ]
        alerts = evaluate_critics(records)
        self.assertEqual([a.critic_kind for a in alerts], ["grasp_retention", "oscillation"])
        self.assertEqual(count_alerts(alerts),
                         {"no_change": 0, "oscillation": 1, "grasp_retention": 1})
        self.assertEqual(count_alerts([]), {"no_change": 0, "oscillation": 0, "grasp_retention": 0})


# --- fake-harness integration -------------------------------------------------

def _world(workspace_cm):
    x, y, z_top = workspace_cm
    return (WORKSPACE_ORIGIN_M[0] + x / 100, WORKSPACE_ORIGIN_M[1] + y / 100,
            TABLE_Z_M + z_top / 100)


class _FakeP:
    def __init__(self, sim):
        self._sim = sim

    def getLinkState(self, robot, link, computeForwardKinematics=True, physicsClientId=None):
        ee = _world(self._sim.ee_cm)
        pos = ee if link == 11 else (ee[0], ee[1], ee[2] - 0.03)
        return (None, None, None, None, pos, (0.0, 0.0, 0.0, 1.0))

    def getEulerFromQuaternion(self, orn, physicsClientId=None):
        return (3.141592653589793, 0.0, 0.0)

    def getBasePositionAndOrientation(self, body_id, physicsClientId=None):
        return _world(self._sim.obj_cm[body_id]), (0.0, 0.0, 0.0, 1.0)

    def getAABB(self, body, link=-1, physicsClientId=None):
        if body in self._sim.obj_cm:
            c = _world(self._sim.obj_cm[body])
            return tuple(v - 0.025 for v in c), tuple(v + 0.025 for v in c)
        ee = _world(self._sim.ee_cm)
        return (ee[0] - 0.02, ee[1] - 0.02, ee[2] - 0.05), (ee[0] + 0.02, ee[1] + 0.02, ee[2] + 0.01)

    def getJointState(self, robot, joint, physicsClientId=None):
        return (0.0 if self._sim.held is not None else 0.04,) + (0.0,) * 7

    def invertTransform(self, pos, orn):
        return tuple(-float(v) for v in pos), orn

    def multiplyTransforms(self, a_pos, a_orn, b_pos, b_orn):
        return tuple(float(x) + float(y) for x, y in zip(a_pos, b_pos)), a_orn

    def getContactPoints(self, bodyA=None, physicsClientId=None):
        if self._sim.held is None:
            return []
        return [(1, self._sim.robot, 5, 9, -1, (0.35, -0.1, 0.65), (0.35, -0.1, 0.66),
                 (0.0, 0.0, 1.0), 0.0, 10.0) + (0.0,) * 16]


def _frame(frame_id):
    return SimpleNamespace(
        frame_id=frame_id, captured_at=float(frame_id),
        rgb=np.full((2, 3, 3), 120, dtype=np.uint8),
        depth_m=np.ones((2, 3), dtype=np.float32),
        segmentation_ids=np.zeros((2, 3), dtype=np.int32),
        camera=None, auxiliary_frames=())


class _FakeSim:
    """Scriptable sim whose diagnostic capture reflects execute() effects."""

    def __init__(self, drop_after_close=False):
        self.p = _FakeP(self)
        self.robot = 2
        self.client = 0
        self.ee_link = 11
        self.gripper_joints = [9, 10]
        self.table_z = TABLE_Z_M
        self.ee_cm = (20.0, 20.0, 30.0)
        self.obj_cm = {5: (35.0, 16.0, 2.5), 6: (42.0, 42.0, 4.0)}
        self.objects = [
            SimpleNamespace(object_id="blue-cube", color="blue", body_id=5, height_cm=5.0),
            SimpleNamespace(object_id="red-cube", color="red", body_id=6, height_cm=8.0),
        ]
        self.held = None
        self._grasp_constraint = None
        self._held_offset = None
        self.drop_after_close = drop_after_close
        self._frame_id = 0

    def capture(self):
        self._frame_id += 1
        return _frame(self._frame_id)

    def execute(self, action):
        if action.kind == "move":
            self.ee_cm = (float(action.x_cm), float(action.y_cm), float(action.z_cm) - 2.0)
            if self.held is not None:
                if self.drop_after_close:
                    self.drop_after_close = False
                    self.held = None
                    self._grasp_constraint = None
                    self._held_offset = None
                else:
                    self.obj_cm[5] = tuple(self.ee_cm[i] + self._held_offset[i] for i in range(3))
            return ActionResult(True, "reached target")
        if action.kind == "gripper" and action.state == "closed":
            self.held = self.objects[0]
            self._grasp_constraint = 1
            self._held_offset = tuple(self.obj_cm[5][i] - self.ee_cm[i] for i in range(3))
            return ActionResult(True, "parallel jaw gripper closed")
        if action.kind == "gripper" and action.state == "open":
            self.held = None
            self._grasp_constraint = None
            self._held_offset = None
            return ActionResult(True, "parallel jaw gripper opened")
        return ActionResult(False, "unknown")

    def close(self):
        pass


def _observation(frame_id):
    objects = (ObjectEstimate("body-5", "blue", 35.0, 16.0, 5.0, 5.0, 0.9, True, 5),)
    return Observation(_frame(frame_id), objects)


DONE_PLAN = (Action("done", object_id="body-5", goal_xy_cm=(54, 8)),)


class _LegacyLogger:
    """Pre-critic logger surface with explicit methods only (#246).

    No ``__getattr__`` fallback: a plain class whose surface is exactly the
    pre-critic methods, so ``log_critic_alert``/``record_critic_error`` are
    genuinely absent and the harness callable guards are exercised. (The
    previous ``__getattr__`` recorder supplied ``log_critic_alert`` too,
    leaving the guard branch uncovered: mutating it away kept the suite
    green while a true legacy logger would lose all logging via ``_emit``.)
    """

    is_enabled = True
    directory = None

    def __init__(self):
        self.calls = []

    def _record(self, name):
        self.calls.append(name)

    def log_observation(self, *args, **kwargs):
        self._record("log_observation")

    def log_model_call(self, *args, **kwargs):
        self._record("log_model_call")

    def log_action_result(self, *args, **kwargs):
        self._record("log_action_result")

    def log_rejection(self, *args, **kwargs):
        self._record("log_rejection")

    def log_verification(self, *args, **kwargs):
        self._record("log_verification")

    def finish(self, *args, **kwargs):
        self._record("finish")

    def close(self):
        self.calls.append("close")


class HarnessIntegrationTests(unittest.TestCase):
    def _run(self, plans, *, drop_after_close=False, logger_description="artifact"):
        sim = _FakeSim(drop_after_close=drop_after_close)
        histories = []
        counter = {"n": 0}

        def fake_choose(task, observation, history, **kwargs):
            histories.append(list(history))
            return plans[len(histories) - 1]

        def fake_perceive(frame):
            counter["n"] += 1
            return _observation(counter["n"])

        legacy = _LegacyLogger() if logger_description == "legacy" else None
        stdout = io.StringIO()
        with patch.object(harness.TableSim, "from_scenario", return_value=sim), \
                patch.object(harness, "perceive", side_effect=fake_perceive), \
                patch.object(harness, "choose_actions", side_effect=fake_choose), \
                patch.object(harness, "verify_placement",
                             return_value=PlacementVerification(
                                 True, True, True, True, True, 0.0, "placement verified")):
            if legacy is not None:
                with redirect_stdout(stdout):
                    result = harness.run_episode("pick blue", max_turns=len(plans),
                                                 run_logger=legacy)
                return SimpleNamespace(result=result, stdout=stdout.getvalue(),
                                       histories=histories, legacy=legacy, sim=sim)
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp) / "run"
                with redirect_stdout(stdout):
                    result = harness.run_episode("pick blue", max_turns=len(plans),
                                                 artifact_dir=directory)
                events = [json.loads(line)
                          for line in (directory / "events.jsonl").read_text().splitlines() if line]
                summary = json.loads((directory / "summary.json").read_text())
                markdown = (directory / "summary.md").read_text()
        return SimpleNamespace(result=result, stdout=stdout.getvalue(), histories=histories,
                               events=events, summary=summary, markdown=markdown, sim=sim)

    def _critic_events(self, outcome):
        return [e for e in outcome.events if e["kind"] == "critic_alert"]

    def test_oscillation_alert_is_recorded_shadow_only(self):
        plans = [(Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),),
                 (Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),), DONE_PLAN]
        outcome = self._run(plans)
        self.assertTrue(outcome.result.success)
        alerts = self._critic_events(outcome)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["critic_kind"], "oscillation")
        self.assertEqual(alerts[0]["turn"], 4)
        self.assertEqual(alerts[0]["evidence_turns"], [1, 2, 3, 4])
        self.assertTrue(alerts[0]["shadow_only"])
        self.assertFalse(alerts[0]["model_visible"])
        self.assertEqual(outcome.summary["critics"],
                         {"no_change": 0, "oscillation": 1, "grasp_retention": 0})
        self.assertIn("Runtime critic alerts", outcome.markdown)
        # Shadow: nothing model-visible or on stdout mentions the critic.
        self.assertNotIn("critic", outcome.stdout)
        for history in outcome.histories:
            self.assertNotIn("critic", "\n".join(history).lower())

    def test_no_change_repeat_alert(self):
        plans = [(Action("move", 30, 30, 15),)] * 4 + [DONE_PLAN]
        outcome = self._run(plans)
        alerts = self._critic_events(outcome)
        self.assertEqual([a["critic_kind"] for a in alerts], ["no_change"])
        self.assertEqual(alerts[0]["turn"], 4)
        self.assertEqual(outcome.summary["critics"]["no_change"], 1)
        self.assertEqual(outcome.summary["critics"]["oscillation"], 0)

    def test_grasp_loss_alert_vs_intentional_open_control(self):
        plans = [(Action("move", 35, 16, 20),), (Action("gripper", state="closed"),),
                 (Action("move", 54, 8, 15),), (Action("gripper", state="open"),), DONE_PLAN]
        loss = self._run(plans, drop_after_close=True)
        alerts = [e for e in self._critic_events(loss) if e["critic_kind"] == "grasp_retention"]
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["evidence_turns"], [2, 3])
        self.assertEqual(loss.summary["critics"]["grasp_retention"], 1)

        control = self._run(plans, drop_after_close=False)
        self.assertEqual(self._critic_events(control), [])
        self.assertNotIn("critics", control.summary)
        self.assertNotIn("Runtime critic alerts", control.markdown)

    def test_legacy_logger_without_critic_method_is_not_broken(self):
        plans = [(Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),),
                 (Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),), DONE_PLAN]
        outcome = self._run(plans, logger_description="legacy")
        self.assertTrue(outcome.result.success)
        self.assertNotIn("logging failed", outcome.stdout)
        self.assertEqual(outcome.legacy.calls.count("log_action_result"), 4)
        # #246: the fake truly lacks the critic methods, so the episode
        # above exercised the harness callable guard. Deleting that guard
        # would route log_critic_alert through _emit, fail logging, and
        # drop the later log_action_result calls asserted here.
        self.assertFalse(hasattr(outcome.legacy, "log_critic_alert"))
        self.assertFalse(hasattr(outcome.legacy, "record_critic_error"))
        self.assertNotIn("log_critic_alert", outcome.legacy.calls)
        self.assertNotIn("record_critic_error", outcome.legacy.calls)

    def test_poisoned_diagnostic_episode_completes_unchanged(self):
        # #245: malformed diagnostics degrade to unknown in extraction, so
        # the episode outcome is identical to the clean control, no alert
        # or critic_error is emitted, and logging is never tripped.
        plans = [(Action("move", 30, 30, 15),), DONE_PLAN]
        control = self._run(plans)
        self.assertTrue(control.result.success)
        huge = 10**400
        poisons = {
            "objects_int": {"objects": 12345, "held_object_id": "blue-cube",
                            "end_effector": {"workspace_cm": [30.0, 30.0],
                                             "z_above_table_cm": 13.0}},
            "huge_int_ee": {"objects": [], "held_object_id": "blue-cube",
                            "end_effector": {"workspace_cm": [huge, 30.0],
                                             "z_above_table_cm": 13.0}},
            "huge_int_object": {
                "objects": [{"object_id": "blue-cube", "workspace_cm": [30.0, 30.0],
                             "z_above_table_cm": huge}],
                "held_object_id": "blue-cube",
                "end_effector": {"workspace_cm": [30.0, 30.0], "z_above_table_cm": 13.0}},
            "none": None,
            "missing_keys": {},
            "string_numbers": {
                "objects": [{"object_id": "blue-cube", "workspace_cm": ["30", "30"],
                             "z_above_table_cm": "12"}],
                "held_object_id": "blue-cube",
                "end_effector": {"workspace_cm": ["30", "30"], "z_above_table_cm": "13"}},
        }
        for name, poison in poisons.items():
            with self.subTest(poison=name), \
                    patch.object(harness, "capture_diagnostic_ground_truth",
                                 return_value=poison):
                outcome = self._run(plans)
            self.assertEqual(outcome.result.success, control.result.success)
            self.assertEqual(outcome.summary.get("outcome_kind"),
                             control.summary.get("outcome_kind"), name)
            self.assertEqual(self._critic_events(outcome), [], name)
            self.assertNotIn("critics", outcome.summary, name)
            self.assertNotIn("critic_errors", outcome.summary, name)
            self.assertNotIn("runtime critic failed", outcome.stdout, name)
            self.assertNotIn("logging failed", outcome.stdout, name)

    def test_critic_failure_is_guarded_recorded_once_and_episode_continues(self):
        # Last-resort harness guard (#245): even if evaluation itself
        # raises, the episode succeeds unchanged, exactly one
        # critic_error event/summary count is recorded, critics latch
        # off, and the artifact logger stays enabled (action_results
        # keep being recorded after the failure).
        plans = [(Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),),
                 (Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),), DONE_PLAN]
        with patch.object(harness, "evaluate_critics",
                          side_effect=RuntimeError("detector boom")):
            outcome = self._run(plans)
        self.assertTrue(outcome.result.success)
        self.assertEqual(self._critic_events(outcome), [])
        errors = [e for e in outcome.events if e["kind"] == "critic_error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["error_type"], "RuntimeError")
        self.assertIn("detector boom", errors[0]["error"])
        self.assertTrue(errors[0]["shadow_only"])
        self.assertFalse(errors[0]["model_visible"])
        self.assertEqual(outcome.summary["critic_errors"], 1)
        self.assertNotIn("critics", outcome.summary)
        self.assertIn("Runtime critic errors", outcome.markdown)
        self.assertEqual(outcome.stdout.count("runtime critic failed"), 1)
        self.assertNotIn("logging failed", outcome.stdout)
        self.assertEqual(
            len([e for e in outcome.events if e["kind"] == "action_result"]), 4)
        for history in outcome.histories:
            self.assertNotIn("critic", "\n".join(history).lower())

    def test_critic_error_recording_failure_never_crashes_episode(self):
        # The guard's own recording call is best-effort too: if
        # record_critic_error raises, warn once more and continue with
        # logging for the remaining actions intact.
        from roboarm.run_logging.session import RunLogger

        plans = [(Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),),
                 (Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),), DONE_PLAN]
        with patch.object(harness, "evaluate_critics",
                          side_effect=RuntimeError("detector boom")), \
                patch.object(RunLogger, "record_critic_error",
                             side_effect=RuntimeError("disk full")):
            outcome = self._run(plans)
        self.assertTrue(outcome.result.success)
        self.assertEqual(outcome.stdout.count("runtime critic failed"), 1)
        self.assertEqual(outcome.stdout.count("critic error recording failed"), 1)
        self.assertIn("disk full", outcome.stdout)
        self.assertNotIn("logging failed", outcome.stdout)
        self.assertEqual([e for e in outcome.events if e["kind"] == "critic_error"], [])
        self.assertNotIn("critic_errors", outcome.summary)
        self.assertEqual(
            len([e for e in outcome.events if e["kind"] == "action_result"]), 4)

    def test_critic_failure_with_legacy_logger_warns_once_and_continues(self):
        # The guard's recording call is itself optional: a pre-critic
        # logger (no record_critic_error) still gets the once-only
        # warning and an unchanged, successful episode (#245/#246).
        plans = [(Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),),
                 (Action("move", 20, 20, 15),), (Action("move", 40, 20, 15),), DONE_PLAN]
        with patch.object(harness, "evaluate_critics",
                          side_effect=RuntimeError("detector boom")):
            outcome = self._run(plans, logger_description="legacy")
        self.assertTrue(outcome.result.success)
        self.assertEqual(outcome.stdout.count("runtime critic failed"), 1)
        self.assertNotIn("logging failed", outcome.stdout)
        self.assertEqual(outcome.legacy.calls.count("log_action_result"), 4)
        self.assertNotIn("log_critic_alert", outcome.legacy.calls)


class RealTableSimCalibrationTests(unittest.TestCase):
    def test_scripted_sequence_thresholds_against_physics(self):
        from roboarm.sim import TableSim

        sim = TableSim([("blue-cube", "blue", 35, 16, 5)])
        records = []
        try:
            hover = Action("move", 35, 16, 20)
            actions = [hover, hover, hover, hover,
                       Action("move", 35, 16, grasp_z_for_height(5)),
                       Action("gripper", state="closed"),
                       Action("move", 54, 8, 15),
                       Action("move", 10, 40, 15),
                       Action("gripper", state="open"),
                       Action("move", 54, 8, 20)]
            for index, action in enumerate(actions, start=1):
                result = sim.execute(action)
                self.assertTrue(result.accepted, f"action {index} rejected: {result.detail}")
                gt = capture_diagnostic_ground_truth(sim, action)
                held_known, held_id = held_id_from_diagnostic(gt)
                target = None
                if action.kind == "move":
                    target = (float(action.x_cm), float(action.y_cm), float(action.z_cm))
                records.append(CriticRecord(
                    turn=index, seq=index, kind=action.kind,
                    accepted=result.accepted, move_target_cm=target,
                    gripper_state=action.state if action.kind == "gripper" else None,
                    ee_cm=ee_cm_from_diagnostic(gt), held_known=held_known,
                    held_object_id=held_id,
                    held_object_cm=held_object_cm_from_diagnostic(gt, held_id)))
        finally:
            sim.close()

        # Repeat-target calibration: the three re-commands moved the EE by a
        # few thousandths of a cm in the probe, far under the 0.5 cm epsilon.
        repeat_deltas = []
        for i in (1, 2, 3):
            repeat_deltas.append(sum(
                (records[i].ee_cm[j] - records[i - 1].ee_cm[j]) ** 2 for j in range(3)) ** 0.5)
        self.assertTrue(all(d < 0.1 for d in repeat_deltas), repeat_deltas)
        no_change = [a for a in evaluate_critics(records) if a.critic_kind == "no_change"]
        self.assertEqual(len(no_change), 1)
        self.assertLess(no_change[0].metrics["measured_delta_cm"], NO_CHANGE_EPSILON_CM)

        # Normal carry: held offset drift stays far below the slip threshold,
        # and the intentional open (held -> None) is not a loss.
        offsets = []
        for record in records:
            if record.held_object_id is not None and record.held_object_cm is not None:
                offsets.append(tuple(record.held_object_cm[i] - record.ee_cm[i] for i in range(3)))
        self.assertGreaterEqual(len(offsets), 3)
        max_drift = max(
            sum((a - b) ** 2 for a, b in zip(offsets[i], offsets[0])) ** 0.5
            for i in range(1, len(offsets)))
        self.assertLess(max_drift, 0.1)  # probe observed <= 0.018 cm
        self.assertLess(max_drift, GRASP_SLIP_DIVERGENCE_CM)
        grasp_alerts = [a for a in evaluate_critics(records)
                        if a.critic_kind == "grasp_retention"]
        self.assertEqual(grasp_alerts, [])
        self.assertIsNone(records[8].held_object_id)  # the open record itself
        self.assertTrue(records[8].held_known)

        # Slip branch calibrated on the real baseline by offset injection:
        # displacing the held object 1.5 cm relative to the EE fires, at the
        # same records that just proved drift-free.
        slipped = list(records[:8])
        last = slipped[-1]
        slipped[-1] = replace(last, held_object_cm=(
            last.held_object_cm[0] + GRASP_SLIP_DIVERGENCE_CM + 0.5,
            last.held_object_cm[1], last.held_object_cm[2]))
        slip_alerts = detect_grasp_retention(slipped)
        self.assertEqual(len(slip_alerts), 1)
        self.assertEqual(slip_alerts[0].confidence, GRASP_SLIP_CONFIDENCE)


if __name__ == "__main__":
    unittest.main()
