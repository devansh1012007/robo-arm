"""Bounded offline baseline evaluation over the native PyBullet task catalog."""
from __future__ import annotations

from dataclasses import dataclass

from .perception import perceive
from .scenarios import evaluate_placement, make_scenario, scenario_names
from .sim import TableSim
from .types import Action, ActionResult, grasp_z_for_height


@dataclass(frozen=True)
class TaskOutcome:
    scenario: str
    seed: int
    target_id: str
    success: bool
    grasped: bool
    released: bool
    placed: bool
    terminated: bool
    action_count: int
    distance_cm: float | None
    detail: str
    trace: tuple["ActionEvent", ...] = ()


@dataclass(frozen=True)
class ActionEvent:
    """One executed action and the simulator's acceptance result."""

    index: int
    kind: str
    x_cm: float | None
    y_cm: float | None
    z_cm: float | None
    state: str | None
    accepted: bool
    detail: str

    @classmethod
    def record(cls, index: int, action: Action, result: ActionResult) -> "ActionEvent":
        return cls(index, action.kind, action.x_cm, action.y_cm, action.z_cm,
                   action.state, result.accepted, result.detail)

    def as_dict(self) -> dict:
        """Return JSON-ready replay input and observed result fields."""
        action = {"kind": self.kind}
        if self.kind == "move":
            action.update(x_cm=self.x_cm, y_cm=self.y_cm, z_cm=self.z_cm)
        elif self.kind == "gripper":
            action["state"] = self.state
        return {"index": self.index, "action": action,
                "accepted": self.accepted, "detail": self.detail}


def evaluate_scenario(name: str, *, seed: int = 0, variation_cm: float = 0.0, gui: bool = False,
                      max_actions: int = 6) -> TaskOutcome:
    """Run one deterministic scripted pick/place episode without model inference."""
    if max_actions < 1:
        raise ValueError("max_actions must be positive")
    scene = make_scenario(name, seed, variation_cm)
    sim = TableSim.from_scenario(scene, gui=gui)
    try:
        target = next(obj for obj in sim.objects if obj.object_id == scene.target_id)
        obs = perceive(sim.capture())
        estimate = next((item for item in obs.objects if item.segmentation_id == target.body_id), None)
        if estimate is None or not estimate.depth_valid:
            return TaskOutcome(name, seed, scene.target_id, False, False, False, False, True, 0, None,
                               "target not visible to camera/perception", ())
        # Grasp descent mirrors intent.py's grasp_z (h=3 -> 4.6): descending to
        # z=height for a 3 cm cube would put the tips below the table and the
        # sim's fingertip guard correctly rejects it.
        grasp_z_cm = grasp_z_for_height(estimate.height_cm)
        actions = (
            Action("move", estimate.x_cm, estimate.y_cm, grasp_z_cm + 10),
            Action("move", estimate.x_cm, estimate.y_cm, grasp_z_cm),
            Action("gripper", state="closed"),
            Action("move", scene.goal_xy_cm[0], scene.goal_xy_cm[1], 15),
            # Held cube bottom sits ~(h-2) cm below the EE target plane, so the place
            # descent cannot go below z_cm = h without the cube striking the table.
            Action("move", scene.goal_xy_cm[0], scene.goal_xy_cm[1], max(5.0, estimate.height_cm)),
            Action("gripper", state="open"),
        )
        grasped = False
        released = False
        action_count = 0
        trace = []
        for index, action in enumerate(actions[:max_actions]):
            result = sim.execute(action)
            action_count += 1
            trace.append(ActionEvent.record(index, action, result))
            if not result.accepted:
                return TaskOutcome(name, seed, scene.target_id, False, grasped, released, False, True,
                                   action_count, None, result.detail, tuple(trace))
            if index == 2:
                grasped = sim.held is target
        terminated = action_count == len(actions)
        if not terminated:
            return TaskOutcome(name, seed, scene.target_id, False, grasped, released, False, False,
                               action_count, None, f"action budget exhausted ({max_actions})", tuple(trace))
        score = evaluate_placement(sim, scene.target_id, scene.goal_xy_cm)
        released = score.released
        placed = score.success
        success = grasped and placed and terminated
        detail = ("grasped, released, and placed within tolerance" if success
                  else "episode terminated; one or more manipulation stages failed")
        return TaskOutcome(name, seed, scene.target_id, success, grasped, released, placed, terminated,
                           action_count, score.distance_cm, detail, tuple(trace))
    finally:
        sim.close()


def run_catalog(*, seed: int = 0, variation_cm: float = 0.0, max_tasks: int | None = None) -> tuple[TaskOutcome, ...]:
    """Cycle a bounded prefix of the catalog and return per-task outcomes."""
    names = scenario_names()
    if max_tasks is not None:
        if max_tasks < 1:
            raise ValueError("max_tasks must be positive")
        names = names[:max_tasks]
    return tuple(evaluate_scenario(name, seed=seed, variation_cm=variation_cm) for name in names)
