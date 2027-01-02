"""Bounded offline baseline evaluation over the native PyBullet task catalog."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .backends import resolve_sim_backend, sim_factory_for
from .perception import perceive
from .perception_v2 import PerceptionQuery, PerceptionSession, provider_for_mode
from .scenarios import evaluate_placement, make_scenario, scenario_names
from .settings import perception_mode as resolve_perception_mode
from .verification import grasp_constraint_active
# Construction goes through ``roboarm.backends`` (``sim_factory_for`` resolves
# the late-bound ``default_sim_factory`` for the PyBullet default), so the
# default simulator is no longer built through this name.  It stays because
# the suite patches class attributes through it
# (``patch("roboarm.evaluation.TableSim.execute")``).  Replacing the whole
# name (``patch("roboarm.evaluation.TableSim", FakeSim)``) redirects nothing
# any more: pass ``sim_factory``/``sim_backend`` or patch
# ``TableSim.from_scenario`` instead.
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
    # §7.3/#226 variant labelling (#260): which scripted variant ran
    # ("scripted-oracle-identity" | "scripted-receipt-identity" |
    # "scripted-detector-geometry") and the perception mode stamped from
    # the provider actually used. Defaults keep legacy constructors valid.
    perception_variant: str = ""
    perception_mode: str = ""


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
                      max_actions: int = 6, sim_factory: Callable | None = None,
                      sim_backend: str | None = None, perception_mode: str | None = None,
                      perception_provider=None) -> TaskOutcome:
    """Run one deterministic scripted pick/place episode without model inference.

    ``sim_factory(scene, gui=gui)`` builds the simulator and must expose the
    ``TableSim`` interface: ``objects``, ``capture()``, ``execute()``, ``held``,
    ``close()``, and the state the shared placement oracle
    (:func:`roboarm.verification.verify_placement`, reached through
    ``evaluate_placement``) reads -- ``client``, ``table_z``,
    ``_grasp_constraint``, and the ``p`` step/pose/velocity/AABB queries.
    ``None`` keeps the default PyBullet ``TableSim``, which is resolved at
    call time so class-level patches keep intercepting it.

    ``sim_backend`` names a backend from ``roboarm.settings.SIM_BACKENDS``
    (``None``: the ``ROBOARM_SIM_BACKEND`` setting, default PyBullet) and
    selects its factory through :func:`roboarm.backends.sim_factory_for`
    when no ``sim_factory`` is given; an explicit ``sim_factory`` wins.
    """
    if isinstance(max_actions, bool) or not isinstance(max_actions, int) or max_actions < 1:
        raise ValueError("max_actions must be a positive integer")
    mode = perception_mode if perception_mode is not None else resolve_perception_mode()
    scene = make_scenario(name, seed, variation_cm)
    if sim_factory is None:
        sim_factory = sim_factory_for(resolve_sim_backend(sim_backend))
    sim = sim_factory(scene, gui=gui)
    primary_exc: BaseException | None = None
    try:
        target = next(obj for obj in sim.objects if obj.object_id == scene.target_id)
        if perception_provider is not None or mode != "oracle":
            # scripted-receipt-identity (§7.3/#226): the target S# is selected
            # from the v2 receipt alone (deterministic resolver); GT identity
            # is used afterwards only through the grasped check below, never
            # to correct selection. Oracle mode keeps the v1 path exactly.
            variant = "scripted-receipt-identity"
            provider = perception_provider or provider_for_mode(mode)
            stamped_mode = getattr(provider, "mode", None) or getattr(provider, "name", mode)
            session = PerceptionSession(provider)
            obs = session.perceive(sim.capture(),
                                   PerceptionQuery(task_text=f"move the {scene.target_id}"))
            colour = getattr(target, "color", None) or scene.target_id.split("-")[0]
            resolution = session.resolve(f"{colour} cube")
            estimate = next((item for item in obs.objects if item.id == resolution.id), None) \
                if resolution.id else None
            if estimate is None:
                # Resolver searches all tracks; the receipt list is capped.
                estimate = next((item for item in session._last_all_objects
                                 if item.id == resolution.id), None) if resolution.id else None
            if estimate is None or not estimate.geometry_valid:
                return TaskOutcome(name, seed, scene.target_id, False, False, False, False, True, 0, None,
                                   "target not visible to camera/perception", (),
                                   perception_variant=variant, perception_mode=stamped_mode)
            grasp_z_cm = estimate.grasp_z_cm
            if grasp_z_cm is None:
                # Eligibility withheld the recipe (§7.1): the honest variant
                # fails labelled instead of silently substituting (#260).
                return TaskOutcome(
                    name, seed, scene.target_id, False, False, False, False, True, 0, None,
                    f"[{variant}] grasp_z withheld by eligibility "
                    f"(bottom_cm={estimate.bottom_cm}); no fallback substituted", (),
                    perception_variant=variant, perception_mode=stamped_mode)
            est_x, est_y, est_h = estimate.workspace_cm[0], estimate.workspace_cm[1], estimate.height_cm
        else:
            variant = "scripted-oracle-identity"
            stamped_mode = mode
            obs = perceive(sim.capture())
            estimate = next((item for item in obs.objects if item.segmentation_id == target.body_id), None)
            if estimate is None or not estimate.depth_valid:
                return TaskOutcome(name, seed, scene.target_id, False, False, False, False, True, 0, None,
                                   "target not visible to camera/perception", (),
                                   perception_variant=variant, perception_mode=stamped_mode)
            # Grasp descent mirrors intent.py's grasp_z (h=3 -> 4.6): descending to
            # z=height for a 3 cm cube would put the tips below the table and the
            # sim's fingertip guard correctly rejects it.
            grasp_z_cm = grasp_z_for_height(estimate.height_cm)
            est_x, est_y, est_h = estimate.x_cm, estimate.y_cm, estimate.height_cm
        actions = (
            Action("move", est_x, est_y, grasp_z_cm + 10),
            Action("move", est_x, est_y, grasp_z_cm),
            Action("gripper", state="closed"),
            Action("move", scene.goal_xy_cm[0], scene.goal_xy_cm[1], 15),
            # Held cube bottom sits ~(h-2) cm below the EE target plane, so the place
            # descent cannot go below z_cm = h without the cube striking the table.
            # Residual (#250): this scripted path is not run-logged, so the
            # inferred-height place descent below emits no estimate_as_fact
            # event (see run_logging/provenance.py).
            Action("move", scene.goal_xy_cm[0], scene.goal_xy_cm[1], max(5.0, est_h)),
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
                                   action_count, None, result.detail, tuple(trace),
                                   perception_variant=variant, perception_mode=stamped_mode)
            if index == 2:
                grasped = (sim.held is target and (grasp_constraint_active(sim) if (hasattr(sim, 'grasp_constraint_active') or hasattr(sim, '_grasp_constraint')) else True))
        terminated = action_count == len(actions)
        if not terminated:
            return TaskOutcome(name, seed, scene.target_id, False, grasped, released, False, False,
                               action_count, None, f"action budget exhausted ({max_actions})", tuple(trace),
                               perception_variant=variant, perception_mode=stamped_mode)
        score = evaluate_placement(sim, scene.target_id, scene.goal_xy_cm)
        released = score.released
        placed = score.success
        success = grasped and placed and terminated
        detail = ("grasped, released, and placed within tolerance" if success
                  else "episode terminated; one or more manipulation stages failed")
        return TaskOutcome(name, seed, scene.target_id, success, grasped, released, placed, terminated,
                           action_count, score.distance_cm, detail, tuple(trace),
                           perception_variant=variant, perception_mode=stamped_mode)
    except BaseException as exc:
        primary_exc = exc
        raise
    finally:
        if primary_exc is not None:
            try:
                sim.close()
            except Exception:
                pass
        else:
            sim.close()


def run_catalog(*, seed: int = 0, variation_cm: float = 0.0, max_tasks: int | None = None,
                sim_factory: Callable | None = None, sim_backend: str | None = None,
                perception_mode: str | None = None) -> tuple[TaskOutcome, ...]:
    """Cycle a bounded prefix of the catalog and return per-task outcomes.

    ``sim_factory`` and ``sim_backend`` are forwarded to every
    :func:`evaluate_scenario` call; both ``None`` keeps the default PyBullet
    simulator.
    """
    names = scenario_names()
    if max_tasks is not None:
        if isinstance(max_tasks, bool) or not isinstance(max_tasks, int) or max_tasks < 1:
            raise ValueError("max_tasks must be a positive integer")
        names = names[:max_tasks]
    return tuple(evaluate_scenario(name, seed=seed, variation_cm=variation_cm,
                                   sim_factory=sim_factory, sim_backend=sim_backend,
                                   perception_mode=perception_mode)
                 for name in names)


def __getattr__(name: str):
    if name == "TableSim":
        from .backends.pybullet.sim import TableSim
        return TableSim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
