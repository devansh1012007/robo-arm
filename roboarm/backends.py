"""Simulator construction for the scripted evaluators (``roboarm.evaluation``).

``default_sim_factory`` is the PyBullet default used whenever a caller does
not supply its own ``sim_factory``.  It resolves ``TableSim.from_scenario``
at CALL time instead of capturing the bound class method as a default
argument value: the test suite intercepts simulator construction with
``patch.object(harness.TableSim, "from_scenario")`` (class-attribute patch)
and ``patch("roboarm.evaluation.TableSim.execute")``, and a method bound at
definition time would bypass both.  ``TableSim`` is imported at module level
because ``pybullet`` is a default dependency; alternative backends are
supplied by the caller through ``sim_factory`` and are never imported here.

Only :func:`roboarm.evaluation.evaluate_scenario` (and, through it,
``run_catalog`` and ``benchmarks.evaluation.evaluate_matrix``) build their
simulator through this seam.  The model-in-the-loop episode harness
(``roboarm.harness.run_episode``) still constructs ``TableSim.from_scenario``
directly; wiring it to a backend factory is Phase 2 of the CoppeliaSim plan
(``docs/superpowers/specs/2027-01-01-coppeliasim-backend-design.md`` §7.11).
"""
from __future__ import annotations

from .scenarios import Scenario
from .sim import TableSim


def default_sim_factory(scene: Scenario, *, gui: bool = False) -> TableSim:
    """Build the default PyBullet :class:`TableSim` for ``scene``.

    ``TableSim.from_scenario`` is looked up on every call so class-level
    patches keep intercepting the default path.
    """
    return TableSim.from_scenario(scene, gui=gui)
