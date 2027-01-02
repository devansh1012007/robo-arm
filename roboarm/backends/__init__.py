"""Simulator construction and selection for every RoboArm entry point.

``default_sim_factory`` is the PyBullet default used whenever a caller does
not supply its own ``sim_factory``.  It resolves ``TableSim.from_scenario``
at CALL time instead of capturing the bound class method as a default
argument value: the test suite intercepts simulator construction with
``patch.object(harness.TableSim, "from_scenario")`` (class-attribute patch)
and ``patch("roboarm.evaluation.TableSim.execute")``, and a method bound at
definition time would bypass both.  ``TableSim`` is imported lazily inside
:func:`default_sim_factory` (and via module ``__getattr__``) so alternative
backends never import ``pybullet``; alternative backends are supplied by the
caller through ``sim_factory`` or selected by name through
:func:`sim_factory_for` and are never imported here at module level.

:func:`sim_factory_for` maps a backend name (``settings.SIM_BACKENDS``) to
such a factory.  The scripted evaluators (:func:`roboarm.evaluation.
evaluate_scenario` and, through it, ``run_catalog`` and
``benchmarks.evaluation.evaluate_matrix``), the model-in-the-loop harness
(``roboarm.harness.run_episode``), and ``benchmarks.live_evaluation.
run_live_matrix`` all accept a ``sim_backend`` name and thread it through
this seam; :func:`resolve_sim_backend` applies the ``ROBOARM_SIM_BACKEND``
setting wherever a caller passes ``None``.  The optional CoppeliaSim
backend (``roboarm.backends.coppelia.sim``) is imported lazily, inside its own
branch, so neither it nor its ZeroMQ client is ever imported by the default
suite or CI (design spec ``docs/superpowers/specs/2027-01-01-coppeliasim-
backend-design.md`` sections 7.10-7.11).
"""
from __future__ import annotations

from collections.abc import Callable
from importlib import metadata
from typing import Any

from ..scenarios import Scenario
from ..settings import (
    COPPELIA_CLIENT_PACKAGE,
    SIM_BACKENDS,
    CoppeliaSettings,
    coppelia_settings,
    sim_backend,
)

# The simulator dimension every report records (design spec section 7.14).
SIMULATOR_METADATA_KEYS = ("sim_backend", "simulator_version", "physics_engine",
                           "remote_api_version")


def default_sim_factory(scene: Scenario, *, gui: bool = False) -> Any:
    """Build the default PyBullet :class:`TableSim` for ``scene``.

    ``TableSim.from_scenario`` is looked up on every call so class-level
    patches keep intercepting the default path, while the PyBullet backend
    package is imported lazily so CoppeliaSim runs without touching it.
    """
    from .pybullet.sim import TableSim
    return TableSim.from_scenario(scene, gui=gui)


def resolve_sim_backend(name: str | None = None) -> str:
    """``name`` when given, else the ``ROBOARM_SIM_BACKEND`` setting (default ``pybullet``)."""
    return sim_backend() if name is None else name


def package_version(name: str) -> str | None:
    """Installed version of distribution ``name``, or ``None`` when it is not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _check_backend(backend: str) -> None:
    if backend not in SIM_BACKENDS:
        raise ValueError(f"unknown simulator backend {backend!r}; expected one of {SIM_BACKENDS}")


def simulator_metadata(backend: str, settings: CoppeliaSettings | None = None) -> dict[str, str | None]:
    """Static simulator metadata for ``backend``: the keys of ``SIMULATOR_METADATA_KEYS``.

    ``pybullet`` is fully static: the installed ``pybullet`` package version
    and its Bullet engine.  ``coppeliasim`` records the engine the factory
    will request (``ROBOARM_COPPELIA_ENGINE``, lower-case, the same string
    the backend reports back as ``physics_engine``).  Its static
    ``simulator_version`` is ``None``: the application version is known only
    to a connected backend, which declares it -- a constructed
    ``CoppeliaTableSim`` reports the application version it read, for
    example ``"4.10.0 rev0"``, through ``CoppeliaTableSim.simulator_version``.
    A harness run records it through that attribute when it is a non-empty
    string (``RunLogger.record_simulator``); when static ``simulator_version``
    is ``None``, ``benchmarks.evaluation.evaluate_matrix`` wraps
    ``sim_factory`` to record the first non-empty ``simulator_version`` and
    ``physics_engine`` reported by constructed simulator instances.  ``remote_api_version`` is the installed
    ``coppeliasim-zmqremoteapi-client`` (``None`` when absent).
    Raises ``ValueError`` for an unknown backend name or an engine the
    backend does not implement.
    """
    _check_backend(backend)
    if backend == "pybullet":
        version, engine = package_version("pybullet"), "bullet"
    else:
        resolved = coppelia_settings() if settings is None else settings
        version, engine = None, resolved.engine
    return {
        "sim_backend": backend,
        "simulator_version": version,
        "physics_engine": engine,
        "remote_api_version": package_version(COPPELIA_CLIENT_PACKAGE),
    }


def sim_factory_for(backend: str, settings: CoppeliaSettings | None = None) -> Callable[..., Any]:
    """Return the ``sim_factory`` that builds simulators for ``backend``.

    ``"pybullet"`` is :func:`default_sim_factory` (late-bound, so class-level
    patches keep intercepting it).  ``"coppeliasim"`` imports
    ``CoppeliaTableSim`` lazily inside this branch -- the optional backend
    and its client are never imported unless this backend is selected --
    and resolves the connection settings once, here; the returned factory
    calls ``CoppeliaTableSim.from_scenario(scene, gui=gui, host=..., port=...,
    engine=...)`` with the lower-case engine name (``settings.COPPELIA_ENGINES``).
    ``settings`` overrides the ``ROBOARM_COPPELIA_*``
    environment for callers that already hold a :class:`CoppeliaSettings`.
    Any other name raises ``ValueError``.
    """
    if backend == "pybullet":
        return default_sim_factory
    _check_backend(backend)
    from .coppelia.sim import CoppeliaTableSim
    resolved = settings if settings is not None else coppelia_settings()
    extra = {}
    if resolved.auto_launch:
        extra["auto_launch"] = True
    if resolved.coppelia_bin:
        extra["coppelia_bin"] = resolved.coppelia_bin
    return lambda scene, *, gui=False: CoppeliaTableSim.from_scenario(
        scene, gui=gui, host=resolved.host, port=resolved.port, engine=resolved.engine, **extra)


def __getattr__(name: str) -> Any:
    if name == "TableSim":
        from .pybullet.sim import TableSim
        return TableSim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
