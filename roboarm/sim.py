"""Backward-compatible re-export shim for the PyBullet backend (``roboarm.backends.pybullet``)."""
from __future__ import annotations

from .backends.common import SimObject, _move_accepted, _orientation_error_deg
from .backends.pybullet.sim import TableSim

__all__ = ["SimObject", "TableSim", "_move_accepted", "_orientation_error_deg"]
