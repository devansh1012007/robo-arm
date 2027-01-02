"""Backward-compatible re-export shim for the PyBullet backend (``roboarm.backends.pybullet``)."""
from __future__ import annotations

from .backends.common import (
    SimObject,
    _aabbs_overlap,
    _move_accepted,
    _orientation_error_deg,
    _rehearsal_base_verdict,
    _unsupported_rehearsal_verdict,
)
from .backends.pybullet.sim import TableSim

__all__ = [
    "SimObject",
    "TableSim",
    "_aabbs_overlap",
    "_move_accepted",
    "_orientation_error_deg",
    "_rehearsal_base_verdict",
    "_unsupported_rehearsal_verdict",
]
