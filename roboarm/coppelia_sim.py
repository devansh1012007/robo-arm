"""Backward-compatible re-export shim for the CoppeliaSim backend (``roboarm.backends.coppelia``)."""
from __future__ import annotations

from .backends.coppelia import sim as _impl
from .backends.coppelia.sim import *  # noqa: F401, F403


def __getattr__(name: str):
    return getattr(_impl, name)
