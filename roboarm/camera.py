"""Backward-compatible re-export shim for the PyBullet camera (``roboarm.backends.pybullet.camera``)."""
from __future__ import annotations

from .backends.pybullet.camera import BulletCamera

__all__ = ["BulletCamera"]
