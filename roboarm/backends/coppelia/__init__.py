"""Independent CoppeliaSim simulator backend package."""
from __future__ import annotations

from .labs import (
    ArmStation,
    CoppeliaLabEnvironment,
    LabFixture,
    LabObject,
    LabSpec,
    arm_base_separation_m,
    lab_names,
    make_lab,
    shared_workspace_overlap,
    validate_lab,
)
from .sim import CoppeliaTableSim

__all__ = [
    "ArmStation",
    "CoppeliaLabEnvironment",
    "CoppeliaTableSim",
    "LabFixture",
    "LabObject",
    "LabSpec",
    "arm_base_separation_m",
    "lab_names",
    "make_lab",
    "shared_workspace_overlap",
    "validate_lab",
]
