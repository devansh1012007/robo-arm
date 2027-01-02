"""Capture one real RoboArm frame and exercise local benchmark bridges."""
from __future__ import annotations

import numpy as np

from roboarm.constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from roboarm.perception import perceive
from roboarm.backends.pybullet import TableSim
from roboarm.types import Action
from benchmarks.adapters import (
    WorkspaceTransform,
    absolute_xyz_action,
    calvin_observation,
    delta_xyz_action,
    gripper_action,
    libero_observation,
    maniskill_observation,
)


def main() -> None:
    sim = TableSim()
    try:
        observation = perceive(sim.capture())
        adapters = (libero_observation, calvin_observation, maniskill_observation)
        shapes = []
        for adapter in adapters:
            result = adapter(observation)
            if adapter is libero_observation:
                rgb = result["agentview_image"]
                depth = result["roboarm_depth_m"]
                seg = result["roboarm_segmentation"]
            elif adapter is calvin_observation:
                rgb = result["rgb_obs"]["rgb_static"]
                depth = result["depth_obs"]["depth_static"]
                seg = result["segmentation_static"]
            else:
                camera = result["sensor_data"]["base_camera"]
                rgb, depth, seg = camera["rgb"], camera["depth"], camera["segmentation"]
            assert rgb.shape == (240, 320, 3)
            assert depth.shape == seg.shape == (240, 320)
            assert np.isfinite(depth).all()
            shapes.append((rgb.shape, depth.shape, seg.shape))

        transform = WorkspaceTransform(origin_m=(*WORKSPACE_ORIGIN_M, TABLE_Z_M))
        action = absolute_xyz_action((0.45, 0.0, 0.675, 0, 0, 0), transform)
        assert action.kind == "move"
        assert np.allclose((action.x_cm, action.y_cm, action.z_cm), (30.0, 30.0, 5.0))
        delta = delta_xyz_action((0.01, -0.02, 0), (30, 30, 5))
        assert np.allclose((delta.x_cm, delta.y_cm, delta.z_cm), (31.0, 28.0, 5.0))
        assert gripper_action(1).state == "open"
        assert gripper_action(-1).state == "closed"
        print(f"camera adapters OK: {len(shapes)}; shape={shapes[0]}")
        print("absolute/delta/gripper action mappings OK")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
