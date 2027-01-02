"""Virtual camera backed by PyBullet's renderer for the live simulation state."""
import math
import time

import numpy as np

from ...constants import TABLE_Z_M, WORKSPACE_ORIGIN_M
from ...types import CameraFrame, CameraInfo


class BulletCamera:
    def __init__(self, client_id: int, *, width=320, height=240,
                 eye=(0.45, 0, 1.35), target=(0.45, 0, 0.55), fov_deg=60,
                 near_m=0.05, far_m=2.0,
                 table_z_m: float = TABLE_Z_M,
                 workspace_origin_m: tuple[float, float] = WORKSPACE_ORIGIN_M):
        if (
            isinstance(near_m, (bool, np.bool_))
            or isinstance(far_m, (bool, np.bool_))
            or not (math.isfinite(near_m) and math.isfinite(far_m) and 0 < near_m < far_m)
        ):
            raise ValueError(
                f"near_m and far_m must be finite with 0 < near_m < far_m "
                f"(got near_m={near_m!r}, far_m={far_m!r})"
            )
        if (
            isinstance(fov_deg, (bool, np.bool_))
            or not (math.isfinite(fov_deg) and 0 < fov_deg < 180)
        ):
            raise ValueError(
                f"fov_deg must be finite with 0 < fov_deg < 180 (got fov_deg={fov_deg!r})"
            )
        import pybullet as p
        self.p, self.client = p, client_id
        self.width, self.height = width, height
        self.near_m, self.far_m = near_m, far_m
        view = p.computeViewMatrix(eye, target, (0, 1, 0))
        projection = p.computeProjectionMatrixFOV(fov_deg, width / height, near_m, far_m)
        self.info = CameraInfo(width, height, near_m, far_m, tuple(view), tuple(projection), tuple(eye), tuple(target), fov_deg, table_z_m, workspace_origin_m)
        self.frame_id = 0

    def set_pose(self, eye, target, up=(0, 1, 0)) -> None:
        """Update camera extrinsics while preserving its calibrated intrinsics."""
        view = self.p.computeViewMatrix(eye, target, up)
        self.info = CameraInfo(
            self.info.width,
            self.info.height,
            self.info.near_m,
            self.info.far_m,
            tuple(view),
            self.info.projection_matrix,
            tuple(eye),
            tuple(target),
            self.info.fov_deg,
            self.info.table_z_m,
            self.info.workspace_origin_m,
        )

    def capture(self) -> CameraFrame:
        p = self.p
        result = p.getCameraImage(self.width, self.height, self.info.view_matrix,
            self.info.projection_matrix, renderer=p.ER_TINY_RENDERER,
            flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            physicsClientId=self.client)
        rgb = np.asarray(result[2], dtype=np.uint8).reshape(self.height, self.width, 4)[:, :, :3].copy()
        zbuf = np.asarray(result[3], dtype=np.float32).reshape(self.height, self.width)
        segmentation = np.asarray(result[4], dtype=np.int32).reshape(self.height, self.width).copy()
        n, f = self.near_m, self.far_m
        # OpenGL depth buffer to positive camera-space Z in metres.
        depth = (f * n / (f - (f - n) * zbuf)).astype(np.float32)
        self.frame_id += 1
        return CameraFrame(self.frame_id, time.time(), rgb, depth, segmentation, self.info)
