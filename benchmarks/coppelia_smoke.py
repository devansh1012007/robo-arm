"""CoppeliaSim smoke check: build the default scene, capture one frame, verify the contract.

Mirrors ``benchmarks.smoke`` for the optional CoppeliaSim backend.  Run it against a running
CoppeliaSim Edu 4.10.0 rev0 (``python -m benchmarks.coppelia_smoke``); ``main(sim=...)`` also
accepts an already-built simulator, so the unit suite drives the same checks with a fake
remote client and no application.
"""
from __future__ import annotations

import argparse

import numpy as np

from roboarm.perception import BACKGROUND_SEGMENTATION_ID, perceive
from roboarm.settings import COPPELIA_ENGINES, COPPELIA_HOST_DEFAULT, COPPELIA_PORT_DEFAULT, coppelia_settings

HOST_DEFAULT = COPPELIA_HOST_DEFAULT
PORT_DEFAULT = COPPELIA_PORT_DEFAULT
ENGINES = COPPELIA_ENGINES


def main(sim=None, *, host: str | None = None, port: int | None = None, engine: str | None = None) -> dict:
    """Build (unless ``sim`` is given), capture once and assert the frame contract.

    Asserts the RGB/depth/segmentation shapes and dtypes, finite metric depth with the far
    plane as background, and that every decoded segmentation id is a scene object handle the
    backend knows (objects visible, background kept as ``16777215``).  Returns and prints a
    small summary; always closes a simulator it built itself.
    """
    owns_sim = sim is None
    if sim is None:
        from roboarm.backends.coppelia import CoppeliaTableSim   # lazy: no zmq import for --help

        cfg = coppelia_settings()
        sim = CoppeliaTableSim(
            host=cfg.host if host is None else host,
            port=cfg.port if port is None else port,
            engine=cfg.engine if engine is None else engine,
            auto_launch=cfg.auto_launch,
            coppelia_bin=cfg.coppelia_bin,
        )
    primary_exc: BaseException | None = None
    try:
        frame = sim.capture()
        rgb, depth, seg = frame.rgb, frame.depth_m, frame.segmentation_ids
        assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
        assert depth.shape == seg.shape == (240, 320)
        assert depth.dtype == np.float32 and seg.dtype == np.int32
        assert np.isfinite(depth).all()
        if frame.auxiliary_frames:
            assert frame.auxiliary_frames[0].rgb.shape == (240, 320, 3)
        known = set(sim._session.tree_objects(sim._session.sim.handle_scene))
        decoded = set(int(v) for v in np.unique(seg))
        assert decoded - {BACKGROUND_SEGMENTATION_ID} <= known, decoded - known   # every id is a known handle
        assert {int(o.body_id) for o in sim.objects} <= decoded                     # every object is visible
        # Background pixels (absent when the application's default floor fills the view) read as far.
        background = seg == BACKGROUND_SEGMENTATION_ID
        assert not background.any() or np.all(depth[background] >= frame.camera.far_m - 1e-6)
        observation = perceive(frame)
        estimates = {e.segmentation_id: e for e in observation.objects}
        perceived = []
        for obj in sim.objects:
            estimate = estimates.get(obj.body_id)
            perceived.append({"object_id": obj.object_id, "spawn_cm": [obj.spawn_x_cm, obj.spawn_y_cm],
                              "perceived_cm": None if estimate is None else [round(estimate.x_cm, 2), round(estimate.y_cm, 2)],
                              "perceived_height_cm": None if estimate is None else round(estimate.height_cm, 2)})
        summary = {
            "backend": sim.backend,
            "physics_engine": sim.physics_engine,
            "simulator_version": sim.simulator_version,
            "objects": [o.object_id for o in sim.objects],
            "decoded_handles": sorted(decoded),
            "depth_range_m": [float(depth.min()), float(depth.max())],
            "background_depth_m": float(depth[0, 0]),
            "perception": perceived,
        }
        print(f"CoppeliaSim backend: engine={summary['physics_engine']} version={summary['simulator_version']} "
              f"objects={summary['objects']}")
        print(f"frame OK: rgb={rgb.shape} depth={depth.shape} {depth.dtype} segmentation={seg.dtype} "
              f"decoded_handles={summary['decoded_handles']} depth_range_m={summary['depth_range_m']}")
        for item in perceived:
            print(f"perception: {item['object_id']} spawn_cm={item['spawn_cm']} perceived_cm={item['perceived_cm']} "
                  f"perceived_height_cm={item['perceived_height_cm']}")
        return summary
    except BaseException as exc:
        primary_exc = exc
        raise
    finally:
        if owns_sim:
            if primary_exc is not None:
                try:
                    sim.close()
                except Exception:
                    pass
            else:
                sim.close()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="CoppeliaSim backend smoke check (needs a running CoppeliaSim 4.10).")
    parser.add_argument("--host", default=None, help=f"ZMQ remote API host (default: ROBOARM_COPPELIA_HOST or {HOST_DEFAULT})")
    parser.add_argument("--port", type=int, default=None, help=f"ZMQ remote API port (default: ROBOARM_COPPELIA_PORT or {PORT_DEFAULT})")
    parser.add_argument("--engine", choices=ENGINES, default=None, help="physics engine (default: ROBOARM_COPPELIA_ENGINE or mujoco)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(**vars(_parse_args()))
