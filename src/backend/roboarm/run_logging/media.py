"""Media persistence for run artifacts: PNG encoding, hashes, sensor arrays.

Domain-independent: callers pass numpy arrays (or array-likes); this module
owns PNG encoding (stdlib, same bytes ``roboarm.intent`` produces for the
same RGB array), sha256 references, and ``.npz`` sensor bundles.
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np


def encode_png(rgb: Any) -> bytes:
    """Encode uint8 RGB pixels as PNG using stdlib only."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected an HxWx3 RGB array, got shape {arr.shape}")
    arr = np.ascontiguousarray(arr[:, :, :3])
    h, w = arr.shape[0], arr.shape[1]
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_png(path: str | Path, rgb: Any) -> dict[str, Any]:
    """Write ``rgb`` as a PNG at ``path``; return its reference metadata."""
    data = encode_png(rgb)
    Path(path).write_bytes(data)
    arr = np.asarray(rgb)
    return {
        "width_px": int(arr.shape[1]) if arr.ndim >= 2 else None,
        "height_px": int(arr.shape[0]) if arr.ndim >= 1 else None,
        "png_byte_length": len(data),
        "sha256": sha256_hex(data),
    }


def save_sensor_npz(path: str | Path, arrays: dict[str, Any]) -> None:
    """Write a sensor bundle; raises on failure (callers record the error)."""
    converted: dict[str, Any] = {}
    for key, value in arrays.items():
        arr = np.asarray(value)
        if key.endswith("rgb"):
            converted[key] = arr.astype(np.uint8) if arr.dtype != np.uint8 else arr
        elif key.endswith("depth_m"):
            converted[key] = arr.astype(np.float32)
        else:
            converted[key] = arr.astype(np.int32)
    np.savez_compressed(path, **converted)
