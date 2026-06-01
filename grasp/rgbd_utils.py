"""RGB-D loading and point-cloud conversion helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int | None
    height: int | None
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float
    source: str = "unknown"

    @property
    def depth_to_meter_divisor(self) -> float:
        if self.depth_scale <= 0:
            raise ValueError(f"depth_scale must be positive, got {self.depth_scale}")
        return 1.0 / self.depth_scale

    def to_metadata(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "depth_scale": self.depth_scale,
            "source": self.source,
        }


def official_example_intrinsics() -> CameraIntrinsics:
    """Intrinsics used by official AnyGrasp detection demo.py."""
    return CameraIntrinsics(
        width=None,
        height=None,
        fx=927.17,
        fy=927.37,
        cx=651.32,
        cy=349.62,
        depth_scale=0.001,
        source="official_anygrasp_demo_default",
    )


def _number(data: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in data and data[key] is not None:
            return float(data[key])
    return None


def load_intrinsics(path: str | Path | None) -> CameraIntrinsics:
    if not path:
        return official_example_intrinsics()
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    cam_k = data.get("cam_K")
    if cam_k is not None and len(cam_k) == 9:
        fx = float(cam_k[0])
        fy = float(cam_k[4])
        cx = float(cam_k[2])
        cy = float(cam_k[5])
    else:
        fx_value = _number(data, "fx")
        fy_value = _number(data, "fy")
        cx_value = _number(data, "cx", "ppx")
        cy_value = _number(data, "cy", "ppy")
        if fx_value is None or fy_value is None or cx_value is None or cy_value is None:
            raise ValueError(f"intrinsics file is missing fx/fy/cx/cy or cam_K: {p}")
        fx, fy, cx, cy = fx_value, fy_value, cx_value, cy_value

    depth_scale = _number(data, "depth_scale")
    if depth_scale is None:
        depth_scale = 0.001

    return CameraIntrinsics(
        width=int(data["width"]) if data.get("width") is not None else None,
        height=int(data["height"]) if data.get("height") is not None else None,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        depth_scale=float(depth_scale),
        source=str(p),
    )


def load_color(path: str | Path) -> np.ndarray:
    color = np.asarray(Image.open(path), dtype=np.float32)
    if color.ndim == 2:
        color = np.repeat(color[:, :, None], 3, axis=2)
    if color.ndim != 3 or color.shape[2] < 3:
        raise ValueError(f"color image must be HxWx3, got shape {color.shape}")
    return color[:, :, :3] / 255.0


def load_depth(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        depth = np.load(p)
    else:
        depth = np.asarray(Image.open(p))
    if depth.ndim != 2:
        raise ValueError(f"depth image must be HxW, got shape {depth.shape}")
    return depth


def rgbd_to_points(
    color_path: str | Path,
    depth_path: str | Path,
    intrinsics_path: str | Path | None = None,
    *,
    z_min_m: float = 0.0,
    z_max_m: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, CameraIntrinsics, dict[str, Any]]:
    colors_image = load_color(color_path)
    depth = load_depth(depth_path)
    if colors_image.shape[:2] != depth.shape[:2]:
        raise ValueError(f"color/depth shape mismatch: {colors_image.shape[:2]} vs {depth.shape[:2]}")

    intr = load_intrinsics(intrinsics_path)
    if intr.width is not None and intr.width != depth.shape[1]:
        raise ValueError(f"intrinsics width={intr.width} does not match depth width={depth.shape[1]}")
    if intr.height is not None and intr.height != depth.shape[0]:
        raise ValueError(f"intrinsics height={intr.height} does not match depth height={depth.shape[0]}")

    xmap, ymap = np.meshgrid(np.arange(depth.shape[1], dtype=np.float32), np.arange(depth.shape[0], dtype=np.float32))
    points_z = depth.astype(np.float32) * intr.depth_scale
    points_x = (xmap - intr.cx) / intr.fx * points_z
    points_y = (ymap - intr.cy) / intr.fy * points_z
    points = np.stack([points_x, points_y, points_z], axis=-1)
    mask = (points_z > float(z_min_m)) & (points_z < float(z_max_m))

    points_flat = points[mask].astype(np.float32)
    colors_flat = colors_image[mask].astype(np.float32)
    metadata = {
        "depth_shape": list(depth.shape),
        "color_shape": list(colors_image.shape),
        "valid_point_count": int(points_flat.shape[0]),
        "z_min_m": float(z_min_m),
        "z_max_m": float(z_max_m),
        "intrinsics": intr.to_metadata(),
    }
    if points_flat.size == 0:
        raise ValueError("RGB-D input produced an empty point cloud")
    return points_flat, colors_flat, intr, metadata
