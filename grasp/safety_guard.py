"""Safety checks and simple Cartesian path generation for grasp execution."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from grasp_types import GraspCandidate, validate_transform


@dataclass
class SafetyConfig:
    workspace_bounds: tuple[float, float, float, float, float, float] = (0.10, 0.70, -0.35, 0.35, 0.05, 0.80)
    minimum_tcp_height_m: float = 0.08
    tcp_z_axis_min_dot_base_z: float = -1.0
    tcp_z_axis_max_dot_base_z: float = 1.0
    pre_grasp_offset_m: float = 0.10
    lift_distance_m: float = 0.08
    retreat_distance_m: float = 0.10
    maximum_speed_scale: float = 0.25


@dataclass
class SafetyResult:
    ok: bool
    reasons: list[str]

    def require_ok(self) -> None:
        if not self.ok:
            raise ValueError("; ".join(self.reasons))


@dataclass
class PlannedPath:
    pre_grasp: np.ndarray
    grasp: np.ndarray
    lift: np.ndarray
    retreat: np.ndarray

    def as_labeled_steps(self) -> list[tuple[str, np.ndarray]]:
        return [
            ("pre-grasp", self.pre_grasp),
            ("grasp", self.grasp),
            ("lift", self.lift),
            ("retreat", self.retreat),
        ]


def _load_yaml_or_json(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError:
        return _load_simple_yaml(text)
    data = yaml.safe_load(text)
    return data or {}


def _load_simple_yaml(text: str) -> dict[str, Any]:
    """Parse the small config/grasp_safety.yaml shape without PyYAML."""
    data: dict[str, Any] = {}
    current_section: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw_line.startswith(" ") and line.endswith(":"):
            current_section = line[:-1].strip()
            data[current_section] = {}
            continue
        if ":" not in line:
            continue
        key, value = [part.strip() for part in line.split(":", 1)]
        parsed: Any
        if value.startswith("[") and value.endswith("]"):
            parsed = [float(item.strip()) for item in value[1:-1].split(",") if item.strip()]
        else:
            try:
                parsed = float(value)
            except ValueError:
                parsed = value
        if raw_line.startswith(" ") and current_section:
            section = data.setdefault(current_section, {})
            if not isinstance(section, dict):
                raise ValueError(f"section {current_section} cannot contain nested keys")
            section[key] = parsed
        else:
            current_section = None
            data[key] = parsed
    return data


def load_safety_config(path: str | Path | None = None) -> SafetyConfig:
    if not path:
        return SafetyConfig()
    data = _load_yaml_or_json(Path(path))
    bounds = data.get("workspace_bounds", data.get("workspace", SafetyConfig.workspace_bounds))
    if isinstance(bounds, dict):
        bounds = (
            bounds["xmin"],
            bounds["xmax"],
            bounds["ymin"],
            bounds["ymax"],
            bounds["zmin"],
            bounds["zmax"],
        )
    return SafetyConfig(
        workspace_bounds=tuple(float(x) for x in bounds),
        minimum_tcp_height_m=float(data.get("minimum_tcp_height_m", data.get("minimum_height_m", 0.08))),
        tcp_z_axis_min_dot_base_z=float(data.get("tcp_z_axis_min_dot_base_z", -1.0)),
        tcp_z_axis_max_dot_base_z=float(data.get("tcp_z_axis_max_dot_base_z", 1.0)),
        pre_grasp_offset_m=float(data.get("pre_grasp_offset_m", 0.10)),
        lift_distance_m=float(data.get("lift_distance_m", 0.08)),
        retreat_distance_m=float(data.get("retreat_distance_m", 0.10)),
        maximum_speed_scale=float(data.get("maximum_speed_scale", 0.25)),
    )


def check_pose_safety(T_base_tcp: np.ndarray, config: SafetyConfig, label: str = "pose") -> SafetyResult:
    reasons: list[str] = []
    try:
        T = validate_transform(T_base_tcp, label)
    except ValueError as exc:
        return SafetyResult(False, [str(exc)])

    xmin, xmax, ymin, ymax, zmin, zmax = config.workspace_bounds
    x, y, z = T[:3, 3]
    if not (xmin <= x <= xmax):
        reasons.append(f"{label} x={x:.4f} outside [{xmin:.4f}, {xmax:.4f}]")
    if not (ymin <= y <= ymax):
        reasons.append(f"{label} y={y:.4f} outside [{ymin:.4f}, {ymax:.4f}]")
    if not (zmin <= z <= zmax):
        reasons.append(f"{label} z={z:.4f} outside [{zmin:.4f}, {zmax:.4f}]")
    if z < config.minimum_tcp_height_m:
        reasons.append(f"{label} z={z:.4f} below minimum_tcp_height_m={config.minimum_tcp_height_m:.4f}")
    tcp_z_dot_base_z = float(np.dot(T[:3, 2], np.array([0.0, 0.0, 1.0])))
    if tcp_z_dot_base_z < config.tcp_z_axis_min_dot_base_z:
        reasons.append(
            f"{label} tcp_z_axis_dot_base_z={tcp_z_dot_base_z:.4f} below "
            f"{config.tcp_z_axis_min_dot_base_z:.4f}"
        )
    if tcp_z_dot_base_z > config.tcp_z_axis_max_dot_base_z:
        reasons.append(
            f"{label} tcp_z_axis_dot_base_z={tcp_z_dot_base_z:.4f} above "
            f"{config.tcp_z_axis_max_dot_base_z:.4f}"
        )
    return SafetyResult(not reasons, reasons)


def check_speed_scale(speed_scale: float, config: SafetyConfig) -> SafetyResult:
    if speed_scale <= 0:
        return SafetyResult(False, [f"speed_scale must be positive, got {speed_scale}"])
    if speed_scale > config.maximum_speed_scale:
        return SafetyResult(
            False,
            [f"speed_scale={speed_scale:.4f} exceeds maximum_speed_scale={config.maximum_speed_scale:.4f}"],
        )
    return SafetyResult(True, [])


def make_pre_grasp(T_base_tcp: np.ndarray, offset_m: float) -> np.ndarray:
    T = validate_transform(T_base_tcp, "T_base_tcp").copy()
    approach_axis_base = T[:3, 2]
    T[:3, 3] = T[:3, 3] - float(offset_m) * approach_axis_base
    return T


def make_lift(T_base_tcp: np.ndarray, distance_m: float) -> np.ndarray:
    T = validate_transform(T_base_tcp, "T_base_tcp").copy()
    T[2, 3] += float(distance_m)
    return T


def plan_path(T_base_tcp: np.ndarray, config: SafetyConfig) -> PlannedPath:
    grasp = validate_transform(T_base_tcp, "T_base_tcp")
    pre_grasp = make_pre_grasp(grasp, config.pre_grasp_offset_m)
    lift = make_lift(grasp, config.lift_distance_m)
    retreat = make_pre_grasp(lift, config.retreat_distance_m)
    return PlannedPath(pre_grasp=pre_grasp, grasp=grasp, lift=lift, retreat=retreat)


def check_path_safety(path: PlannedPath, config: SafetyConfig) -> SafetyResult:
    reasons: list[str] = []
    for label, pose in path.as_labeled_steps():
        result = check_pose_safety(pose, config, label=label)
        reasons.extend(result.reasons)
    return SafetyResult(not reasons, reasons)


def filter_candidates(
    candidates: list[GraspCandidate],
    *,
    T_base_camera: np.ndarray,
    T_grasp_tcp: np.ndarray,
    config: SafetyConfig,
) -> list[tuple[GraspCandidate, np.ndarray, PlannedPath]]:
    kept: list[tuple[GraspCandidate, np.ndarray, PlannedPath]] = []
    for candidate in candidates:
        if candidate.collision_free is False:
            continue
        T_base_tcp = T_base_camera @ candidate.T_camera_grasp @ T_grasp_tcp
        path = plan_path(T_base_tcp, config)
        if check_path_safety(path, config).ok:
            kept.append((candidate, T_base_tcp, path))
    return kept
