"""Load robot and gripper configuration files."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass
class RobotRuntimeConfig:
    backend: str = "aubo"
    ip: str = "192.168.1.199"
    port: int = 8899
    sdk_root: str = "third_party/aubo"
    base_linear_speed_m_s: float = 0.05


@dataclass
class GripperRuntimeConfig:
    port: str = "/dev/ttyUSB0"
    baudrate: int = 115200
    gripper_id: int = 1
    speed: int = 500
    max_width_m: float = 0.08


def _parse_scalar(value: str) -> Any:
    text = value.strip()
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text.strip("\"'")


def _load_simple_yaml(text: str) -> dict[str, Any]:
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
        parsed = _parse_scalar(value)
        if raw_line.startswith(" ") and current_section:
            section = data.setdefault(current_section, {})
            if not isinstance(section, dict):
                raise ValueError(f"section {current_section} cannot contain nested keys")
            section[key] = parsed
        else:
            current_section = None
            data[key] = parsed
    return data


def load_mapping(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError:
            data = _load_simple_yaml(text)
        else:
            data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config must contain a mapping: {p}")
    return data


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, data)
    if not isinstance(value, dict):
        raise ValueError(f"config section {name} must be a mapping")
    return value


def load_robot_config(path: str | Path | None) -> RobotRuntimeConfig:
    data = _section(load_mapping(path), "robot") if path else {}
    return RobotRuntimeConfig(
        backend=str(data.get("backend", data.get("type", "aubo"))),
        ip=str(data.get("ip", "192.168.1.199")),
        port=int(data.get("port", 8899)),
        sdk_root=str(data.get("sdk_root", "third_party/aubo")),
        base_linear_speed_m_s=float(data.get("base_linear_speed_m_s", data.get("linear_speed_m_s", 0.05))),
    )


def load_gripper_config(path: str | Path | None) -> GripperRuntimeConfig:
    data = _section(load_mapping(path), "gripper") if path else {}
    return GripperRuntimeConfig(
        port=str(data.get("port", "/dev/ttyUSB0")),
        baudrate=int(data.get("baudrate", 115200)),
        gripper_id=int(data.get("gripper_id", data.get("id", 1))),
        speed=int(data.get("speed", 500)),
        max_width_m=float(data.get("max_width_m", 0.08)),
    )


def apply_cli_overrides(args, robot: RobotRuntimeConfig, gripper: GripperRuntimeConfig) -> tuple[RobotRuntimeConfig, GripperRuntimeConfig]:
    if args.robot:
        robot.backend = args.robot
    if args.aubo_ip:
        robot.ip = args.aubo_ip
    if args.aubo_port is not None:
        robot.port = args.aubo_port
    if args.aubo_sdk_root:
        robot.sdk_root = args.aubo_sdk_root

    if args.gripper_port:
        gripper.port = args.gripper_port
    if args.gripper_baudrate is not None:
        gripper.baudrate = args.gripper_baudrate
    if args.gripper_id is not None:
        gripper.gripper_id = args.gripper_id
    if args.gripper_speed is not None:
        gripper.speed = args.gripper_speed
    if args.gripper_max_width_m is not None:
        gripper.max_width_m = args.gripper_max_width_m
    return robot, gripper
