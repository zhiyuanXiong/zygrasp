"""Hardware smoke checks for Ubuntu bringup.

This module is intentionally narrower than the closed-loop runner. It lets an
operator verify AUBO connectivity and EG2-4C serial feedback before asking the
system to run AnyGrasp candidates or robot motion.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from aubo_driver import AuboConfig, AuboDriver
from hardware_config import apply_cli_overrides, load_gripper_config, load_robot_config
from inspire_gripper_driver import InspireSerialGripper
from safety_guard import check_pose_safety, check_speed_scale, load_safety_config


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _emit_report(args: argparse.Namespace, report: dict) -> None:
    text = json.dumps(report, indent=2, default=_json_default)
    print(text)
    if args.report_json:
        output = _project_path(args.report_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


def _load_effective_configs(args: argparse.Namespace):
    robot = load_robot_config(args.robot_config)
    gripper = load_gripper_config(args.gripper_config)
    return apply_cli_overrides(args, robot, gripper)


def _require_execute(args: argparse.Namespace, action: str) -> None:
    if args.execute and not args.confirm_real_hardware:
        raise ValueError(f"{action} with --execute requires --confirm-real-hardware")


def _require_gripper_motion_confirmation(args: argparse.Namespace, action: str) -> None:
    _require_execute(args, action)
    if args.execute and not args.confirm_gripper_motion:
        raise ValueError(f"{action} with --execute requires --confirm-gripper-motion")


def _require_aubo_motion_confirmation(args: argparse.Namespace, action: str) -> None:
    _require_execute(args, action)
    if args.execute and not args.confirm_aubo_motion:
        raise ValueError(f"{action} with --execute requires --confirm-aubo-motion")


def _parse_xyz(text: str) -> np.ndarray:
    values = [item.strip() for item in text.split(",") if item.strip()]
    if len(values) != 3:
        raise ValueError("--aubo-safe-point must be 'x,y,z' in meters")
    return np.array([float(item) for item in values], dtype=float)


def _build_aubo(robot_config, *, dry_run: bool, speed_scale: float) -> AuboDriver:
    if robot_config.backend != "aubo":
        raise ValueError(f"AUBO smoke checks require robot backend 'aubo', got {robot_config.backend!r}")
    return AuboDriver(
        config=AuboConfig(
            ip=robot_config.ip,
            port=robot_config.port,
            sdk_root=Path(robot_config.sdk_root),
            linear_speed_m_s=robot_config.base_linear_speed_m_s * speed_scale,
        ),
        dry_run=dry_run,
    )


def _build_gripper(gripper_config, *, dry_run: bool) -> InspireSerialGripper:
    return InspireSerialGripper(
        port=gripper_config.port,
        baudrate=gripper_config.baudrate,
        gripper_id=gripper_config.gripper_id,
        dry_run=dry_run,
    )


def run(args: argparse.Namespace) -> int:
    robot_config, gripper_config = _load_effective_configs(args)
    dry_run = not args.execute
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "action": args.action,
        "ok": True,
        "execute": bool(args.execute),
        "confirm_real_hardware": bool(args.confirm_real_hardware),
        "confirm_aubo_motion": bool(args.confirm_aubo_motion),
        "confirm_gripper_motion": bool(args.confirm_gripper_motion),
        "dry_run": dry_run,
        "robot_config": robot_config.__dict__,
        "gripper_config": gripper_config.__dict__,
    }

    if args.action == "summary":
        _emit_report(args, report)
        return 0

    if args.action == "aubo-state":
        _require_execute(args, args.action)
        driver = _build_aubo(robot_config, dry_run=dry_run, speed_scale=args.speed_scale)
        driver.connect()
        pose = driver.get_current_pose()
        report["aubo"] = {
            "connected": bool(args.execute),
            "pose_matrix": None if pose is None else np.asarray(pose, dtype=float),
        }
        _emit_report(args, report)
        return 0

    if args.action == "aubo-safe-point":
        _require_aubo_motion_confirmation(args, args.action)
        target_xyz = _parse_xyz(args.aubo_safe_point)
        safety_config = load_safety_config(args.workspace_config)
        speed_result = check_speed_scale(args.speed_scale, safety_config)
        speed_result.require_ok()

        driver = _build_aubo(robot_config, dry_run=dry_run, speed_scale=args.speed_scale)
        driver.connect()
        current_pose = driver.get_current_pose()
        if current_pose is None:
            if args.execute:
                raise RuntimeError("aubo-safe-point requires a live current pose before motion")
            target_pose = np.eye(4)
        else:
            target_pose = np.asarray(current_pose, dtype=float).copy()
        target_pose[:3, 3] = target_xyz
        safety_result = check_pose_safety(target_pose, safety_config, label="aubo-safe-point")
        safety_result.require_ok()
        driver.move_linear(target_pose, label="aubo-safe-point")
        report["aubo"] = {
            "connected": bool(args.execute),
            "current_pose_matrix": None if current_pose is None else np.asarray(current_pose, dtype=float),
        }
        report["aubo_motion"] = {
            "command": "move_linear",
            "target_xyz_m": target_xyz,
            "target_pose_matrix": target_pose,
            "speed_scale": args.speed_scale,
            "safety_ok": safety_result.ok,
            "safety_reasons": safety_result.reasons,
        }
        _emit_report(args, report)
        return 0

    gripper = _build_gripper(gripper_config, dry_run=dry_run)
    if args.action == "gripper-state":
        _require_execute(args, args.action)
        if dry_run:
            gripper.get_state()
            report["gripper_state"] = {"read": False, "reason": "dry-run"}
        else:
            state = gripper.read_state()
            report["gripper_state"] = state.to_dict()
        _emit_report(args, report)
        return 0

    if args.action == "gripper-open":
        _require_gripper_motion_confirmation(args, args.action)
        gripper.open(speed=gripper_config.speed)
        report["gripper_action"] = {"command": "open", "speed": gripper_config.speed}
        _emit_report(args, report)
        return 0

    if args.action == "gripper-close":
        _require_gripper_motion_confirmation(args, args.action)
        gripper.close(speed=gripper_config.speed, power=args.gripper_power, hold=False)
        report["gripper_action"] = {"command": "close", "speed": gripper_config.speed, "power": args.gripper_power}
        _emit_report(args, report)
        return 0

    if args.action == "gripper-hold":
        _require_gripper_motion_confirmation(args, args.action)
        gripper.close(speed=gripper_config.speed, power=args.gripper_power, hold=True)
        report["gripper_action"] = {"command": "hold", "speed": gripper_config.speed, "power": args.gripper_power}
        _emit_report(args, report)
        return 0

    if args.action == "gripper-move":
        _require_gripper_motion_confirmation(args, args.action)
        gripper.move_to(args.gripper_target)
        report["gripper_action"] = {"command": "move", "target": args.gripper_target}
        _emit_report(args, report)
        return 0

    raise ValueError(f"unsupported smoke action: {args.action}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ubuntu hardware smoke checks. Default mode is dry-run.")
    parser.add_argument(
        "action",
        choices=[
            "summary",
            "aubo-state",
            "aubo-safe-point",
            "gripper-state",
            "gripper-open",
            "gripper-close",
            "gripper-hold",
            "gripper-move",
        ],
        nargs="?",
        default="summary",
    )
    parser.add_argument("--execute", action="store_true", help="Open hardware connections or send serial packets.")
    parser.add_argument("--confirm-real-hardware", action="store_true")
    parser.add_argument("--confirm-aubo-motion", action="store_true")
    parser.add_argument("--confirm-gripper-motion", action="store_true")
    parser.add_argument("--report-json", default="", help="Write the smoke report JSON to this path.")
    parser.add_argument("--robot-config", default="config/robot.yaml")
    parser.add_argument("--gripper-config", default="config/gripper.yaml")
    parser.add_argument("--workspace-config", default="config/grasp_safety.yaml")
    parser.add_argument("--robot", choices=["aubo", "stub"], default=None)
    parser.add_argument("--aubo-ip", default="")
    parser.add_argument("--aubo-port", type=int, default=None)
    parser.add_argument("--aubo-sdk-root", default="")
    parser.add_argument("--aubo-safe-point", default="", help="Safe TCP target as x,y,z in meters.")
    parser.add_argument("--speed-scale", type=float, default=0.20)
    parser.add_argument("--gripper-port", default="")
    parser.add_argument("--gripper-baudrate", type=int, default=None)
    parser.add_argument("--gripper-id", type=int, default=None)
    parser.add_argument("--gripper-speed", type=int, default=None)
    parser.add_argument("--gripper-max-width-m", type=float, default=None)
    parser.add_argument("--gripper-power", type=int, default=400)
    parser.add_argument("--gripper-target", type=int, default=500)
    return parser


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
