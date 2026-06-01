"""Ubuntu deployment preflight checks for closed-loop AnyGrasp grasping."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from anygrasp_diagnostics import diagnose_anygrasp_sdk
from grasp_types import validate_transform
from hardware_config import load_gripper_config, load_robot_config


LEGACY_TCP_CANDIDATES = [
    "calibration/T_grasp_tcp_legacy_0512_1.npy",
    "calibration/T_grasp_tcp_legacy_auto_pose.npy",
]


def _check_path(path: str | Path, label: str) -> dict[str, Any]:
    p = Path(path)
    return {"label": label, "path": str(p), "exists": p.exists()}


def _check_import(module_name: str) -> dict[str, Any]:
    try:
        module = __import__(module_name)
    except Exception as exc:
        return {"module": module_name, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"module": module_name, "ok": True, "version": getattr(module, "__version__", None)}


def _check_transform(path: str | Path, label: str, *, required: bool) -> dict[str, Any]:
    p = Path(path)
    result = {"label": label, "path": str(p), "exists": p.exists(), "ok": False}
    if not p.exists():
        result["ok"] = not required
        result["reason"] = "missing"
        return result
    try:
        import numpy as np

        matrix = np.load(p) if p.suffix.lower() == ".npy" else np.loadtxt(p)
        validate_transform(matrix, label)
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    result["ok"] = True
    return result


def _check_legacy_tcp_candidates() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relative_path in LEGACY_TCP_CANDIDATES:
        path = PROJECT_ROOT / relative_path
        item = _check_transform(path, "T_grasp_tcp", required=False)
        metadata_path = path.with_suffix(".json")
        item["metadata_path"] = str(metadata_path)
        item["metadata_exists"] = metadata_path.exists()
        result[relative_path] = item
    return result


def _check_serial_port(port: str) -> dict[str, Any]:
    result = {"port": port, "exists": Path(port).exists(), "ok": False}
    if platform.system().lower() != "linux":
        result["ok"] = True
        result["reason"] = "not_linux"
        return result
    result["ok"] = result["exists"]
    if not result["ok"]:
        result["reason"] = "serial device path does not exist"
    return result


def _resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def _check_anygrasp_license(sdk_root: Path, *, enabled: bool, timeout_s: float = 10.0) -> dict[str, Any]:
    checker = sdk_root / "license_registration" / "license_checker"
    cfg = sdk_root / "grasp_detection" / "license" / "licenseCfg.json"
    result: dict[str, Any] = {
        "enabled": enabled,
        "checker": str(checker),
        "license_cfg": str(cfg),
        "checker_exists": checker.exists(),
        "license_cfg_exists": cfg.exists(),
        "ok": False,
    }
    if not enabled:
        result["reason"] = "not_requested"
        return result
    if platform.system().lower() != "linux":
        result["reason"] = "license_checker is a Linux executable; skipped outside Linux"
        return result
    if not checker.exists():
        result["reason"] = "license_checker missing"
        return result
    if not cfg.exists():
        result["reason"] = "licenseCfg.json missing"
        return result
    try:
        proc = subprocess.run(
            [str(checker), "-c", str(cfg)],
            cwd=str(checker.parent),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except PermissionError as exc:
        result["reason"] = f"PermissionError: {exc}; run chmod +x on license_checker"
        return result
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update(
        {
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "ok": proc.returncode == 0,
        }
    )
    if not result["ok"]:
        result["reason"] = "license_checker returned non-zero"
    return result


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    robot = load_robot_config(args.robot_config)
    gripper = load_gripper_config(args.gripper_config)
    sdk_root = _resolve_project_path(args.sdk_root)
    checkpoint_path = _resolve_project_path(args.checkpoint_path)
    sdk_report = diagnose_anygrasp_sdk(sdk_root, checkpoint_path)
    aubo_root = Path(args.aubo_sdk_root or robot.sdk_root)
    if not aubo_root.is_absolute():
        aubo_root = PROJECT_ROOT / aubo_root
    check_license = bool(getattr(args, "check_license", False))
    license_report = _check_anygrasp_license(sdk_root, enabled=check_license)

    report: dict[str, Any] = {
        "platform": {
            "system": platform.system(),
            "platform": platform.platform(),
            "python": sys.version.splitlines()[0],
        },
        "project_root": str(PROJECT_ROOT),
        "anygrasp": sdk_report,
        "anygrasp_license": license_report,
        "imports": {
            name: _check_import(name)
            for name in ["numpy", "cv2", "open3d", "pyrealsense2", "serial"]
        },
        "robot": {
            "config": robot.__dict__,
            "sdk_root": _check_path(aubo_root, "aubo_sdk_root"),
            "wrapper_files": {
                "Aubo.py": _check_path(aubo_root / "Aubo.py", "Aubo.py"),
                "utils.py": _check_path(aubo_root / "utils.py", "utils.py"),
                "robotcontrol.py": _check_path(aubo_root / "robotcontrol.py", "robotcontrol.py"),
                "liblog4cplus-1.2.so.5": _check_path(aubo_root / "liblog4cplus-1.2.so.5", "liblog4cplus-1.2.so.5"),
                "libprotobuf.so.9": _check_path(aubo_root / "libprotobuf.so.9", "libprotobuf.so.9"),
                "libpyauboi5.so": _check_path(aubo_root / "libpyauboi5.so", "libpyauboi5.so"),
            },
        },
        "gripper": {
            "config": gripper.__dict__,
            "serial_port": _check_serial_port(args.gripper_port or gripper.port),
        },
        "calibration": {
            "T_base_camera": _check_transform(args.T_base_camera, "T_base_camera", required=True),
            "T_grasp_tcp": _check_transform(args.T_grasp_tcp, "T_grasp_tcp", required=args.require_tcp),
            "legacy_T_grasp_tcp_candidates": _check_legacy_tcp_candidates(),
        },
    }

    blocking: list[str] = []
    if platform.system().lower() != "linux":
        blocking.append("not running on Linux/Ubuntu")
    if sdk_report["blocker_code"] != "I":
        blocking.append(f"AnyGrasp SDK: {sdk_report['blocker_code']} - {sdk_report['blocker_reason']}")
    if check_license and not license_report["ok"]:
        blocking.append(f"AnyGrasp license check failed: {license_report.get('reason', 'unknown')}")
    torch = sdk_report["dependencies"].get("torch", {})
    if torch.get("ok") and not torch.get("cuda_available"):
        blocking.append("torch CUDA is not available")
    if not report["imports"]["pyrealsense2"]["ok"]:
        blocking.append("pyrealsense2 import failed")
    if not report["imports"]["serial"]["ok"]:
        blocking.append("pyserial import failed as module serial")
    if not report["robot"]["sdk_root"]["exists"]:
        blocking.append(f"AUBO SDK root missing: {aubo_root}")
    for label, item in report["robot"]["wrapper_files"].items():
        if not item["exists"]:
            blocking.append(f"AUBO SDK file missing: {label}")
    if not report["gripper"]["serial_port"]["ok"]:
        blocking.append(f"gripper serial port missing: {report['gripper']['serial_port']['port']}")
    if not report["calibration"]["T_base_camera"]["ok"]:
        blocking.append("T_base_camera is missing or invalid")
    if args.require_tcp and not report["calibration"]["T_grasp_tcp"]["ok"]:
        blocking.append("T_grasp_tcp is missing or invalid")
    report["blocking_issues"] = blocking
    report["ready_for_execute"] = len(blocking) == 0
    return report


def format_report(report: dict[str, Any]) -> str:
    license_status = "OK" if report["anygrasp_license"]["ok"] else "FAIL"
    if not report["anygrasp_license"]["enabled"]:
        license_status = "SKIP"
    legacy_candidates = report["calibration"].get("legacy_T_grasp_tcp_candidates", {})
    valid_legacy = [
        name
        for name, item in legacy_candidates.items()
        if item.get("exists") and item.get("ok")
    ]
    lines = [
        "Ubuntu closed-loop preflight",
        f"platform: {report['platform']['platform']}",
        f"python: {report['platform']['python']}",
        f"project_root: {report['project_root']}",
        f"ready_for_execute: {report['ready_for_execute']}",
        f"anygrasp: {report['anygrasp']['blocker_code']} - {report['anygrasp']['blocker_reason']}",
        f"license_check: {license_status} {report['anygrasp_license'].get('reason', '')}",
        f"torch_cuda_available: {report['anygrasp']['dependencies'].get('torch', {}).get('cuda_available')}",
        "imports:",
    ]
    for name, item in report["imports"].items():
        lines.append(f"  {name}: {'OK' if item['ok'] else 'FAIL'} {item.get('error', '')}")
    lines.extend(
        [
            f"aubo_sdk_root: {report['robot']['sdk_root']['path']} exists={report['robot']['sdk_root']['exists']}",
            f"gripper_port: {report['gripper']['serial_port']['port']} exists={report['gripper']['serial_port']['exists']}",
            f"T_base_camera: {report['calibration']['T_base_camera']['path']} ok={report['calibration']['T_base_camera']['ok']}",
            f"T_grasp_tcp: {report['calibration']['T_grasp_tcp']['path']} ok={report['calibration']['T_grasp_tcp']['ok']}",
            f"legacy_T_grasp_tcp_candidates: {valid_legacy if valid_legacy else 'none'}",
        ]
    )
    if report["blocking_issues"]:
        lines.append("blocking_issues:")
        for issue in report["blocking_issues"]:
            lines.append(f"- {issue}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--robot-config", default="config/robot.yaml")
    parser.add_argument("--gripper-config", default="config/gripper.yaml")
    parser.add_argument("--aubo-sdk-root", default="")
    parser.add_argument("--gripper-port", default="")
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="calibration/T_grasp_tcp.npy")
    parser.add_argument("--require-tcp", action="store_true")
    parser.add_argument("--check-license", action="store_true", help="Run AnyGrasp license_checker -c on Linux.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = build_report(args)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0 if report["ready_for_execute"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
