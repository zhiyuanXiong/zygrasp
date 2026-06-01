"""Check whether this tree is ready to copy to Ubuntu 20.04."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import stat
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from anygrasp_diagnostics import diagnose_anygrasp_sdk
from grasp_types import validate_transform
from hardware_config import load_gripper_config, load_robot_config


REQUIRED_FILES = [
    "scripts/setup_ubuntu20_anygrasp.sh",
    "scripts/run_ubuntu_closed_loop.sh",
    "requirements-ubuntu20-anygrasp.txt",
    "calibration/legacy_tcp_from_grasp.py",
    "grasp/run_closed_loop_grasp.py",
    "grasp/run_anygrasp_inference.py",
    "grasp/realsense_capture.py",
    "grasp/hardware_smoke.py",
    "grasp/linux_preflight.py",
    "scripts/collect_ubuntu_diagnostics.py",
    "scripts/check_anygrasp_official_demo.py",
    "scripts/create_ubuntu_deploy_package.py",
    "scripts/visualize_candidate_package.py",
    "scripts/review_calibration.py",
    "scripts/review_candidate_package.py",
    "scripts/first_grasp_status.py",
    "scripts/run_ubuntu_bringup_sequence.py",
    "scripts/check_pre_execute_gate.py",
    "grasp/providers/anygrasp_provider.py",
    "grasp/success_detection.py",
    "grasp/aubo_driver.py",
    "grasp/inspire_gripper_driver.py",
    "config/robot.yaml",
    "config/gripper.yaml",
    "config/grasp_safety.yaml",
    "docs/first_grasp_runbook.md",
    "docs/ubuntu20_deployment.md",
    "docs/hardware_bringup_checklist.md",
]

ANYGRASP_FILES = [
    "third_party/anygrasp_sdk/README.md",
    "third_party/anygrasp_sdk/grasp_detection/demo.py",
    "third_party/anygrasp_sdk/grasp_detection/gsnet.so",
    "third_party/anygrasp_sdk/grasp_detection/lib_cxx.so",
    "third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar",
    "third_party/anygrasp_sdk/grasp_detection/license/licenseCfg.json",
    "third_party/anygrasp_sdk/grasp_tracking/tracker.so",
    "third_party/anygrasp_sdk/grasp_tracking/lib_cxx.so",
    "third_party/anygrasp_sdk/grasp_tracking/log/checkpoint_tracking.tar",
    "third_party/anygrasp_sdk/grasp_tracking/license/licenseCfg.json",
    "third_party/anygrasp_sdk/license_registration/license_checker",
    "third_party/anygrasp_sdk/pointnet2",
]

AUBO_FILES = [
    "third_party/aubo/Aubo.py",
    "third_party/aubo/utils.py",
    "third_party/aubo/robotcontrol.py",
    "third_party/aubo/libpyauboi5.so",
    "third_party/aubo/liblog4cplus-1.2.so.5",
    "third_party/aubo/libprotobuf.so.9",
]

LEGACY_TCP_CANDIDATES = [
    "calibration/T_grasp_tcp_legacy_0512_1.npy",
    "calibration/T_grasp_tcp_legacy_auto_pose.npy",
]


def _path_report(relative_path: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative_path
    result = {
        "path": relative_path,
        "absolute": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "is_dir": path.is_dir(),
        "size": path.stat().st_size if path.exists() and path.is_file() else None,
    }
    if path.exists():
        result["executable_bit"] = bool(path.stat().st_mode & stat.S_IXUSR)
    return result


def _check_paths(paths: list[str]) -> dict[str, dict[str, Any]]:
    return {path: _path_report(path) for path in paths}


def _missing(path_report: dict[str, dict[str, Any]]) -> list[str]:
    return [name for name, report in path_report.items() if not report["exists"]]


def _check_transform_file(path: Path, label: str, *, required: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": label,
        "path": str(path),
        "exists": path.exists(),
        "required": required,
        "ok": False,
    }
    if not path.exists():
        result["ok"] = not required
        result["reason"] = "missing"
        return result
    try:
        import numpy as np

        matrix = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path)
        validate_transform(matrix, label)
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    result["ok"] = True
    return result


def _check_legacy_tcp_candidates() -> dict[str, dict[str, Any]]:
    candidates: dict[str, dict[str, Any]] = {}
    for relative_path in LEGACY_TCP_CANDIDATES:
        path = PROJECT_ROOT / relative_path
        item = _check_transform_file(path, "T_grasp_tcp", required=False)
        metadata_path = path.with_suffix(".json")
        item["metadata_path"] = str(metadata_path)
        item["metadata_exists"] = metadata_path.exists()
        candidates[relative_path] = item
    return candidates


def _script_entry_checks() -> dict[str, bool]:
    script = (PROJECT_ROOT / "scripts" / "run_ubuntu_closed_loop.sh").read_text(encoding="utf-8")
    return {
        "preflight": "preflight)" in script,
        "diagnostics": "diagnostics)" in script,
        "first_status": "first-status)" in script,
        "package": "package)" in script,
        "bringup": "bringup)" in script,
        "pre_execute": "pre-execute)" in script,
        "official_demo": "official-demo)" in script,
        "visualize_candidates": "visualize-candidates)" in script,
        "review_calibration": "review-calibration)" in script,
        "review_candidates": "review-candidates)" in script,
        "example_infer": "example-infer)" in script,
        "example_plan": "example-plan)" in script,
        "example_dry_run": "example-dry-run)" in script,
        "hardware_summary": "hardware-summary)" in script,
        "aubo_state": "aubo-state)" in script,
        "aubo_safe_point": "aubo-safe-point)" in script,
        "gripper_state": "gripper-state)" in script,
        "dry_run": "dry-run)" in script,
        "legacy_tcp": "legacy-tcp)" in script,
        "staged_execution": "plan-only)" in script and "pre-grasp|approach|empty-path)" in script,
        "execute": "execute)" in script,
        "execution_stage_arg": "--execution-stage" in script,
        "execute_uses_gripper_state_default": '--verifier "${EXECUTE_VERIFIER:-gripper_state}"' in script,
        "execute_requires_tcp": '--T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}"' in script,
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    required = _check_paths(REQUIRED_FILES)
    anygrasp = _check_paths(ANYGRASP_FILES)
    aubo = _check_paths(AUBO_FILES)
    sdk_report = diagnose_anygrasp_sdk(
        PROJECT_ROOT / args.sdk_root,
        PROJECT_ROOT / args.checkpoint_path,
    )
    robot_config = load_robot_config(PROJECT_ROOT / args.robot_config)
    gripper_config = load_gripper_config(PROJECT_ROOT / args.gripper_config)
    calibration = {
        "T_base_camera": _check_transform_file(PROJECT_ROOT / args.T_base_camera, "T_base_camera", required=True),
        "T_grasp_tcp": _check_transform_file(PROJECT_ROOT / args.T_grasp_tcp, "T_grasp_tcp", required=False),
        "legacy_T_grasp_tcp_candidates": _check_legacy_tcp_candidates(),
    }
    script_entries = _script_entry_checks()

    dry_run_blockers: list[str] = []
    execute_blockers: list[str] = []
    for label, paths in [("required", required), ("anygrasp", anygrasp), ("aubo", aubo)]:
        missing = _missing(paths)
        for path in missing:
            message = f"{label} file missing: {path}"
            dry_run_blockers.append(message)
            execute_blockers.append(message)
    # Copy readiness is about whether the Ubuntu package contains the required
    # files. Runtime/environment blockers such as Windows not importing Linux
    # .so files belong to linux_preflight.py after the copy.
    if not calibration["T_base_camera"]["ok"]:
        issue = "T_base_camera is missing or invalid"
        dry_run_blockers.append(issue)
        execute_blockers.append(issue)
    if not calibration["T_grasp_tcp"]["exists"] or not calibration["T_grasp_tcp"]["ok"]:
        execute_blockers.append("T_grasp_tcp is missing or invalid for real execute")
    for name, ok in script_entries.items():
        if not ok:
            issue = f"Ubuntu runner entry/check missing: {name}"
            dry_run_blockers.append(issue)
            execute_blockers.append(issue)

    report = {
        "project_root": str(PROJECT_ROOT),
        "required_files": required,
        "anygrasp_files": anygrasp,
        "aubo_files": aubo,
        "anygrasp_static": {
            "blocker_code": sdk_report["blocker_code"],
            "blocker_reason": sdk_report["blocker_reason"],
        },
        "robot_config": robot_config.__dict__,
        "gripper_config": gripper_config.__dict__,
        "calibration": calibration,
        "script_entries": script_entries,
        "ready_for_dry_run_copy": len(dry_run_blockers) == 0,
        "ready_for_execute_copy": len(execute_blockers) == 0,
        "dry_run_blockers": dry_run_blockers,
        "execute_blockers": execute_blockers,
    }
    return report


def format_report(report: dict[str, Any]) -> str:
    legacy_candidates = report["calibration"].get("legacy_T_grasp_tcp_candidates", {})
    valid_legacy = [
        name
        for name, item in legacy_candidates.items()
        if item.get("exists") and item.get("ok")
    ]
    lines = [
        "Ubuntu copy readiness",
        f"project_root: {report['project_root']}",
        f"ready_for_dry_run_copy: {report['ready_for_dry_run_copy']}",
        f"ready_for_execute_copy: {report['ready_for_execute_copy']}",
        f"anygrasp_static: {report['anygrasp_static']['blocker_code']} - {report['anygrasp_static']['blocker_reason']}",
        f"T_base_camera: exists={report['calibration']['T_base_camera']['exists']} ok={report['calibration']['T_base_camera']['ok']} path={report['calibration']['T_base_camera']['path']}",
        f"T_grasp_tcp: exists={report['calibration']['T_grasp_tcp']['exists']} ok={report['calibration']['T_grasp_tcp']['ok']} path={report['calibration']['T_grasp_tcp']['path']}",
        f"legacy_T_grasp_tcp_candidates: {valid_legacy if valid_legacy else 'none'}",
    ]
    if report["dry_run_blockers"]:
        lines.append("dry_run_blockers:")
        lines.extend(f"- {item}" for item in report["dry_run_blockers"])
    if report["execute_blockers"]:
        lines.append("execute_blockers:")
        lines.extend(f"- {item}" for item in report["execute_blockers"])
    if not report["dry_run_blockers"] and not report["execute_blockers"]:
        lines.append("No copy-readiness blockers detected. Ubuntu runtime preflight is still required after copy.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--robot-config", default="config/robot.yaml")
    parser.add_argument("--gripper-config", default="config/gripper.yaml")
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="calibration/T_grasp_tcp.npy")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = build_report(args)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0 if report["ready_for_dry_run_copy"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
