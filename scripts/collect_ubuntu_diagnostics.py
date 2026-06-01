"""Collect a small Ubuntu bringup diagnostics bundle.

The bundle intentionally stores reports, config files, calibration summaries,
and recent execution logs. It does not copy checkpoints, datasets, SDK binaries,
or license files.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import validate_transform


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _safe_name(path: str) -> str:
    return path.replace("\\", "/").replace(":", "").strip("/").replace("/", "__")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _copy_if_exists(source: Path, destination: Path) -> dict[str, Any]:
    result = {"source": _relative(source), "exists": source.exists(), "copied_to": _relative(destination)}
    if source.exists() and source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        result["size"] = source.stat().st_size
    return result


def _json_report_summary(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"path": _relative(path), "exists": path.exists(), "readable": False}
    if not path.exists() or not path.is_file():
        return result
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    if not isinstance(data, dict):
        result["reason"] = "JSON root is not an object"
        return result
    result["readable"] = True
    for key in [
        "ok",
        "approved",
        "operator",
        "reviewed_at",
        "created_at",
        "action",
        "result",
        "provider",
        "observation_source",
        "execution_stage",
    ]:
        if key in data:
            result[key] = data[key]
    return result


def _run_command(command: list[str], *, timeout_s: float = 60.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        return {
            "command": command,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except Exception as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }


def _transform_summary(path: Path, label: str) -> dict[str, Any]:
    result: dict[str, Any] = {"label": label, "path": _relative(path), "exists": path.exists(), "ok": False}
    if not path.exists():
        result["reason"] = "missing"
        return result
    try:
        import numpy as np

        matrix = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path)
        matrix = validate_transform(matrix, label)
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update(
        {
            "ok": True,
            "translation_m": matrix[:3, 3].astype(float).tolist(),
            "det_R": float(np.linalg.det(matrix[:3, :3])),
            "orthogonality_error": float(np.linalg.norm(matrix[:3, :3].T @ matrix[:3, :3] - np.eye(3))),
        }
    )
    return result


def _zip_dir(source_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in source_dir.rglob("*"):
            if path == zip_path or not path.is_file():
                continue
            zf.write(path, path.relative_to(source_dir))


def collect(args: argparse.Namespace) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = _project_path(args.output_dir) / f"ubuntu_diagnostics_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    python_bin = args.python_bin or sys.executable
    commands = {
        "readiness": [
            python_bin,
            "grasp/deployment_readiness.py",
            "--sdk-root",
            args.sdk_root,
            "--checkpoint-path",
            args.checkpoint_path,
            "--robot-config",
            args.robot_config,
            "--gripper-config",
            args.gripper_config,
            "--T-base-camera",
            args.T_base_camera,
            "--T-grasp-tcp",
            args.T_grasp_tcp,
            "--json",
        ],
        "preflight": [
            python_bin,
            "grasp/linux_preflight.py",
            "--sdk-root",
            args.sdk_root,
            "--checkpoint-path",
            args.checkpoint_path,
            "--robot-config",
            args.robot_config,
            "--gripper-config",
            args.gripper_config,
            "--aubo-sdk-root",
            args.aubo_sdk_root,
            "--gripper-port",
            args.gripper_port,
            "--T-base-camera",
            args.T_base_camera,
            "--T-grasp-tcp",
            args.T_grasp_tcp,
            "--json",
        ],
        "hardware_summary": [
            python_bin,
            "grasp/hardware_smoke.py",
            "summary",
            "--robot-config",
            args.robot_config,
            "--gripper-config",
            args.gripper_config,
            "--aubo-sdk-root",
            args.aubo_sdk_root,
            "--gripper-port",
            args.gripper_port,
        ],
        "official_demo_check": [
            python_bin,
            "scripts/check_anygrasp_official_demo.py",
            "--python-bin",
            python_bin,
            "--sdk-root",
            args.sdk_root,
            "--checkpoint-path",
            args.checkpoint_path,
            "--json",
        ],
        "pre_execute_gate": [
            python_bin,
            "scripts/check_pre_execute_gate.py",
            "--bringup-dir",
            args.bringup_dir,
            "--execution-log",
            args.execution_log,
            "--candidate-file",
            args.candidate_file,
            "--top-grasp-file",
            args.top_grasp_file,
            "--metadata-file",
            args.metadata_file,
            "--T-base-camera",
            args.T_base_camera,
            "--T-grasp-tcp",
            args.T_grasp_tcp,
            "--workspace-config",
            args.workspace_config,
            "--calibration-review",
            args.calibration_review,
            "--candidate-review",
            args.candidate_review,
            "--hardware-smoke-dir",
            args.hardware_smoke_dir,
            "--hardware-smoke-max-age-hours",
            str(args.hardware_smoke_max_age_hours),
            "--require-aubo-motion-smoke",
            "--require-gripper-motion-smoke",
            "--json",
        ],
    }
    if args.require_tcp:
        commands["preflight"].append("--require-tcp")
    if args.check_license:
        commands["preflight"].append("--check-license")
        commands["official_demo_check"].append("--check-license")
    if args.run_official_demo:
        commands["official_demo_check"].append("--run-demo")

    command_results: dict[str, Any] = {}
    for name, command in commands.items():
        result = _run_command(command, timeout_s=args.timeout_s)
        command_results[name] = {
            "command": result["command"],
            "returncode": result["returncode"],
            "stdout_file": f"reports/{name}.stdout.txt",
            "stderr_file": f"reports/{name}.stderr.txt",
        }
        _write_text(output_dir / "reports" / f"{name}.stdout.txt", result["stdout"])
        _write_text(output_dir / "reports" / f"{name}.stderr.txt", result["stderr"])

    copied_files = []
    for relative_path in [
        args.robot_config,
        args.gripper_config,
        args.workspace_config,
        args.T_base_camera,
        args.T_grasp_tcp,
        "calibration/T_grasp_tcp_legacy_0512_1.json",
        "calibration/T_grasp_tcp_legacy_0512_1.txt",
        "docs/closed_loop_status.md",
        "docs/ubuntu20_deployment.md",
        "docs/hardware_bringup_checklist.md",
        "docs/calibration_and_tcp_checklist.md",
        "grasp/README_GRASP_PIPELINE.md",
        "scripts/run_ubuntu_closed_loop.sh",
        "scripts/check_anygrasp_official_demo.py",
        "scripts/check_pre_execute_gate.py",
        "scripts/visualize_candidate_package.py",
        "scripts/review_calibration.py",
        "scripts/review_candidate_package.py",
    ]:
        source = _project_path(relative_path)
        copied_files.append(_copy_if_exists(source, output_dir / "files" / _safe_name(_relative(source))))

    for log_path in [
        args.execution_log,
        args.candidate_file,
        args.top_grasp_file,
        args.metadata_file,
        args.calibration_review,
        args.candidate_visualization,
        args.candidate_review,
        "output/pre_execute_gate.json",
        f"{args.hardware_smoke_dir}/summary.json",
        f"{args.hardware_smoke_dir}/aubo_state.json",
        f"{args.hardware_smoke_dir}/aubo_safe_point.json",
        f"{args.hardware_smoke_dir}/gripper_state.json",
        f"{args.hardware_smoke_dir}/gripper_open.json",
        f"{args.hardware_smoke_dir}/gripper_close.json",
    ]:
        source = _project_path(log_path)
        copied_files.append(_copy_if_exists(source, output_dir / "logs" / _safe_name(_relative(source))))

    calibration = {
        "T_base_camera": _transform_summary(_project_path(args.T_base_camera), "T_base_camera"),
        "T_grasp_tcp": _transform_summary(_project_path(args.T_grasp_tcp), "T_grasp_tcp"),
        "legacy_T_grasp_tcp_0512_1": _transform_summary(PROJECT_ROOT / "calibration/T_grasp_tcp_legacy_0512_1.npy", "T_grasp_tcp"),
    }
    onsite_reports = {
        "execution_log": _json_report_summary(_project_path(args.execution_log)),
        "candidate_metadata": _json_report_summary(_project_path(args.metadata_file)),
        "calibration_review": _json_report_summary(_project_path(args.calibration_review)),
        "candidate_visualization": _json_report_summary(_project_path(args.candidate_visualization)),
        "candidate_review": _json_report_summary(_project_path(args.candidate_review)),
        "hardware_summary": _json_report_summary(_project_path(f"{args.hardware_smoke_dir}/summary.json")),
        "aubo_state": _json_report_summary(_project_path(f"{args.hardware_smoke_dir}/aubo_state.json")),
        "aubo_safe_point": _json_report_summary(_project_path(f"{args.hardware_smoke_dir}/aubo_safe_point.json")),
        "gripper_state": _json_report_summary(_project_path(f"{args.hardware_smoke_dir}/gripper_state.json")),
        "gripper_open": _json_report_summary(_project_path(f"{args.hardware_smoke_dir}/gripper_open.json")),
        "gripper_close": _json_report_summary(_project_path(f"{args.hardware_smoke_dir}/gripper_close.json")),
    }

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "platform": {
            "system": platform.system(),
            "platform": platform.platform(),
            "python": sys.version.splitlines()[0],
        },
        "commands": command_results,
        "copied_files": copied_files,
        "calibration": calibration,
        "onsite_reports": onsite_reports,
        "notes": [
            "No checkpoints, datasets, SDK binaries, or license files are copied into this bundle.",
            "Non-zero command return codes are recorded for diagnosis and do not stop bundle creation.",
            "pre_execute_gate is read-only; it checks saved reports and logs but does not connect to AUBO or EG2-4C.",
        ],
    }
    _write_text(output_dir / "manifest.json", json.dumps(manifest, indent=2))

    zip_path = output_dir.with_suffix(".zip")
    if args.zip:
        _zip_dir(output_dir, zip_path)
        manifest["zip_path"] = _relative(zip_path)
        _write_text(output_dir / "manifest.json", json.dumps(manifest, indent=2))
    return {"output_dir": output_dir, "zip_path": zip_path if args.zip else None, "manifest": manifest}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output/diagnostics")
    parser.add_argument("--python-bin", default="")
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--robot-config", default="config/robot.yaml")
    parser.add_argument("--gripper-config", default="config/gripper.yaml")
    parser.add_argument("--workspace-config", default="config/grasp_safety.yaml")
    parser.add_argument("--aubo-sdk-root", default="third_party/aubo")
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="calibration/T_grasp_tcp.npy")
    parser.add_argument("--bringup-dir", default="output/bringup")
    parser.add_argument("--hardware-smoke-dir", default="output/hardware_smoke")
    parser.add_argument("--hardware-smoke-max-age-hours", type=float, default=24.0)
    parser.add_argument("--execution-log", default="output/closed_loop_execution_log.json")
    parser.add_argument("--candidate-file", default="output/top_grasps.npy")
    parser.add_argument("--top-grasp-file", default="output/top_grasp.npy")
    parser.add_argument("--metadata-file", default="output/top_grasps_metadata.json")
    parser.add_argument("--calibration-review", default="output/calibration_review.json")
    parser.add_argument("--candidate-visualization", default="output/candidate_visualization.json")
    parser.add_argument("--candidate-review", default="output/candidate_review.json")
    parser.add_argument("--require-tcp", action="store_true")
    parser.add_argument("--check-license", action="store_true")
    parser.add_argument("--run-official-demo", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--zip", action="store_true", default=True)
    parser.add_argument("--no-zip", action="store_false", dest="zip")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = collect(args)
    print(f"diagnostics_dir: {_relative(result['output_dir'])}")
    if result["zip_path"] is not None:
        print(f"diagnostics_zip: {_relative(result['zip_path'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
