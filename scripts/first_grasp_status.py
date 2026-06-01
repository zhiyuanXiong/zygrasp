"""Read-only status report for the first onsite closed-loop grasp.

The report answers a practical bringup question: which link in the chain is
still missing before the operator can start staged real-hardware motion, and
what command should be run next? It never connects to AUBO, never opens the
EG2-4C serial port, and never runs AnyGrasp inference.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from check_pre_execute_gate import build_parser as build_pre_execute_parser
from check_pre_execute_gate import build_report as build_pre_execute_report
from deployment_readiness import build_report as build_copy_readiness_report


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _runner(args: argparse.Namespace, mode: str, suffix: str = "") -> str:
    command = f"T_GRASP_TCP={args.T_grasp_tcp} bash scripts/run_ubuntu_closed_loop.sh {mode}"
    return f"{command} {suffix}".strip()


def _phase(
    name: str,
    ok: bool,
    *,
    evidence: dict[str, Any] | None = None,
    next_commands: list[str] | None = None,
    note: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "ok": bool(ok),
        "evidence": evidence or {},
        "next_commands": next_commands or [],
        "note": note,
    }


def _pre_execute_args(args: argparse.Namespace) -> argparse.Namespace:
    argv = [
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
        "--speed-scale",
        str(args.speed_scale),
        "--require-aubo-motion-smoke",
        "--require-gripper-motion-smoke",
    ]
    if args.bringup_manifest:
        argv.extend(["--bringup-manifest", args.bringup_manifest])
    return build_pre_execute_parser().parse_args(argv)


def _latest_stage(pre_execute: dict[str, Any]) -> str:
    stage_completion = pre_execute.get("execution_log", {}).get("stage_completion", {})
    if isinstance(stage_completion, dict):
        stage = stage_completion.get("stage")
        if isinstance(stage, str):
            return stage
    stage = pre_execute.get("execution_log", {}).get("execution_stage")
    return stage if isinstance(stage, str) else ""


def _latest_live_motion_stage(pre_execute: dict[str, Any]) -> str:
    log = pre_execute.get("execution_log", {})
    stage = _latest_stage(pre_execute)
    stage_completion = log.get("stage_completion", {})
    if (
        stage in {"pre-grasp", "approach", "empty-path"}
        and log.get("dry_run") is False
        and isinstance(stage_completion, dict)
        and stage_completion.get("robot_gripper_constructed") is True
    ):
        return stage
    return ""


def _next_staged_command(args: argparse.Namespace, stage: str) -> str:
    if stage == "empty-path":
        return _runner(args, "execute")
    if stage == "approach":
        return _runner(args, "empty-path")
    if stage == "pre-grasp":
        return _runner(args, "approach")
    return _runner(args, "pre-grasp")


def _log_phase_ok(pre_execute: dict[str, Any]) -> bool:
    log = pre_execute.get("execution_log", {})
    provider = log.get("provider")
    observation = log.get("observation_source")
    result = log.get("result")
    return bool(log.get("exists")) and provider in {"anygrasp", "graspnet", "replay"} and observation == "realsense" and result in {"success", "stage_complete"}


def build_status(args: argparse.Namespace) -> dict[str, Any]:
    copy_args = SimpleNamespace(
        sdk_root=args.sdk_root,
        checkpoint_path=args.checkpoint_path,
        robot_config=args.robot_config,
        gripper_config=args.gripper_config,
        T_base_camera=args.T_base_camera,
        T_grasp_tcp=args.T_grasp_tcp,
    )
    copy_readiness = build_copy_readiness_report(copy_args)
    pre_execute = build_pre_execute_report(_pre_execute_args(args))

    copy_ok = bool(copy_readiness.get("ready_for_execute_copy"))
    bringup = pre_execute.get("bringup", {})
    bringup_ok = bool(bringup.get("manifest_ok")) and bool(bringup.get("official_demo_verified"))
    plan_ok = _log_phase_ok(pre_execute) and bool(pre_execute.get("candidate_package", {}).get("ok"))
    hardware_ok = bool(pre_execute.get("hardware_smoke", {}).get("ok"))
    calibration_ok = bool(pre_execute.get("calibration_review", {}).get("ok"))
    candidate_ok = bool(pre_execute.get("candidate_package", {}).get("ok")) and bool(pre_execute.get("candidate_review", {}).get("ok"))
    pre_execute_ok = bool(pre_execute.get("ok"))
    stage = _latest_stage(pre_execute)
    live_motion_stage = _latest_live_motion_stage(pre_execute)

    phases = [
        _phase(
            "copy_readiness",
            copy_ok,
            evidence={
                "ready_for_dry_run_copy": copy_readiness.get("ready_for_dry_run_copy"),
                "ready_for_execute_copy": copy_readiness.get("ready_for_execute_copy"),
                "execute_blockers": copy_readiness.get("execute_blockers", []),
            },
            next_commands=[_runner(args, "readiness")],
            note="Deployable tree and selected TCP file must be present before onsite execution.",
        ),
        _phase(
            "ubuntu_bringup_and_official_demo",
            bringup_ok,
            evidence={
                "manifest_path": bringup.get("path", ""),
                "manifest_ok": bringup.get("manifest_ok"),
                "official_demo_verified": bringup.get("official_demo_verified"),
            },
            next_commands=[_runner(args, "bringup", "--check-license --prepare-demo --run-official-demo")],
            note="Official AnyGrasp example inference must be verified before robot motion.",
        ),
        _phase(
            "live_realsense_plan_and_candidates",
            plan_ok,
            evidence={
                "execution_log": pre_execute.get("execution_log", {}),
                "candidate_package_ok": pre_execute.get("candidate_package", {}).get("ok"),
            },
            next_commands=[_runner(args, "dry-run"), _runner(args, "plan-only")],
            note="Latest plan must come from live RealSense with AnyGrasp/replay candidates, not mock/example data.",
        ),
        _phase(
            "live_hardware_smoke",
            hardware_ok,
            evidence=pre_execute.get("hardware_smoke", {}),
            next_commands=[
                "bash scripts/run_ubuntu_closed_loop.sh aubo-state --execute --confirm-real-hardware",
                "AUBO_SAFE_POINT='x,y,z' bash scripts/run_ubuntu_closed_loop.sh aubo-safe-point --execute --confirm-real-hardware --confirm-aubo-motion",
                "bash scripts/run_ubuntu_closed_loop.sh gripper-state --execute --confirm-real-hardware",
                "bash scripts/run_ubuntu_closed_loop.sh gripper-open --execute --confirm-real-hardware --confirm-gripper-motion",
                "bash scripts/run_ubuntu_closed_loop.sh gripper-close --execute --confirm-real-hardware --confirm-gripper-motion",
            ],
            note="First execute requires fresh live AUBO state, AUBO safe-point motion, and EG2-4C state/open/close reports.",
        ),
        _phase(
            "calibration_tcp_review",
            calibration_ok,
            evidence=pre_execute.get("calibration_review", {}),
            next_commands=[
                _runner(
                    args,
                    "review-calibration",
                    '--approve --operator "<name>" --note "T_base_camera and T_grasp_tcp checked onsite"',
                )
            ],
            note="The selected hand-eye transform and TCP must be explicitly approved onsite.",
        ),
        _phase(
            "candidate_visual_review",
            candidate_ok,
            evidence={
                "candidate_package_ok": pre_execute.get("candidate_package", {}).get("ok"),
                "candidate_review": pre_execute.get("candidate_review", {}),
            },
            next_commands=[
                _runner(args, "visualize-candidates", "--show"),
                _runner(
                    args,
                    "review-candidates",
                    '--approve --operator "<name>" --note "candidate frames checked on object"',
                ),
            ],
            note="The visualized candidate package must match the latest execution log.",
        ),
        _phase(
            "pre_execute_gate",
            pre_execute_ok,
            evidence={"error_count": pre_execute.get("error_count"), "issues": pre_execute.get("issues", [])},
            next_commands=[_runner(args, "pre-execute"), _runner(args, "diagnostics")],
            note="This is the final read-only consistency gate before any staged hardware motion.",
        ),
    ]

    first_blocked = next((item for item in phases if not item["ok"]), None)
    next_command = first_blocked["next_commands"][0] if first_blocked else _next_staged_command(args, live_motion_stage)
    ready_for_first_staged_motion = pre_execute_ok
    ready_for_first_full_execute = pre_execute_ok and live_motion_stage == "empty-path"
    return {
        "schema_version": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "no_hardware_motion": True,
        "T_grasp_tcp": args.T_grasp_tcp,
        "ready_for_first_staged_motion": ready_for_first_staged_motion,
        "ready_for_first_full_execute": ready_for_first_full_execute,
        "latest_stage": stage,
        "latest_live_motion_stage": live_motion_stage,
        "next_command": next_command,
        "phases": phases,
        "copy_readiness": copy_readiness,
        "pre_execute": pre_execute,
        "notes": [
            "This report is read-only and does not connect to AUBO or EG2-4C.",
            "Use staged motion in order: pre-grasp, approach, empty-path, then execute.",
            "A passing status report does not replace the final human safety review at the robot.",
        ],
    }


def format_status(report: dict[str, Any]) -> str:
    lines = [
        "First grasp status",
        f"ready_for_first_staged_motion: {report['ready_for_first_staged_motion']}",
        f"ready_for_first_full_execute: {report['ready_for_first_full_execute']}",
        f"T_grasp_tcp: {report['T_grasp_tcp']}",
        f"latest_stage: {report['latest_stage'] or 'none'}",
        f"latest_live_motion_stage: {report['latest_live_motion_stage'] or 'none'}",
        "phases:",
    ]
    for item in report["phases"]:
        state = "ok" if item["ok"] else "blocked"
        lines.append(f"- {item['name']}: {state}")
        if not item["ok"] and item["next_commands"]:
            lines.append(f"  next: {item['next_commands'][0]}")
    lines.append(f"next_command: {report['next_command']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--robot-config", default="config/robot.yaml")
    parser.add_argument("--gripper-config", default="config/gripper.yaml")
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="calibration/T_grasp_tcp.npy")
    parser.add_argument("--workspace-config", default="config/grasp_safety.yaml")
    parser.add_argument("--bringup-dir", default="output/bringup")
    parser.add_argument("--bringup-manifest", default="")
    parser.add_argument("--hardware-smoke-dir", default="output/hardware_smoke")
    parser.add_argument("--hardware-smoke-max-age-hours", type=float, default=24.0)
    parser.add_argument("--execution-log", default="output/closed_loop_execution_log.json")
    parser.add_argument("--candidate-file", default="output/top_grasps.npy")
    parser.add_argument("--top-grasp-file", default="output/top_grasp.npy")
    parser.add_argument("--metadata-file", default="output/top_grasps_metadata.json")
    parser.add_argument("--calibration-review", default="output/calibration_review.json")
    parser.add_argument("--candidate-review", default="output/candidate_review.json")
    parser.add_argument("--speed-scale", type=float, default=0.20)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", default="")
    parser.add_argument("--no-strict-exit-code", action="store_true", help="Always return 0 after writing the report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_status(args)
    text = json.dumps(report, indent=2) if args.json else format_status(report)
    print(text)
    if args.output:
        output = _project_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    if args.no_strict_exit_code:
        return 0
    return 0 if report["ready_for_first_staged_motion"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
