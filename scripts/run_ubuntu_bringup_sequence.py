"""Run a no-hardware Ubuntu bringup gate sequence.

The sequence is intended for a freshly copied Ubuntu 20.04 machine. It records
readiness, preflight, official demo checks, optional official demo execution,
and optional example-provider/plan checks into one report. It never runs real
AUBO or EG2-4C motion commands.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _relative(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _run_command(command: list[str], *, timeout_s: float, report_dir: Path, name: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        result = {
            "name": name,
            "command": command,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        result = {
            "name": name,
            "command": command,
            "returncode": None,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "timed_out": True,
            "error": f"TimeoutExpired: exceeded {timeout_s} seconds",
        }
    except Exception as exc:
        result = {
            "name": name,
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    _write_text(report_dir / "reports" / f"{name}.stdout.txt", str(result.get("stdout", "")))
    _write_text(report_dir / "reports" / f"{name}.stderr.txt", str(result.get("stderr", "")))
    if result.get("error"):
        _write_text(report_dir / "reports" / f"{name}.error.txt", str(result["error"]))
    return {
        key: value
        for key, value in result.items()
        if key not in {"stdout", "stderr"}
    } | {
        "stdout_file": f"reports/{name}.stdout.txt",
        "stderr_file": f"reports/{name}.stderr.txt",
    }


def _json_from_stdout(report_dir: Path, step: dict[str, Any]) -> dict[str, Any] | None:
    stdout_path = report_dir / step["stdout_file"]
    if not stdout_path.exists():
        return None
    text = stdout_path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _step_ok(step: dict[str, Any], json_report: dict[str, Any] | None) -> bool:
    if step.get("returncode") != 0:
        return False
    if json_report is None:
        return True
    if "ready_for_dry_run_copy" in json_report:
        return bool(json_report["ready_for_dry_run_copy"])
    if "ready_for_execute" in json_report:
        return bool(json_report["ready_for_execute"])
    if "official_demo_verified" in json_report:
        return bool(json_report["official_demo_verified"])
    return True


def _summarize_step(name: str, step: dict[str, Any], json_report: dict[str, Any] | None) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "name": name,
        "ok": _step_ok(step, json_report),
        "returncode": step.get("returncode"),
        "timed_out": step.get("timed_out", False),
    }
    if step.get("error"):
        summary["error"] = step["error"]
    if json_report:
        for key in [
            "ready_for_dry_run_copy",
            "ready_for_execute_copy",
            "ready_for_execute",
            "official_demo_verified",
            "blocker_code",
            "blocker_reason",
        ]:
            if key in json_report:
                summary[key] = json_report[key]
        if "blocking_issues" in json_report:
            summary["blocking_issues"] = json_report["blocking_issues"]
        if "dry_run_blockers" in json_report:
            summary["dry_run_blockers"] = json_report["dry_run_blockers"]
        if "execute_blockers" in json_report:
            summary["execute_blockers"] = json_report["execute_blockers"]
    return summary


def _commands(args: argparse.Namespace, python_bin: str) -> list[tuple[str, list[str], bool]]:
    readiness = [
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
    ]
    preflight = [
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
    ]
    if args.require_tcp:
        preflight.append("--require-tcp")
    if args.check_license:
        preflight.append("--check-license")

    official_demo = [
        python_bin,
        "scripts/check_anygrasp_official_demo.py",
        "--python-bin",
        python_bin,
        "--sdk-root",
        args.sdk_root,
        "--checkpoint-path",
        args.checkpoint_path,
        "--python-tag",
        args.python_tag,
        "--json",
    ]
    if args.prepare_demo:
        official_demo.append("--prepare")
    if args.check_license:
        official_demo.append("--check-license")
    if args.run_official_demo:
        official_demo.append("--run-demo")

    steps: list[tuple[str, list[str], bool]] = [
        ("readiness", readiness, True),
        ("preflight", preflight, True),
        ("official_demo", official_demo, True),
    ]

    example_infer = [
        python_bin,
        "grasp/run_anygrasp_inference.py",
        "--provider",
        "anygrasp",
        "--official-example",
        "--sdk-root",
        args.sdk_root,
        "--checkpoint-path",
        args.checkpoint_path,
        "--output-dir",
        args.example_output_dir,
        "--max-grasps",
        str(args.max_grasps),
    ]
    example_plan = [
        python_bin,
        "grasp/run_closed_loop_grasp.py",
        "--provider",
        "anygrasp",
        "--observation-source",
        "example",
        "--sdk-root",
        args.sdk_root,
        "--checkpoint-path",
        args.checkpoint_path,
        "--T-base-camera",
        args.T_base_camera,
        "--T-grasp-tcp",
        args.T_grasp_tcp,
        "--workspace-config",
        args.workspace_config,
        "--robot-config",
        args.robot_config,
        "--gripper-config",
        args.gripper_config,
        "--output-dir",
        args.example_output_dir,
        "--capture-dir",
        args.example_capture_dir,
        "--execution-log",
        str(_project_path(args.output_dir) / "example_plan_execution_log.json"),
        "--dry-run",
        "--execution-stage",
        "plan-only",
        "--verifier",
        "mock",
        "--mock-verifier-outcomes",
        "success",
    ]
    if args.anygrasp_workspace_limits:
        example_infer.append(f"--anygrasp-workspace-limits={args.anygrasp_workspace_limits}")
        example_plan.append(f"--anygrasp-workspace-limits={args.anygrasp_workspace_limits}")
    if args.top_down_grasp:
        example_infer.append("--top-down-grasp")
        example_plan.append("--top-down-grasp")
    if args.run_example:
        steps.extend(
            [
                ("example_infer", example_infer, False),
                ("example_plan", example_plan, False),
            ]
        )
    return steps


def collect(args: argparse.Namespace) -> dict[str, Any]:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_dir = _project_path(args.output_dir) / f"ubuntu_bringup_{timestamp}"
    report_dir.mkdir(parents=True, exist_ok=False)
    python_bin = args.python_bin or sys.executable

    steps: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for name, command, always_run in _commands(args, python_bin):
        if not always_run and args.stop_on_failure and summaries and not summaries[-1]["ok"]:
            skipped = {
                "name": name,
                "ok": False,
                "skipped": True,
                "reason": f"previous step failed: {summaries[-1]['name']}",
            }
            summaries.append(skipped)
            steps.append(skipped)
            continue
        step = _run_command(command, timeout_s=args.timeout_s, report_dir=report_dir, name=name)
        json_report = _json_from_stdout(report_dir, step)
        summary = _summarize_step(name, step, json_report)
        step["summary"] = summary
        steps.append(step)
        summaries.append(summary)
        if args.stop_on_failure and not summary["ok"]:
            continue

    ok = all(item.get("ok", False) for item in summaries if not item.get("skipped"))
    next_actions: list[str] = []
    if not summaries:
        next_actions.append("No bringup steps ran.")
    elif not summaries[0]["ok"]:
        next_actions.append("Fix copy-readiness blockers before Ubuntu runtime setup.")
    elif len(summaries) > 1 and not summaries[1]["ok"]:
        next_actions.append("Fix Ubuntu runtime preflight blockers before running AnyGrasp example paths.")
    elif len(summaries) > 2 and not summaries[2]["ok"]:
        next_actions.append("Fix official AnyGrasp demo/license/checkpoint/dependency blockers before RealSense dry-run.")
    elif args.run_example and any(item["name"].startswith("example_") and not item["ok"] for item in summaries):
        next_actions.append("Fix project AnyGrasp provider/example planning blockers before live RealSense dry-run.")
    else:
        next_actions.append("Proceed to live RealSense dry-run, then hardware smoke checks. Do not run execute until calibration/TCP and safety checks pass onsite.")

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "python_bin": python_bin,
        "no_hardware_motion": True,
        "run_official_demo": args.run_official_demo,
        "run_example": args.run_example,
        "ok": ok,
        "steps": steps,
        "summaries": summaries,
        "next_actions": next_actions,
        "notes": [
            "This sequence does not pass --execute and never requests real robot or gripper motion.",
            "A failed official demo is expected on native Windows because the bundled SDK binaries are Linux .so files.",
        ],
    }
    _write_text(report_dir / "manifest.json", json.dumps(manifest, indent=2))
    return {"output_dir": report_dir, "manifest": manifest}


def format_manifest(manifest: dict[str, Any]) -> str:
    lines = [
        "Ubuntu bringup sequence",
        f"ok: {manifest['ok']}",
        f"no_hardware_motion: {manifest['no_hardware_motion']}",
        "steps:",
    ]
    for summary in manifest["summaries"]:
        if summary.get("skipped"):
            lines.append(f"- {summary['name']}: SKIPPED {summary.get('reason', '')}")
        else:
            details = []
            for key in ["returncode", "blocker_code", "ready_for_dry_run_copy", "ready_for_execute", "official_demo_verified"]:
                if key in summary:
                    details.append(f"{key}={summary[key]}")
            lines.append(f"- {summary['name']}: {'OK' if summary['ok'] else 'FAIL'} {' '.join(details)}")
    lines.append("next_actions:")
    lines.extend(f"- {item}" for item in manifest["next_actions"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output/bringup")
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
    parser.add_argument("--require-tcp", action="store_true")
    parser.add_argument("--check-license", action="store_true")
    parser.add_argument("--prepare-demo", action="store_true")
    parser.add_argument("--run-official-demo", action="store_true")
    parser.add_argument("--run-example", action="store_true")
    parser.add_argument("--example-output-dir", default="output/anygrasp_example")
    parser.add_argument("--example-capture-dir", default="input/anygrasp_example")
    parser.add_argument("--max-grasps", type=int, default=20)
    parser.add_argument("--python-tag", default="310")
    parser.add_argument("--anygrasp-workspace-limits", default="")
    parser.add_argument("--top-down-grasp", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = collect(args)
    manifest = result["manifest"]
    if args.json:
        print(json.dumps(manifest, indent=2))
    else:
        print(format_manifest(manifest))
        print(f"bringup_dir: {_relative(result['output_dir'])}")
    return 0 if manifest["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
