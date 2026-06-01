"""Check the official AnyGrasp detection demo path.

This script is a no-hardware gate. By default it only checks the copied SDK
layout and reports the command that should be run. Pass ``--check-license`` to
run the Linux license checker and ``--run-demo`` to run the official
``grasp_detection/demo.py`` on the bundled example RGB-D frame.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from anygrasp_diagnostics import diagnose_anygrasp_sdk
from prepare_anygrasp_sdk_demo import apply_plan, build_plan, plan_to_dict


def _project_path(path: str | Path, project_root: Path) -> Path:
    p = Path(path)
    return p.expanduser().resolve() if p.is_absolute() else (project_root / p).resolve()


def _exists(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "size": path.stat().st_size if path.exists() and path.is_file() else None,
    }


def _prepend_env_path(env: dict[str, str], key: str, paths: Sequence[Path]) -> None:
    existing = env.get(key, "")
    sep = os.pathsep
    prefix = sep.join(str(path) for path in paths if path.exists())
    env[key] = prefix + (sep + existing if existing and prefix else existing)


def _run_command(command: list[str], cwd: Path, timeout_s: float, env: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
        return {
            "command": command,
            "cwd": str(cwd),
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "command": command,
            "cwd": str(cwd),
            "returncode": None,
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "timed_out": True,
            "error": f"TimeoutExpired: command exceeded {timeout_s} seconds",
        }
    except Exception as exc:
        return {
            "command": command,
            "cwd": str(cwd),
            "returncode": None,
            "stdout": "",
            "stderr": "",
            "timed_out": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _checkpoint_arg(checkpoint_path: Path, detection_dir: Path) -> str:
    try:
        return checkpoint_path.relative_to(detection_dir).as_posix()
    except ValueError:
        return str(checkpoint_path)


def build_license_command(sdk_root: Path) -> tuple[list[str], Path]:
    checker = sdk_root / "license_registration" / "license_checker"
    cfg = sdk_root / "grasp_detection" / "license" / "licenseCfg.json"
    return [str(checker), "-c", str(cfg)], checker.parent


def build_demo_command(
    python_bin: str,
    sdk_root: Path,
    checkpoint_path: Path,
    *,
    top_down_grasp: bool = True,
) -> tuple[list[str], Path]:
    detection_dir = sdk_root / "grasp_detection"
    command = [
        python_bin,
        "demo.py",
        "--checkpoint_path",
        _checkpoint_arg(checkpoint_path, detection_dir),
    ]
    if top_down_grasp:
        command.append("--top_down_grasp")
    return command, detection_dir


def _demo_env(project_root: Path, sdk_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    detection = sdk_root / "grasp_detection"
    tracking = sdk_root / "grasp_tracking"
    license_registration = sdk_root / "license_registration"
    _prepend_env_path(
        env,
        "PYTHONPATH",
        [
            detection,
            sdk_root / "pointnet2",
            project_root / "third_party" / "graspnetAPI",
            project_root / "grasp",
        ],
    )
    _prepend_env_path(env, "LD_LIBRARY_PATH", [detection, tracking, license_registration])
    return env


def _classify_process_failure(result: dict[str, Any], fallback_code: str = "I") -> tuple[str, str]:
    if result.get("timed_out"):
        return "I", result.get("error", "official demo timed out")
    combined = "\n".join(
        str(result.get(key, ""))
        for key in ["error", "stderr", "stdout"]
        if result.get(key)
    )
    lowered = combined.lower()
    if "no such file" in lowered and "license" in lowered:
        return "B", "license file or license checker path is missing"
    if "license" in lowered and any(token in lowered for token in ["invalid", "failed", "fail", "expired", "feature"]):
        return "B", "license checker/demo reported a license failure"
    if "checkpoint" in lowered and any(token in lowered for token in ["no such file", "not found", "failed", "error"]):
        return "C", "checkpoint path could not be loaded"
    if "no module named 'gsnet'" in lowered or "no module named gsnet" in lowered:
        return "D", "gsnet SDK module is missing or not importable"
    if "lib_cxx" in lowered or "undefined symbol" in lowered or "cannot open shared object file" in lowered:
        return "D", "SDK shared library is missing or ABI-incompatible"
    if "minkowskiengine" in lowered:
        return "E", "MinkowskiEngine import/build failed"
    if "pointnet2" in lowered:
        return "F", "pointnet2 extension import/build failed"
    if "cuda" in lowered or "torch" in lowered or "pytorch" in lowered:
        return "G", "CUDA/PyTorch runtime failed"
    if "winerror" in lowered or "not a valid win32" in lowered or "exec format error" in lowered:
        return "H", "Linux SDK executable/binary cannot run on this platform"
    return fallback_code, combined.strip() or "official demo failed for an unclassified reason"


def _summarize_outcome(
    static_report: dict[str, Any],
    license_result: dict[str, Any] | None,
    demo_result: dict[str, Any] | None,
    *,
    run_demo: bool,
) -> tuple[str, str, bool]:
    static_code = static_report["blocker_code"]
    static_reason = static_report["blocker_reason"]
    if static_code != "I":
        return static_code, static_reason, False

    if license_result is not None and license_result.get("returncode") not in (0, None):
        code, reason = _classify_process_failure(license_result, "B")
        return code, reason, False
    if license_result is not None and license_result.get("error"):
        code, reason = _classify_process_failure(license_result, "B")
        return code, reason, False

    if not run_demo:
        return "I", "static checks passed; official detection demo has not been run in this report", False

    if demo_result is None:
        return "I", "official detection demo result missing", False
    if demo_result.get("returncode") != 0:
        code, reason = _classify_process_failure(demo_result, "I")
        return code, reason, False

    stdout = str(demo_result.get("stdout", ""))
    candidate_output = "grasp score:" in stdout.lower() or "scores" in stdout.lower()
    if not candidate_output:
        return "I", "demo exited successfully but did not print candidate grasp scores", False
    return "OK", "official AnyGrasp detection demo produced candidate grasp output", True


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    project_root = _project_path(args.project_root, PROJECT_ROOT)
    sdk_root = _project_path(args.sdk_root, project_root)
    detection_dir = sdk_root / "grasp_detection"
    checkpoint_path = _project_path(args.checkpoint_path, project_root)
    license_zip = _project_path(args.license_zip, project_root)

    preparation: dict[str, Any] | None = None
    if args.prepare:
        try:
            plan = build_plan(
                sdk_root=sdk_root,
                license_zip=license_zip,
                detection_checkpoint=checkpoint_path,
                tracking_checkpoint=None,
                python_tag=args.python_tag,
                include_tracking=False,
                platform_tag=args.platform_tag,
            )
            preparation = plan_to_dict(plan)
            preparation["applied"] = False
            if plan.missing_sources:
                preparation["error"] = "missing_sources"
            else:
                apply_plan(plan, overwrite=not args.no_overwrite)
                preparation["applied"] = True
        except Exception as exc:
            preparation = {
                "applied": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    static_report = diagnose_anygrasp_sdk(sdk_root, checkpoint_path)
    license_command, license_cwd = build_license_command(sdk_root)
    demo_command, demo_cwd = build_demo_command(
        args.python_bin or sys.executable,
        sdk_root,
        checkpoint_path,
        top_down_grasp=not args.no_top_down_grasp,
    )
    env = _demo_env(project_root, sdk_root)

    license_result = None
    if args.check_license:
        license_result = _run_command(license_command, license_cwd, args.timeout_s, env=env)

    demo_result = None
    if args.run_demo:
        demo_result = _run_command(demo_command, demo_cwd, args.timeout_s, env=env)

    blocker_code, blocker_reason, verified = _summarize_outcome(
        static_report,
        license_result,
        demo_result,
        run_demo=args.run_demo,
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "project_root": str(project_root),
        "platform": {
            "system": platform.system(),
            "platform": platform.platform(),
            "python": sys.version.splitlines()[0],
        },
        "sdk_root": str(sdk_root),
        "detection_dir": str(detection_dir),
        "checkpoint_path": str(checkpoint_path),
        "files": {
            "demo_py": _exists(detection_dir / "demo.py"),
            "example_color": _exists(detection_dir / "example_data" / "color.png"),
            "example_depth": _exists(detection_dir / "example_data" / "depth.png"),
            "checkpoint": _exists(checkpoint_path),
            "license_cfg": _exists(detection_dir / "license" / "licenseCfg.json"),
            "license_checker": _exists(sdk_root / "license_registration" / "license_checker"),
            "gsnet": _exists(detection_dir / "gsnet.so"),
            "lib_cxx": _exists(detection_dir / "lib_cxx.so"),
        },
        "preparation": preparation,
        "static_diagnostics": {
            "blocker_code": static_report["blocker_code"],
            "blocker_reason": static_report["blocker_reason"],
            "extension_suffixes": static_report["extension_suffixes"],
            "dependencies": static_report["dependencies"],
        },
        "planned_commands": {
            "license_check": {
                "command": license_command,
                "cwd": str(license_cwd),
            },
            "detection_demo": {
                "command": demo_command,
                "cwd": str(demo_cwd),
            },
        },
        "license_check": license_result,
        "detection_demo": demo_result,
        "official_demo_verified": verified,
        "blocker_code": blocker_code,
        "blocker_reason": blocker_reason,
        "notes": [
            "This check never opens AUBO or EG2-4C connections.",
            "Use --run-demo only on the Ubuntu/Linux inference machine.",
            "A-I blocker codes follow task1.md; OK means the detection demo produced candidate grasp output.",
        ],
    }
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [
        "Official AnyGrasp detection demo check",
        f"project_root: {report['project_root']}",
        f"sdk_root: {report['sdk_root']}",
        f"checkpoint_path: {report['checkpoint_path']}",
        f"official_demo_verified: {report['official_demo_verified']}",
        f"blocker: {report['blocker_code']} - {report['blocker_reason']}",
        f"static_diagnostics: {report['static_diagnostics']['blocker_code']} - {report['static_diagnostics']['blocker_reason']}",
        "files:",
    ]
    for name, info in report["files"].items():
        lines.append(f"  {name}: exists={info['exists']} size={info['size']} path={info['path']}")

    preparation = report.get("preparation")
    if preparation is not None:
        lines.append(f"preparation_applied: {preparation.get('applied')}")
        if preparation.get("error"):
            lines.append(f"preparation_error: {preparation['error']}")

    lines.append("planned commands:")
    for name, item in report["planned_commands"].items():
        lines.append(f"  {name}: cwd={item['cwd']} command={' '.join(item['command'])}")

    for key, label in [("license_check", "license_check"), ("detection_demo", "detection_demo")]:
        result = report.get(key)
        if result is None:
            lines.append(f"{label}: not run")
            continue
        lines.append(f"{label}: returncode={result.get('returncode')} timed_out={result.get('timed_out')}")
        if result.get("error"):
            lines.append(f"{label}_error: {result['error']}")
        stdout = str(result.get("stdout", "")).strip()
        stderr = str(result.get("stderr", "")).strip()
        if stdout:
            lines.append(f"{label}_stdout:")
            lines.append(stdout)
        if stderr:
            lines.append(f"{label}_stderr:")
            lines.append(stderr)
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--license-zip", default="lisence/license_ZhiyuanXiong.zip")
    parser.add_argument("--python-tag", default=None)
    parser.add_argument("--platform-tag", default="x86_64-linux-gnu")
    parser.add_argument("--prepare", action="store_true", help="Apply the detection demo file layout before checking.")
    parser.add_argument("--no-overwrite", action="store_true", help="When --prepare is used, fail instead of overwriting.")
    parser.add_argument("--check-license", action="store_true", help="Run license_checker -c license/licenseCfg.json.")
    parser.add_argument("--run-demo", action="store_true", help="Run grasp_detection/demo.py on official example_data.")
    parser.add_argument("--no-top-down-grasp", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", default="", help="Optional path to write the report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args)
    text = json.dumps(report, indent=2) if args.json else format_report(report)
    print(text)
    if args.output:
        output = _project_path(args.output, _project_path(args.project_root, PROJECT_ROOT))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    return 0 if report["official_demo_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
