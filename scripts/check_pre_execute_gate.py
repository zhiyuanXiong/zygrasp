"""Pre-execution gate for the final closed-loop execute command.

This checker is intentionally read-only. It does not connect to AUBO, does not
open the EG2-4C serial port, and does not run AnyGrasp inference. It validates
that the Ubuntu bringup manifest, transforms, latest closed-loop dry-run/plan
log, and saved candidate package are consistent enough to review before a real
``execute`` attempt.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import validate_transform
from validate_candidate_package import validate_package


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _issue(level: str, message: str) -> dict[str, str]:
    return {"level": level, "message": message}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _parse_timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("missing timestamp")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _latest_bringup_manifest(bringup_dir: Path) -> Path | None:
    if not bringup_dir.exists():
        return None
    candidates = sorted(
        bringup_dir.glob("ubuntu_bringup_*/manifest.json"),
        key=lambda path: path.stat().st_mtime if path.exists() else 0.0,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _check_transform(path: Path, label: str, issues: list[dict[str, str]]) -> dict[str, Any]:
    result = {"path": str(path), "exists": path.exists(), "ok": False}
    if not path.exists():
        issues.append(_issue("error", f"{label} file is missing: {path}"))
        return result
    try:
        import numpy as np

        matrix = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path)
        matrix = validate_transform(matrix, label)
    except Exception as exc:
        issues.append(_issue("error", f"{label} is invalid: {type(exc).__name__}: {exc}"))
        return result
    result.update({"ok": True, "translation_m": matrix[:3, 3].astype(float).tolist()})
    return result


def _official_demo_verified(manifest: dict[str, Any]) -> bool:
    for summary in manifest.get("summaries", []):
        if isinstance(summary, dict) and summary.get("name") == "official_demo":
            return bool(summary.get("official_demo_verified"))
    for step in manifest.get("steps", []):
        if not isinstance(step, dict):
            continue
        summary = step.get("summary", {})
        if isinstance(summary, dict) and summary.get("name") == "official_demo":
            return bool(summary.get("official_demo_verified"))
    return False


def _hardware_smoke_path(args: argparse.Namespace, report_arg: str, default_name: str) -> Path:
    explicit = getattr(args, report_arg)
    if explicit:
        return _project_path(explicit)
    return _project_path(args.hardware_smoke_dir) / default_name


def _check_hardware_smoke_report(
    path: Path,
    *,
    action: str,
    issues: list[dict[str, str]],
    allow_missing: bool,
    max_age_hours: float,
    require_aubo_motion_confirmation: bool = False,
    require_gripper_motion_confirmation: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "ok": False,
        "required_action": action,
    }
    if not path.exists():
        level = "warning" if allow_missing else "error"
        issues.append(_issue(level, f"hardware smoke report is missing for {action}: {path}"))
        result["skipped"] = allow_missing
        return result
    try:
        report = _load_json(path)
    except Exception as exc:
        issues.append(_issue("error", f"hardware smoke report for {action} is unreadable: {type(exc).__name__}: {exc}"))
        return result

    result.update(
        {
            "action": report.get("action"),
            "report_ok": bool(report.get("ok")),
            "execute": bool(report.get("execute")),
            "dry_run": bool(report.get("dry_run")),
            "confirm_real_hardware": bool(report.get("confirm_real_hardware")),
            "confirm_aubo_motion": bool(report.get("confirm_aubo_motion")),
            "confirm_gripper_motion": bool(report.get("confirm_gripper_motion")),
            "created_at": report.get("created_at", ""),
        }
    )
    if report.get("action") != action:
        issues.append(_issue("error", f"hardware smoke report action mismatch for {path}: {report.get('action')!r} != {action!r}"))
    if not report.get("ok"):
        issues.append(_issue("error", f"hardware smoke report for {action} is not ok"))
    if not report.get("execute"):
        issues.append(_issue("error", f"hardware smoke report for {action} was not run with --execute"))
    if report.get("dry_run") is not False:
        issues.append(_issue("error", f"hardware smoke report for {action} is dry-run; real execute needs live hardware smoke"))
    if not report.get("confirm_real_hardware"):
        issues.append(_issue("error", f"hardware smoke report for {action} lacks --confirm-real-hardware"))
    if require_aubo_motion_confirmation and not report.get("confirm_aubo_motion"):
        issues.append(_issue("error", f"hardware smoke report for {action} lacks --confirm-aubo-motion"))
    if require_gripper_motion_confirmation and not report.get("confirm_gripper_motion"):
        issues.append(_issue("error", f"hardware smoke report for {action} lacks --confirm-gripper-motion"))

    try:
        created_at = _parse_timestamp(report.get("created_at"))
    except Exception as exc:
        issues.append(_issue("error", f"hardware smoke report for {action} has invalid created_at: {exc}"))
    else:
        age_hours = (datetime.now(timezone.utc) - created_at).total_seconds() / 3600.0
        result["age_hours"] = age_hours
        if age_hours < -0.1:
            issues.append(_issue("error", f"hardware smoke report for {action} is dated in the future"))
        if max_age_hours > 0 and age_hours > max_age_hours:
            issues.append(
                _issue(
                    "error",
                    f"hardware smoke report for {action} is older than {max_age_hours:g} hours; rerun the smoke check",
                )
            )

    if action == "aubo-state":
        aubo = report.get("aubo", {})
        result["aubo_connected"] = bool(aubo.get("connected")) if isinstance(aubo, dict) else False
        if not result["aubo_connected"]:
            issues.append(_issue("error", "AUBO smoke report does not show a live connection"))
    elif action == "aubo-safe-point":
        aubo = report.get("aubo", {})
        motion = report.get("aubo_motion", {})
        result["aubo_connected"] = bool(aubo.get("connected")) if isinstance(aubo, dict) else False
        result["aubo_motion_command"] = motion.get("command") if isinstance(motion, dict) else None
        result["aubo_motion_safety_ok"] = bool(motion.get("safety_ok")) if isinstance(motion, dict) else False
        if not result["aubo_connected"]:
            issues.append(_issue("error", "AUBO safe-point smoke report does not show a live connection"))
        if result["aubo_motion_command"] != "move_linear":
            issues.append(_issue("error", f"AUBO safe-point smoke report command mismatch: {result['aubo_motion_command']!r}"))
        if not result["aubo_motion_safety_ok"]:
            reasons = motion.get("safety_reasons", []) if isinstance(motion, dict) else []
            issues.append(_issue("error", f"AUBO safe-point smoke report did not pass safety checks: {reasons}"))
    elif action == "gripper-state":
        state = report.get("gripper_state", {})
        result["gripper_checksum_ok"] = bool(state.get("checksum_ok")) if isinstance(state, dict) else False
        result["gripper_has_fault"] = bool(state.get("has_fault")) if isinstance(state, dict) else True
        if not isinstance(state, dict) or not state:
            issues.append(_issue("error", "gripper-state smoke report is missing parsed gripper_state data"))
        elif not state.get("checksum_ok"):
            issues.append(_issue("error", "gripper-state smoke report checksum is not ok"))
        elif state.get("has_fault"):
            issues.append(_issue("error", f"gripper-state smoke report shows a fault: {state.get('fault_names', [])}"))
    elif action.startswith("gripper-"):
        gripper_action = report.get("gripper_action", {})
        expected_command = action.removeprefix("gripper-")
        result["gripper_command"] = gripper_action.get("command") if isinstance(gripper_action, dict) else None
        if result["gripper_command"] != expected_command:
            issues.append(_issue("error", f"{action} smoke report command mismatch: {result['gripper_command']!r}"))

    report_errors = [
        item
        for item in issues
        if item["level"] == "error"
        and (
            f"for {action}" in item["message"]
            or action in item["message"]
            or (action == "aubo-state" and "AUBO smoke" in item["message"])
            or (action == "aubo-safe-point" and item["message"].startswith("AUBO safe-point smoke"))
            or (action == "gripper-state" and item["message"].startswith("gripper-state smoke"))
        )
    ]
    result["ok"] = not report_errors
    return result


def _check_hardware_smoke(args: argparse.Namespace, issues: list[dict[str, str]]) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "required": not args.allow_missing_hardware_smoke,
        "require_aubo_motion_smoke": bool(args.require_aubo_motion_smoke),
        "require_gripper_motion_smoke": bool(args.require_gripper_motion_smoke),
        "max_age_hours": args.hardware_smoke_max_age_hours,
        "reports": {},
    }
    reports = checks["reports"]
    reports["aubo_state"] = _check_hardware_smoke_report(
        _hardware_smoke_path(args, "aubo_state_report", "aubo_state.json"),
        action="aubo-state",
        issues=issues,
        allow_missing=args.allow_missing_hardware_smoke,
        max_age_hours=args.hardware_smoke_max_age_hours,
    )
    if args.require_aubo_motion_smoke:
        reports["aubo_safe_point"] = _check_hardware_smoke_report(
            _hardware_smoke_path(args, "aubo_safe_point_report", "aubo_safe_point.json"),
            action="aubo-safe-point",
            issues=issues,
            allow_missing=args.allow_missing_hardware_smoke,
            max_age_hours=args.hardware_smoke_max_age_hours,
            require_aubo_motion_confirmation=True,
        )
    reports["gripper_state"] = _check_hardware_smoke_report(
        _hardware_smoke_path(args, "gripper_state_report", "gripper_state.json"),
        action="gripper-state",
        issues=issues,
        allow_missing=args.allow_missing_hardware_smoke,
        max_age_hours=args.hardware_smoke_max_age_hours,
    )
    if args.require_gripper_motion_smoke:
        reports["gripper_open"] = _check_hardware_smoke_report(
            _hardware_smoke_path(args, "gripper_open_report", "gripper_open.json"),
            action="gripper-open",
            issues=issues,
            allow_missing=args.allow_missing_hardware_smoke,
            max_age_hours=args.hardware_smoke_max_age_hours,
            require_gripper_motion_confirmation=True,
        )
        reports["gripper_close"] = _check_hardware_smoke_report(
            _hardware_smoke_path(args, "gripper_close_report", "gripper_close.json"),
            action="gripper-close",
            issues=issues,
            allow_missing=args.allow_missing_hardware_smoke,
            max_age_hours=args.hardware_smoke_max_age_hours,
            require_gripper_motion_confirmation=True,
        )
    checks["ok"] = all(report.get("ok") or report.get("skipped") for report in reports.values())
    return checks


def _check_bringup(args: argparse.Namespace, issues: list[dict[str, str]]) -> dict[str, Any]:
    manifest_path = _project_path(args.bringup_manifest) if args.bringup_manifest else _latest_bringup_manifest(_project_path(args.bringup_dir))
    result: dict[str, Any] = {"path": str(manifest_path) if manifest_path else "", "exists": bool(manifest_path and manifest_path.exists()), "ok": False}
    if manifest_path is None or not manifest_path.exists():
        issues.append(_issue("error", f"bringup manifest not found under {_project_path(args.bringup_dir)}"))
        return result
    try:
        manifest = _load_json(manifest_path)
    except Exception as exc:
        issues.append(_issue("error", f"bringup manifest is unreadable: {type(exc).__name__}: {exc}"))
        return result
    result.update(
        {
            "ok": bool(manifest.get("ok")),
            "manifest_ok": bool(manifest.get("ok")),
            "run_official_demo": bool(manifest.get("run_official_demo")),
            "run_example": bool(manifest.get("run_example")),
            "no_hardware_motion": bool(manifest.get("no_hardware_motion")),
            "official_demo_verified": _official_demo_verified(manifest),
            "next_actions": manifest.get("next_actions", []),
        }
    )
    if not result["manifest_ok"] and not args.allow_failed_bringup:
        issues.append(_issue("error", "latest bringup manifest is not ok"))
    if not result["official_demo_verified"] and not args.allow_unverified_official_demo:
        issues.append(_issue("error", "official AnyGrasp demo has not been verified in the bringup manifest"))
    return result


def _candidate_package_from_log(log: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    package = log.get("latest_candidate_package")
    if package is None and log.get("generated_candidate_packages"):
        package = log["generated_candidate_packages"][-1]
    latest = package.get("latest") if isinstance(package, dict) else None
    if isinstance(latest, dict):
        return {
            "candidate_file": _project_path(latest.get("top_grasps", "")),
            "top_grasp_file": _project_path(latest.get("top_grasp", "")),
            "metadata_file": _project_path(latest.get("metadata", "")),
        }
    return {
        "candidate_file": output_dir / "top_grasps.npy",
        "top_grasp_file": output_dir / "top_grasp.npy",
        "metadata_file": output_dir / "top_grasps_metadata.json",
    }


def _check_execution_log(args: argparse.Namespace, issues: list[dict[str, str]]) -> tuple[dict[str, Any], dict[str, Path] | None]:
    log_path = _project_path(args.execution_log)
    result: dict[str, Any] = {"path": str(log_path), "exists": log_path.exists(), "ok": False}
    if not log_path.exists():
        issues.append(_issue("error", f"closed-loop execution log is missing: {log_path}"))
        return result, None
    try:
        log = _load_json(log_path)
    except Exception as exc:
        issues.append(_issue("error", f"closed-loop execution log is unreadable: {type(exc).__name__}: {exc}"))
        return result, None
    observation_source = log.get("observation_source")
    provider = log.get("provider")
    execution_stage = log.get("execution_stage")
    dry_run = bool(log.get("dry_run"))
    run_result = log.get("result")
    stage_completion = log.get("stage_completion", {})
    result.update(
        {
            "ok": True,
            "result": run_result,
            "dry_run": dry_run,
            "provider": provider,
            "observation_source": observation_source,
            "execution_stage": execution_stage,
            "stage_completion": stage_completion if isinstance(stage_completion, dict) else {},
            "failure_count": len(log.get("failures", [])),
        }
    )
    if provider == "mock":
        issues.append(_issue("error", "latest closed-loop log used mock provider; real execute needs AnyGrasp, GraspNet, or replay candidates"))
    if observation_source == "example" and not args.allow_example_observation:
        issues.append(_issue("error", "latest closed-loop log used official example data, not live RealSense"))
    if observation_source not in {"realsense", "files", "example"}:
        issues.append(_issue("error", f"unknown or missing observation_source in execution log: {observation_source!r}"))
    if run_result not in {"success", "stage_complete"}:
        issues.append(_issue("error", f"latest closed-loop log result is not success/stage_complete: {run_result!r}"))
    if result["failure_count"] and not args.allow_logged_failures:
        issues.append(_issue("error", "latest closed-loop log contains failures"))
    if not dry_run and not (isinstance(stage_completion, dict) and stage_completion.get("stage") in {"plan-only", "pre-grasp", "approach", "empty-path"}):
        issues.append(_issue("error", "latest closed-loop log was not dry-run and was not a staged bringup completion"))
    candidate_package = _candidate_package_from_log(log, _project_path(log.get("output_dir", args.output_dir)))
    return result, candidate_package


def _check_candidate_package(args: argparse.Namespace, candidate_paths: dict[str, Path] | None, issues: list[dict[str, str]]) -> dict[str, Any]:
    paths = candidate_paths or {
        "candidate_file": _project_path(args.candidate_file),
        "top_grasp_file": _project_path(args.top_grasp_file),
        "metadata_file": _project_path(args.metadata_file),
    }
    try:
        report = validate_package(
            paths["candidate_file"],
            paths["metadata_file"],
            top_grasp_file=paths["top_grasp_file"],
            package_root=args.package_root,
            check_input_files=args.check_input_files,
            T_base_camera_path=_project_path(args.T_base_camera),
            T_grasp_tcp_path=_project_path(args.T_grasp_tcp),
            workspace_config=_project_path(args.workspace_config),
            speed_scale=args.speed_scale,
            require_safe_candidate=True,
            max_candidates=args.max_candidates,
        )
    except Exception as exc:
        issues.append(_issue("error", f"candidate package validation raised {type(exc).__name__}: {exc}"))
        return {"ok": False, "exception": f"{type(exc).__name__}: {exc}", "paths": {key: str(value) for key, value in paths.items()}}
    if not report["ok"]:
        for item in report.get("issues", []):
            issues.append(_issue("error", f"candidate package: {item.get('message', item)}"))
    return report


def _check_candidate_review(
    args: argparse.Namespace,
    candidate_paths: dict[str, Path] | None,
    candidate_package: dict[str, Any],
    issues: list[dict[str, str]],
) -> dict[str, Any]:
    review_path = _project_path(args.candidate_review)
    result: dict[str, Any] = {"path": str(review_path), "exists": review_path.exists(), "ok": False}
    if args.allow_missing_candidate_review:
        result["skipped"] = True
        issues.append(_issue("warning", "candidate visual review gate was explicitly bypassed"))
        return result
    if not review_path.exists():
        issues.append(_issue("error", f"candidate visual review report is missing: {review_path}"))
        return result
    try:
        review = _load_json(review_path)
    except Exception as exc:
        issues.append(_issue("error", f"candidate visual review report is unreadable: {type(exc).__name__}: {exc}"))
        return result

    reviewed_candidate = _project_path(review.get("candidate_file", ""))
    reviewed_top = _project_path(review.get("top_grasp_file", ""))
    reviewed_metadata = _project_path(review.get("metadata_file", ""))
    paths = candidate_paths or {
        "candidate_file": _project_path(args.candidate_file),
        "top_grasp_file": _project_path(args.top_grasp_file),
        "metadata_file": _project_path(args.metadata_file),
    }
    validation = review.get("candidate_validation", {})
    visualization = review.get("visualization", {})
    visualized_candidate = _project_path(visualization.get("candidate_file", "")) if isinstance(visualization, dict) else Path("")
    visualized_top = _project_path(visualization.get("top_grasp_file", "")) if isinstance(visualization, dict) else Path("")
    visualized_metadata = _project_path(visualization.get("metadata_file", "")) if isinstance(visualization, dict) else Path("")
    result.update(
        {
            "approved": bool(review.get("approved")),
            "operator": review.get("operator", ""),
            "reviewed_at": review.get("reviewed_at", ""),
            "visualization_method": review.get("visualization_method", ""),
            "visualization_report": review.get("visualization_report", ""),
            "visualization_ok": bool(visualization.get("ok")) if isinstance(visualization, dict) else False,
            "visualization_candidate_file_matches": visualized_candidate == paths["candidate_file"],
            "visualization_top_grasp_file_matches": visualized_top == paths["top_grasp_file"],
            "visualization_metadata_file_matches": visualized_metadata == paths["metadata_file"],
            "candidate_validation_ok": bool(validation.get("ok")) if isinstance(validation, dict) else False,
            "candidate_file_matches": reviewed_candidate == paths["candidate_file"],
            "top_grasp_file_matches": reviewed_top == paths["top_grasp_file"],
            "metadata_file_matches": reviewed_metadata == paths["metadata_file"],
        }
    )
    if not result["approved"]:
        issues.append(_issue("error", "candidate visual review is not approved"))
    if not result["operator"]:
        issues.append(_issue("error", "candidate visual review is missing operator"))
    if not result["candidate_validation_ok"]:
        issues.append(_issue("error", "candidate visual review did not include a passing candidate validation"))
    if not result["visualization_ok"]:
        issues.append(_issue("error", "candidate visual review did not include a passing visualization report"))
    if not result["visualization_candidate_file_matches"]:
        issues.append(_issue("error", f"candidate visualization candidate_file does not match current package: {visualized_candidate} != {paths['candidate_file']}"))
    if not result["visualization_top_grasp_file_matches"]:
        issues.append(_issue("error", f"candidate visualization top_grasp_file does not match current package: {visualized_top} != {paths['top_grasp_file']}"))
    if not result["visualization_metadata_file_matches"]:
        issues.append(_issue("error", f"candidate visualization metadata_file does not match current package: {visualized_metadata} != {paths['metadata_file']}"))
    if not result["candidate_file_matches"]:
        issues.append(_issue("error", f"candidate visual review candidate_file does not match current package: {reviewed_candidate} != {paths['candidate_file']}"))
    if not result["top_grasp_file_matches"]:
        issues.append(_issue("error", f"candidate visual review top_grasp_file does not match current package: {reviewed_top} != {paths['top_grasp_file']}"))
    if not result["metadata_file_matches"]:
        issues.append(_issue("error", f"candidate visual review metadata_file does not match current package: {reviewed_metadata} != {paths['metadata_file']}"))
    safety = candidate_package.get("safety") if isinstance(candidate_package, dict) else None
    reviewed_safety = validation.get("safety") if isinstance(validation, dict) else None
    result["safe_candidate_count"] = safety.get("safe_candidate_count") if isinstance(safety, dict) else None
    result["reviewed_safe_candidate_count"] = reviewed_safety.get("safe_candidate_count") if isinstance(reviewed_safety, dict) else None
    if result["safe_candidate_count"] != result["reviewed_safe_candidate_count"]:
        issues.append(_issue("error", "candidate visual review safety result does not match current candidate package validation"))
    result["ok"] = all(
        [
            result["approved"],
            bool(result["operator"]),
            result["visualization_ok"],
            result["visualization_candidate_file_matches"],
            result["visualization_top_grasp_file_matches"],
            result["visualization_metadata_file_matches"],
            result["candidate_validation_ok"],
            result["candidate_file_matches"],
            result["top_grasp_file_matches"],
            result["metadata_file_matches"],
            result["safe_candidate_count"] == result["reviewed_safe_candidate_count"],
        ]
    )
    return result


def _check_calibration_review(args: argparse.Namespace, issues: list[dict[str, str]]) -> dict[str, Any]:
    review_path = _project_path(args.calibration_review)
    result: dict[str, Any] = {"path": str(review_path), "exists": review_path.exists(), "ok": False}
    if args.allow_missing_calibration_review:
        result["skipped"] = True
        issues.append(_issue("warning", "calibration/TCP review gate was explicitly bypassed"))
        return result
    if not review_path.exists():
        issues.append(_issue("error", f"calibration/TCP review report is missing: {review_path}"))
        return result
    try:
        review = _load_json(review_path)
    except Exception as exc:
        issues.append(_issue("error", f"calibration/TCP review report is unreadable: {type(exc).__name__}: {exc}"))
        return result

    validation = review.get("transform_validation", {})
    reviewed_base = _project_path(review.get("T_base_camera", ""))
    reviewed_tcp = _project_path(review.get("T_grasp_tcp", ""))
    current_base = _project_path(args.T_base_camera)
    current_tcp = _project_path(args.T_grasp_tcp)
    result.update(
        {
            "approved": bool(review.get("approved")),
            "operator": review.get("operator", ""),
            "reviewed_at": review.get("reviewed_at", ""),
            "review_method": review.get("review_method", ""),
            "validation_ok": bool(validation.get("ok")) if isinstance(validation, dict) else False,
            "T_base_camera_matches": reviewed_base == current_base,
            "T_grasp_tcp_matches": reviewed_tcp == current_tcp,
        }
    )
    if not result["approved"]:
        issues.append(_issue("error", "calibration/TCP review is not approved"))
    if not result["operator"]:
        issues.append(_issue("error", "calibration/TCP review is missing operator"))
    if not result["validation_ok"]:
        issues.append(_issue("error", "calibration/TCP review did not include passing transform validation"))
    if not result["T_base_camera_matches"]:
        issues.append(_issue("error", f"calibration/TCP review T_base_camera does not match current file: {reviewed_base} != {current_base}"))
    if not result["T_grasp_tcp_matches"]:
        issues.append(_issue("error", f"calibration/TCP review T_grasp_tcp does not match current file: {reviewed_tcp} != {current_tcp}"))

    T_base_report = validation.get("T_base_camera") if isinstance(validation, dict) else None
    T_tcp_report = validation.get("T_grasp_tcp") if isinstance(validation, dict) else None
    result["T_base_camera_validation_ok"] = bool(T_base_report.get("ok")) if isinstance(T_base_report, dict) else False
    result["T_grasp_tcp_validation_ok"] = bool(T_tcp_report.get("ok")) if isinstance(T_tcp_report, dict) else False
    if not result["T_base_camera_validation_ok"]:
        issues.append(_issue("error", "calibration/TCP review T_base_camera validation is not ok"))
    if not result["T_grasp_tcp_validation_ok"]:
        issues.append(_issue("error", "calibration/TCP review T_grasp_tcp validation is not ok"))

    result["ok"] = all(
        [
            result["approved"],
            bool(result["operator"]),
            result["validation_ok"],
            result["T_base_camera_matches"],
            result["T_grasp_tcp_matches"],
            result["T_base_camera_validation_ok"],
            result["T_grasp_tcp_validation_ok"],
        ]
    )
    return result


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    bringup = _check_bringup(args, issues)
    hardware_smoke = _check_hardware_smoke(args, issues)
    transforms = {
        "T_base_camera": _check_transform(_project_path(args.T_base_camera), "T_base_camera", issues),
        "T_grasp_tcp": _check_transform(_project_path(args.T_grasp_tcp), "T_grasp_tcp", issues),
    }
    calibration_review = _check_calibration_review(args, issues)
    execution_log, candidate_paths = _check_execution_log(args, issues)
    candidate_package = _check_candidate_package(args, candidate_paths, issues)
    candidate_review = _check_candidate_review(args, candidate_paths, candidate_package, issues)
    errors = [item for item in issues if item["level"] == "error"]
    return {
        "schema_version": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "no_hardware_motion": True,
        "ok": not errors,
        "bringup": bringup,
        "hardware_smoke": hardware_smoke,
        "transforms": transforms,
        "calibration_review": calibration_review,
        "execution_log": execution_log,
        "candidate_package": candidate_package,
        "candidate_review": candidate_review,
        "issues": issues,
        "error_count": len(errors),
        "next_action": "Review the issues and rerun bringup/dry-run/staged checks before execute." if errors else "Pre-execute gate passed; final onsite human safety review is still required before execute.",
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        "Pre-execute gate",
        f"ok: {report['ok']}",
        f"no_hardware_motion: {report['no_hardware_motion']}",
        f"bringup_manifest_ok: {report['bringup'].get('manifest_ok')}",
        f"official_demo_verified: {report['bringup'].get('official_demo_verified')}",
        f"hardware_smoke_ok: {report['hardware_smoke'].get('ok')}",
        f"hardware_smoke_requires_aubo_motion: {report['hardware_smoke'].get('require_aubo_motion_smoke')}",
        f"hardware_smoke_requires_motion: {report['hardware_smoke'].get('require_gripper_motion_smoke')}",
        f"calibration_review_ok: {report['calibration_review'].get('ok')}",
        f"execution_log_result: {report['execution_log'].get('result')}",
        f"execution_log_observation_source: {report['execution_log'].get('observation_source')}",
        f"candidate_package_ok: {report['candidate_package'].get('ok')}",
        f"candidate_review_ok: {report['candidate_review'].get('ok')}",
    ]
    safety = report["candidate_package"].get("safety")
    if isinstance(safety, dict):
        lines.append(f"safe_candidate_count: {safety.get('safe_candidate_count')}/{safety.get('checked_candidate_count')}")
    if report["issues"]:
        lines.append("issues:")
        lines.extend(f"- {item['level']}: {item['message']}" for item in report["issues"])
    lines.append(f"next_action: {report['next_action']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bringup-dir", default="output/bringup")
    parser.add_argument("--bringup-manifest", default="")
    parser.add_argument("--allow-failed-bringup", action="store_true")
    parser.add_argument("--allow-unverified-official-demo", action="store_true")
    parser.add_argument("--hardware-smoke-dir", default="output/hardware_smoke")
    parser.add_argument("--aubo-state-report", default="")
    parser.add_argument("--aubo-safe-point-report", default="")
    parser.add_argument("--gripper-state-report", default="")
    parser.add_argument("--gripper-open-report", default="")
    parser.add_argument("--gripper-close-report", default="")
    parser.add_argument("--hardware-smoke-max-age-hours", type=float, default=24.0)
    parser.add_argument("--allow-missing-hardware-smoke", action="store_true")
    parser.add_argument("--require-aubo-motion-smoke", action="store_true")
    parser.add_argument("--require-gripper-motion-smoke", action="store_true")
    parser.add_argument("--execution-log", default="output/closed_loop_execution_log.json")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--candidate-file", default="output/top_grasps.npy")
    parser.add_argument("--top-grasp-file", default="output/top_grasp.npy")
    parser.add_argument("--metadata-file", default="output/top_grasps_metadata.json")
    parser.add_argument("--calibration-review", default="output/calibration_review.json")
    parser.add_argument("--allow-missing-calibration-review", action="store_true")
    parser.add_argument("--candidate-review", default="output/candidate_review.json")
    parser.add_argument("--allow-missing-candidate-review", action="store_true")
    parser.add_argument("--package-root", default=".")
    parser.add_argument("--check-input-files", action="store_true")
    parser.add_argument("--allow-example-observation", action="store_true")
    parser.add_argument("--allow-logged-failures", action="store_true")
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="calibration/T_grasp_tcp.npy")
    parser.add_argument("--workspace-config", default="config/grasp_safety.yaml")
    parser.add_argument("--speed-scale", type=float, default=0.20)
    parser.add_argument("--max-candidates", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args)
    text = json.dumps(report, indent=2) if args.json else format_report(report)
    print(text)
    if args.output:
        output = _project_path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
