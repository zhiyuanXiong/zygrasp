"""Validate saved grasp candidate packages before replay or execution dry-run."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import COORDINATE_FRAME, UNIT_LENGTH, GraspCandidate, load_candidates, validate_transform
from safety_guard import check_path_safety, check_speed_scale, load_safety_config, plan_path


def _issue(level: str, message: str) -> dict[str, str]:
    return {"level": level, "message": message}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"metadata file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"metadata file must contain a JSON object: {path}")
    return data


def _load_matrix_stack(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"candidate file not found: {path}")
    arr = np.load(path)
    matrices = arr[None, :, :] if arr.shape == (4, 4) else arr
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(f"{path} must have shape (4, 4) or (N, 4, 4), got {arr.shape}")
    return np.asarray(matrices, dtype=float)


def _resolve_package_path(path_value: str, package_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return package_root / path


def _numeric_metadata_value(item: dict[str, Any], key: str, idx: int, issues: list[dict[str, str]]) -> None:
    if key not in item:
        issues.append(_issue("error", f"candidate metadata {idx} missing '{key}'"))
        return
    try:
        float(item[key])
    except (TypeError, ValueError):
        issues.append(_issue("error", f"candidate metadata {idx} '{key}' is not numeric: {item[key]!r}"))


def _validate_metadata(metadata: dict[str, Any], matrix_count: int, issues: list[dict[str, str]]) -> None:
    if metadata.get("unit_length") != UNIT_LENGTH:
        issues.append(_issue("error", f"metadata unit_length must be '{UNIT_LENGTH}', got {metadata.get('unit_length')!r}"))

    frames = metadata.get("coordinate_frames", {})
    if not isinstance(frames, dict) or "T_camera_grasp" not in frames:
        issues.append(_issue("error", "metadata.coordinate_frames.T_camera_grasp is missing"))
    formula = frames.get("execution_formula") if isinstance(frames, dict) else None
    if formula != "T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp":
        issues.append(_issue("error", "metadata.coordinate_frames.execution_formula is missing or does not match the project convention"))

    candidates = metadata.get("candidates", [])
    if not isinstance(candidates, list):
        issues.append(_issue("error", "metadata.candidates must be a list"))
        return
    if len(candidates) != matrix_count:
        issues.append(_issue("error", f"metadata candidate count {len(candidates)} does not match matrix count {matrix_count}"))
    for idx, item in enumerate(candidates):
        if not isinstance(item, dict):
            issues.append(_issue("error", f"candidate metadata {idx} must be an object"))
            continue
        _numeric_metadata_value(item, "score", idx, issues)
        _numeric_metadata_value(item, "width", idx, issues)
        _numeric_metadata_value(item, "rank", idx, issues)
        if item.get("coordinate_frame") != COORDINATE_FRAME:
            issues.append(_issue("error", f"candidate metadata {idx} coordinate_frame must be '{COORDINATE_FRAME}'"))
        if item.get("unit_length") != UNIT_LENGTH:
            issues.append(_issue("error", f"candidate metadata {idx} unit_length must be '{UNIT_LENGTH}'"))
        if not item.get("source"):
            issues.append(_issue("error", f"candidate metadata {idx} missing source"))


def _validate_input_files(metadata: dict[str, Any], package_root: Path, issues: list[dict[str, str]]) -> None:
    paths = metadata.get("input_frame_paths", {})
    if not isinstance(paths, dict):
        issues.append(_issue("error", "metadata.input_frame_paths must be an object when --check-input-files is used"))
        return
    for label, value in paths.items():
        if not value:
            continue
        resolved = _resolve_package_path(str(value), package_root)
        if not resolved.exists():
            issues.append(_issue("error", f"input frame path for {label} does not exist: {resolved}"))


def _load_transform_or_identity(path: str | Path | None, name: str, allow_identity: bool) -> tuple[np.ndarray | None, str]:
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"{name} not found: {p}")
        mat = np.load(p) if p.suffix.lower() == ".npy" else np.loadtxt(p)
        return validate_transform(mat, name), str(p)
    if allow_identity:
        return np.eye(4, dtype=float), "identity_for_dry_run_only"
    return None, "not_checked"


def _run_transform_and_safety_checks(
    candidates: list[GraspCandidate],
    *,
    T_base_camera: np.ndarray,
    T_grasp_tcp: np.ndarray,
    workspace_config: str | Path | None,
    speed_scale: float,
    max_candidates: int | None,
) -> dict[str, Any]:
    safety = load_safety_config(workspace_config)
    speed_result = check_speed_scale(speed_scale, safety)
    checks: list[dict[str, Any]] = []
    safe_count = 0
    for candidate in candidates[:max_candidates]:
        item: dict[str, Any] = {
            "rank": candidate.rank,
            "score": candidate.score,
            "width_m": candidate.width,
            "collision_free": candidate.collision_free,
        }
        if candidate.collision_free is False:
            item.update({"safe": False, "reasons": ["collision_free is False"]})
            checks.append(item)
            continue
        T_base_tcp = T_base_camera @ candidate.T_camera_grasp @ T_grasp_tcp
        path = plan_path(T_base_tcp, safety)
        result = check_path_safety(path, safety)
        item.update(
            {
                "safe": result.ok,
                "reasons": list(result.reasons),
                "T_base_tcp_translation_m": np.asarray(T_base_tcp[:3, 3], dtype=float).tolist(),
                "planned_path_translations_m": {
                    label: np.asarray(pose[:3, 3], dtype=float).tolist() for label, pose in path.as_labeled_steps()
                },
            }
        )
        safe_count += int(result.ok)
        checks.append(item)
    return {
        "workspace_config": str(workspace_config) if workspace_config else "",
        "speed_scale": speed_scale,
        "speed_scale_ok": speed_result.ok,
        "speed_scale_reasons": list(speed_result.reasons),
        "checked_candidate_count": len(checks),
        "safe_candidate_count": safe_count,
        "candidates": checks,
    }


def validate_package(
    candidate_file: str | Path,
    metadata_file: str | Path,
    *,
    top_grasp_file: str | Path | None = None,
    package_root: str | Path = ".",
    check_input_files: bool = False,
    T_base_camera_path: str | Path | None = None,
    T_grasp_tcp_path: str | Path | None = None,
    allow_identity_tcp_dry_run: bool = False,
    workspace_config: str | Path | None = None,
    speed_scale: float = 0.20,
    require_safe_candidate: bool = False,
    max_candidates: int | None = None,
) -> dict[str, Any]:
    """Return a validation report for a saved top_grasp/top_grasps package."""
    candidate_path = Path(candidate_file)
    metadata_path = Path(metadata_file)
    package_root_path = Path(package_root).resolve()
    issues: list[dict[str, str]] = []

    matrices = _load_matrix_stack(candidate_path)
    for idx, matrix in enumerate(matrices):
        try:
            validate_transform(matrix, f"{candidate_path.name}[{idx}]")
        except ValueError as exc:
            issues.append(_issue("error", str(exc)))

    top_path = Path(top_grasp_file) if top_grasp_file else candidate_path.with_name("top_grasp.npy")
    if top_path.exists():
        top = np.load(top_path)
        try:
            validate_transform(top, top_path.name)
            if matrices.size and not np.allclose(top, matrices[0], atol=1e-8):
                issues.append(_issue("error", f"{top_path} does not match the first matrix in {candidate_path}"))
        except ValueError as exc:
            issues.append(_issue("error", str(exc)))
    else:
        issues.append(_issue("error", f"top_grasp file not found: {top_path}"))

    metadata = _load_json(metadata_path)
    _validate_metadata(metadata, len(matrices), issues)
    if check_input_files:
        _validate_input_files(metadata, package_root_path, issues)

    candidates = load_candidates(candidate_path, metadata_path, source="replay")
    if max_candidates is not None:
        candidates = candidates[: int(max_candidates)]

    transform_sources = {"T_base_camera": "not_checked", "T_grasp_tcp": "not_checked"}
    safety_report: dict[str, Any] | None = None
    T_base_camera, base_source = _load_transform_or_identity(T_base_camera_path, "T_base_camera", False)
    transform_sources["T_base_camera"] = base_source
    T_grasp_tcp, tcp_source = _load_transform_or_identity(T_grasp_tcp_path, "T_grasp_tcp", allow_identity_tcp_dry_run)
    transform_sources["T_grasp_tcp"] = tcp_source

    if T_base_camera is not None and T_grasp_tcp is not None:
        safety_report = _run_transform_and_safety_checks(
            candidates,
            T_base_camera=T_base_camera,
            T_grasp_tcp=T_grasp_tcp,
            workspace_config=workspace_config,
            speed_scale=speed_scale,
            max_candidates=max_candidates,
        )
        if not safety_report["speed_scale_ok"]:
            issues.extend(_issue("error", reason) for reason in safety_report["speed_scale_reasons"])
        if require_safe_candidate and safety_report["safe_candidate_count"] < 1:
            issues.append(_issue("error", "no candidate passed transform and safety checks"))
    elif require_safe_candidate:
        issues.append(_issue("error", "--require-safe-candidate needs --T-base-camera and --T-grasp-tcp or --allow-identity-tcp-dry-run"))

    errors = [issue for issue in issues if issue["level"] == "error"]
    warnings = [issue for issue in issues if issue["level"] == "warning"]
    return {
        "schema_version": 1,
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "ok": not errors,
        "candidate_file": str(candidate_path),
        "top_grasp_file": str(top_path),
        "metadata_file": str(metadata_path),
        "package_root": str(package_root_path),
        "candidate_count": int(len(matrices)),
        "loaded_candidate_count": int(len(candidates)),
        "top_score": float(candidates[0].score) if candidates else None,
        "top_width_m": float(candidates[0].width) if candidates else None,
        "transform_sources": transform_sources,
        "safety": safety_report,
        "issues": issues,
        "error_count": len(errors),
        "warning_count": len(warnings),
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"candidate_package_ok: {report['ok']}",
        f"candidate_count: {report['candidate_count']}",
        f"top_score: {report['top_score']}",
        f"top_width_m: {report['top_width_m']}",
    ]
    safety = report.get("safety")
    if safety:
        lines.extend(
            [
                f"speed_scale_ok: {safety['speed_scale_ok']}",
                f"safe_candidate_count: {safety['safe_candidate_count']}/{safety['checked_candidate_count']}",
            ]
        )
    if report["issues"]:
        lines.append("issues:")
        for issue in report["issues"]:
            lines.append(f"- {issue['level']}: {issue['message']}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-file", default="output/top_grasps.npy")
    parser.add_argument("--top-grasp-file", default="output/top_grasp.npy")
    parser.add_argument("--metadata-file", default="output/top_grasps_metadata.json")
    parser.add_argument("--package-root", default=".")
    parser.add_argument("--check-input-files", action="store_true")
    parser.add_argument("--T-base-camera", default="")
    parser.add_argument("--T-grasp-tcp", default="")
    parser.add_argument("--allow-identity-tcp-dry-run", action="store_true")
    parser.add_argument("--workspace-config", default="config/grasp_safety.yaml")
    parser.add_argument("--speed-scale", type=float, default=0.20)
    parser.add_argument("--require-safe-candidate", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--report-json", default="")
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = validate_package(
        args.candidate_file,
        args.metadata_file,
        top_grasp_file=args.top_grasp_file,
        package_root=args.package_root,
        check_input_files=args.check_input_files,
        T_base_camera_path=args.T_base_camera or None,
        T_grasp_tcp_path=args.T_grasp_tcp or None,
        allow_identity_tcp_dry_run=args.allow_identity_tcp_dry_run,
        workspace_config=args.workspace_config or None,
        speed_scale=args.speed_scale,
        require_safe_candidate=args.require_safe_candidate,
        max_candidates=args.max_candidates,
    )
    if args.report_json:
        out = Path(args.report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
        if args.report_json:
            print(f"report_json: {args.report_json}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
