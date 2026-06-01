"""Prepare and optionally show an Open3D visualization for a candidate package."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import load_candidates
from rgbd_utils import rgbd_to_points
from validate_candidate_package import validate_package


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return data


def _resolve_path(value: str | None, package_root: Path) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else package_root / path


def _load_points(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.load(path)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"points file must be Nx3 or Nx6, got {arr.shape}: {path}")
    points = np.asarray(arr[:, :3], dtype=np.float32)
    colors = np.asarray(arr[:, 3:6], dtype=np.float32) if arr.shape[1] >= 6 else None
    if colors is not None and colors.max(initial=0.0) > 1.0:
        colors = colors / 255.0
    return points, colors


def load_scene(args: argparse.Namespace, metadata: dict[str, Any]) -> dict[str, Any]:
    package_root = _project_path(args.package_root).resolve()
    input_paths = metadata.get("input_frame_paths", {})
    if not isinstance(input_paths, dict):
        input_paths = {}
    color_path = _resolve_path(args.color or input_paths.get("color"), package_root)
    depth_path = _resolve_path(args.depth or input_paths.get("depth"), package_root)
    points_path = _resolve_path(args.points or input_paths.get("points"), package_root)
    intrinsics_path = _resolve_path(args.intrinsics or metadata.get("intrinsics_path"), package_root)

    result: dict[str, Any] = {
        "ok": False,
        "source": "none",
        "color": str(color_path) if color_path else "",
        "depth": str(depth_path) if depth_path else "",
        "points": str(points_path) if points_path else "",
        "intrinsics": str(intrinsics_path) if intrinsics_path else "",
        "point_count": 0,
    }
    try:
        if points_path and points_path.exists():
            points, colors = _load_points(points_path)
            result.update({"ok": True, "source": "points", "point_count": int(points.shape[0])})
        elif color_path and depth_path and color_path.exists() and depth_path.exists():
            points, colors, _intrinsics, rgbd_meta = rgbd_to_points(
                color_path,
                depth_path,
                intrinsics_path,
                z_min_m=args.z_min_m,
                z_max_m=args.z_max_m,
            )
            result.update(
                {
                    "ok": True,
                    "source": "rgbd",
                    "point_count": int(points.shape[0]),
                    "rgbd": rgbd_meta,
                }
            )
        else:
            missing = []
            if points_path and not points_path.exists():
                missing.append(str(points_path))
            if color_path and not color_path.exists():
                missing.append(str(color_path))
            if depth_path and not depth_path.exists():
                missing.append(str(depth_path))
            result["reason"] = "missing scene input files" if missing else "metadata has no color/depth or points input paths"
            result["missing"] = missing
            return result
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result

    result["_points"] = points
    result["_colors"] = colors
    return result


def show_open3d(scene: dict[str, Any], candidates: list[Any], frame_size: float) -> bool:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for --show") from exc

    geometries = []
    points = scene.get("_points")
    colors = scene.get("_colors")
    if points is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=float))
        geometries.append(pcd)
    for candidate in candidates:
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=frame_size)
        frame.transform(candidate.T_camera_grasp)
        geometries.append(frame)
    o3d.visualization.draw_geometries(geometries)
    return True


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    candidate_file = _project_path(args.candidate_file)
    top_grasp_file = _project_path(args.top_grasp_file)
    metadata_file = _project_path(args.metadata_file)
    validation = validate_package(
        candidate_file,
        metadata_file,
        top_grasp_file=top_grasp_file,
        package_root=args.package_root,
        check_input_files=args.check_input_files,
        T_base_camera_path=_project_path(args.T_base_camera) if args.T_base_camera else None,
        T_grasp_tcp_path=_project_path(args.T_grasp_tcp) if args.T_grasp_tcp else None,
        allow_identity_tcp_dry_run=args.allow_identity_tcp_dry_run,
        workspace_config=_project_path(args.workspace_config) if args.workspace_config else None,
        speed_scale=args.speed_scale,
        require_safe_candidate=args.require_safe_candidate,
        max_candidates=args.max_candidates,
    )
    metadata = _load_json(metadata_file)
    candidates = load_candidates(candidate_file, metadata_file, source="replay")[: args.max_candidates]
    scene = load_scene(args, metadata)
    show_opened = False
    issues: list[dict[str, str]] = []
    if not validation["ok"]:
        issues.append({"level": "error", "message": "candidate package validation failed"})
    if not candidates:
        issues.append({"level": "error", "message": "candidate package has no candidates to visualize"})
    if not scene["ok"] and not args.allow_missing_scene:
        issues.append({"level": "error", "message": f"scene input is unavailable: {scene.get('reason', 'unknown')}"})
    if args.show:
        show_opened = show_open3d(scene, candidates, args.frame_size_m)

    scene_report = {key: value for key, value in scene.items() if not key.startswith("_")}
    errors = [issue for issue in issues if issue["level"] == "error"]
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "no_hardware_motion": True,
        "ok": not errors,
        "candidate_file": str(candidate_file),
        "top_grasp_file": str(top_grasp_file),
        "metadata_file": str(metadata_file),
        "candidate_count": validation.get("candidate_count"),
        "visualized_candidate_count": len(candidates),
        "max_candidates": args.max_candidates,
        "scene": scene_report,
        "show_requested": bool(args.show),
        "open3d_window_opened": show_opened,
        "candidate_validation": validation,
        "issues": issues,
        "error_count": len(errors),
        "next_action": "Visually inspect the Open3D scene, then run review-candidates." if not errors else "Fix candidate package or scene inputs before visual approval.",
    }


def format_report(report: dict[str, Any]) -> str:
    scene = report["scene"]
    lines = [
        "Candidate visualization",
        f"ok: {report['ok']}",
        f"candidate_count: {report['candidate_count']}",
        f"visualized_candidate_count: {report['visualized_candidate_count']}",
        f"scene_source: {scene.get('source')}",
        f"scene_point_count: {scene.get('point_count')}",
        f"show_requested: {report['show_requested']}",
        f"open3d_window_opened: {report['open3d_window_opened']}",
        f"next_action: {report['next_action']}",
    ]
    if report["issues"]:
        lines.append("issues:")
        lines.extend(f"- {item['level']}: {item['message']}" for item in report["issues"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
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
    parser.add_argument("--max-candidates", type=int, default=20)
    parser.add_argument("--color", default="")
    parser.add_argument("--depth", default="")
    parser.add_argument("--points", default="")
    parser.add_argument("--intrinsics", default="")
    parser.add_argument("--z-min-m", type=float, default=0.0)
    parser.add_argument("--z-max-m", type=float, default=1.0)
    parser.add_argument("--frame-size-m", type=float, default=0.04)
    parser.add_argument("--allow-missing-scene", action="store_true")
    parser.add_argument("--show", action="store_true", help="Open an interactive Open3D visualization window.")
    parser.add_argument("--output", default="output/candidate_visualization.json")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report(args)
    output = _project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
        print(f"visualization_json: {output}")
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
