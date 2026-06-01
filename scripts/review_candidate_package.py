"""Record a human visual review for a saved grasp candidate package."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from validate_candidate_package import validate_package


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _load_metadata(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"metadata must contain a JSON object: {path}")
    return data


def _input_frame_paths(metadata: dict[str, Any]) -> dict[str, str]:
    paths = metadata.get("input_frame_paths", {})
    return paths if isinstance(paths, dict) else {}


def _load_visualization(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"visualization report must contain a JSON object: {path}")
    return data


def build_review(args: argparse.Namespace) -> dict[str, Any]:
    candidate_file = _project_path(args.candidate_file)
    top_grasp_file = _project_path(args.top_grasp_file)
    metadata_file = _project_path(args.metadata_file)
    visualization_file = _project_path(args.visualization_report)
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
    metadata = _load_metadata(metadata_file)
    visualization = _load_visualization(visualization_file)
    approved = bool(args.approve)
    if approved and not validation["ok"]:
        raise ValueError("cannot approve candidate review because candidate package validation failed")
    if approved and args.require_visualization_report and visualization is None:
        raise ValueError("cannot approve candidate review because visualization report is missing")
    if approved and visualization is not None and not visualization.get("ok"):
        raise ValueError("cannot approve candidate review because visualization report is not ok")
    if approved and visualization is not None:
        if _project_path(visualization.get("candidate_file", "")) != candidate_file:
            raise ValueError("cannot approve candidate review because visualization candidate_file does not match")
        if _project_path(visualization.get("metadata_file", "")) != metadata_file:
            raise ValueError("cannot approve candidate review because visualization metadata_file does not match")
    if approved and not args.operator:
        raise ValueError("--approve requires --operator")
    if approved and not args.note:
        raise ValueError("--approve requires --note describing the visual check")
    return {
        "schema_version": 1,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "approved": approved,
        "operator": args.operator,
        "note": args.note,
        "visualization_method": args.visualization_method,
        "candidate_file": str(candidate_file),
        "top_grasp_file": str(top_grasp_file),
        "metadata_file": str(metadata_file),
        "visualization_report": str(visualization_file),
        "input_frame_paths": _input_frame_paths(metadata),
        "T_base_camera": args.T_base_camera,
        "T_grasp_tcp": args.T_grasp_tcp,
        "visualization": visualization,
        "candidate_validation": validation,
        "next_action": "Run pre-execute; final hardware safety review is still required." if approved else "Review candidates visually and rerun with --approve.",
    }


def format_review(review: dict[str, Any]) -> str:
    validation = review["candidate_validation"]
    safety = validation.get("safety") or {}
    lines = [
        "Candidate visual review",
        f"approved: {review['approved']}",
        f"operator: {review['operator']}",
        f"visualization_method: {review['visualization_method']}",
        f"visualization_report_ok: {bool(review.get('visualization') and review['visualization'].get('ok'))}",
        f"candidate_package_ok: {validation.get('ok')}",
        f"candidate_count: {validation.get('candidate_count')}",
        f"safe_candidate_count: {safety.get('safe_candidate_count')}/{safety.get('checked_candidate_count')}",
        f"report_note: {review['note']}",
        f"next_action: {review['next_action']}",
    ]
    if validation.get("issues"):
        lines.append("issues:")
        lines.extend(f"- {item['level']}: {item['message']}" for item in validation["issues"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-file", default="output/top_grasps.npy")
    parser.add_argument("--top-grasp-file", default="output/top_grasp.npy")
    parser.add_argument("--metadata-file", default="output/top_grasps_metadata.json")
    parser.add_argument("--package-root", default=".")
    parser.add_argument("--check-input-files", action="store_true")
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="calibration/T_grasp_tcp.npy")
    parser.add_argument("--allow-identity-tcp-dry-run", action="store_true")
    parser.add_argument("--workspace-config", default="config/grasp_safety.yaml")
    parser.add_argument("--speed-scale", type=float, default=0.20)
    parser.add_argument("--require-safe-candidate", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=3)
    parser.add_argument("--visualization-method", default="open3d")
    parser.add_argument("--visualization-report", default="output/candidate_visualization.json")
    parser.add_argument("--require-visualization-report", action="store_true")
    parser.add_argument("--operator", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--output", default="output/candidate_review.json")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    review = build_review(args)
    output = _project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(review, indent=2))
    else:
        print(format_review(review))
        print(f"review_json: {output}")
    return 0 if review["approved"] and review["candidate_validation"]["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
