from pathlib import Path
import json
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
GRASP_DIR = ROOT / "grasp"
for path in [SCRIPTS_DIR, GRASP_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from grasp_types import GraspCandidate, save_candidates
from review_candidate_package import build_parser, build_review


def _candidate():
    T = np.eye(4)
    T[:3, 3] = [0.30, 0.0, 0.24]
    return GraspCandidate.from_pose(T, width=0.04, score=0.9, source="anygrasp", rank=0, collision_free=True)


def _save_identity(path: Path) -> Path:
    np.save(path, np.eye(4))
    return path


def _workspace(path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "workspace_bounds:",
                "  xmin: 0.10",
                "  xmax: 0.70",
                "  ymin: -0.35",
                "  ymax: 0.35",
                "  zmin: 0.05",
                "  zmax: 1.20",
                "minimum_tcp_height_m: 0.08",
                "maximum_speed_scale: 0.25",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _visualization_report(path: Path, package_dir: Path, *, ok=True) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "ok": ok,
                "candidate_file": str(package_dir / "top_grasps.npy"),
                "top_grasp_file": str(package_dir / "top_grasp.npy"),
                "metadata_file": str(package_dir / "top_grasps_metadata.json"),
                "visualized_candidate_count": 1,
                "scene": {"ok": True, "source": "rgbd", "point_count": 10},
            }
        ),
        encoding="utf-8",
    )
    return path


def _args(tmp_path, *extra):
    package_dir = tmp_path / "package"
    save_candidates([_candidate()], package_dir)
    visualization = _visualization_report(tmp_path / "candidate_visualization.json", package_dir)
    return build_parser().parse_args(
        [
            "--candidate-file",
            str(package_dir / "top_grasps.npy"),
            "--top-grasp-file",
            str(package_dir / "top_grasp.npy"),
            "--metadata-file",
            str(package_dir / "top_grasps_metadata.json"),
            "--T-base-camera",
            str(_save_identity(tmp_path / "T_base_camera.npy")),
            "--T-grasp-tcp",
            str(_save_identity(tmp_path / "T_grasp_tcp.npy")),
            "--workspace-config",
            str(_workspace(tmp_path / "workspace.yaml")),
            "--visualization-report",
            str(visualization),
            "--require-safe-candidate",
            "--operator",
            "tester",
            "--note",
            "candidate visualized on object",
            *extra,
        ]
    )


def test_review_candidate_package_builds_approved_report(tmp_path):
    review = build_review(_args(tmp_path, "--approve", "--require-visualization-report"))

    assert review["approved"] is True
    assert review["operator"] == "tester"
    assert review["visualization"]["ok"] is True
    assert review["candidate_validation"]["ok"] is True
    assert review["candidate_validation"]["safety"]["safe_candidate_count"] == 1


def test_review_candidate_package_approval_requires_operator(tmp_path):
    args = _args(tmp_path, "--approve")
    args.operator = ""

    with pytest.raises(ValueError, match="--approve requires --operator"):
        build_review(args)


def test_review_candidate_package_requires_visualization_report_for_approval(tmp_path):
    args = _args(tmp_path, "--approve", "--require-visualization-report")
    Path(args.visualization_report).unlink()

    with pytest.raises(ValueError, match="visualization report is missing"):
        build_review(args)
