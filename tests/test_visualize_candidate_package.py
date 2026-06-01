from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
GRASP_DIR = ROOT / "grasp"
for path in [SCRIPTS_DIR, GRASP_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from grasp_types import GraspCandidate, save_candidates
from visualize_candidate_package import build_parser, build_report


def _candidate():
    T = np.eye(4)
    T[:3, 3] = [0.30, 0.0, 0.24]
    return GraspCandidate.from_pose(T, width=0.04, score=0.9, source="anygrasp", rank=0, collision_free=True)


def _save_rgbd(tmp_path: Path) -> tuple[Path, Path, Path]:
    color = tmp_path / "color.png"
    depth = tmp_path / "depth.png"
    intrinsics = tmp_path / "intrinsics.json"
    Image.fromarray(np.full((6, 6, 3), 180, dtype=np.uint8)).save(color)
    Image.fromarray(np.full((6, 6), 300, dtype=np.uint16)).save(depth)
    intrinsics.write_text(
        json.dumps({"width": 6, "height": 6, "fx": 100.0, "fy": 100.0, "cx": 3.0, "cy": 3.0, "depth_scale": 0.001}),
        encoding="utf-8",
    )
    return color, depth, intrinsics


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


def test_visualize_candidate_package_builds_scene_report(tmp_path):
    color, depth, intrinsics = _save_rgbd(tmp_path)
    package = tmp_path / "package"
    save_candidates(
        [_candidate()],
        package,
        input_frame_paths={"color": str(color), "depth": str(depth)},
        intrinsics_path=str(intrinsics),
    )
    args = build_parser().parse_args(
        [
            "--candidate-file",
            str(package / "top_grasps.npy"),
            "--top-grasp-file",
            str(package / "top_grasp.npy"),
            "--metadata-file",
            str(package / "top_grasps_metadata.json"),
            "--T-base-camera",
            str(_save_identity(tmp_path / "T_base_camera.npy")),
            "--T-grasp-tcp",
            str(_save_identity(tmp_path / "T_grasp_tcp.npy")),
            "--workspace-config",
            str(_workspace(tmp_path / "workspace.yaml")),
            "--require-safe-candidate",
        ]
    )

    report = build_report(args)

    assert report["ok"] is True
    assert report["no_hardware_motion"] is True
    assert report["scene"]["source"] == "rgbd"
    assert report["scene"]["point_count"] > 0
    assert report["visualized_candidate_count"] == 1


def test_visualize_candidate_package_rejects_missing_scene_by_default(tmp_path):
    package = tmp_path / "package"
    save_candidates([_candidate()], package)
    args = build_parser().parse_args(
        [
            "--candidate-file",
            str(package / "top_grasps.npy"),
            "--top-grasp-file",
            str(package / "top_grasp.npy"),
            "--metadata-file",
            str(package / "top_grasps_metadata.json"),
        ]
    )

    report = build_report(args)

    assert report["ok"] is False
    assert any("scene input is unavailable" in issue["message"] for issue in report["issues"])
