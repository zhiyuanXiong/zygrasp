from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
GRASP_DIR = ROOT / "grasp"
for path in [SCRIPTS_DIR, GRASP_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from first_grasp_status import build_parser, build_status, format_status
from grasp_types import GraspCandidate, save_candidates


def _candidate():
    T = np.eye(4)
    T[:3, 3] = [0.30, 0.0, 0.24]
    return GraspCandidate.from_pose(T, width=0.04, score=0.9, source="anygrasp", rank=0, collision_free=True)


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


def _bringup(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "ok": True,
                "no_hardware_motion": True,
                "summaries": [{"name": "official_demo", "official_demo_verified": True}],
            }
        ),
        encoding="utf-8",
    )
    return path


def _execution_log(path: Path, package_dir: Path, *, stage: str = "plan-only", live_motion: bool = False) -> Path:
    path.write_text(
        json.dumps(
            {
                "dry_run": not live_motion,
                "provider": "anygrasp",
                "observation_source": "realsense",
                "output_dir": str(package_dir),
                "result": "stage_complete",
                "execution_stage": stage,
                "failures": [],
                "stage_completion": {"stage": stage, "robot_gripper_constructed": live_motion},
                "latest_candidate_package": {
                    "latest": {
                        "top_grasp": str(package_dir / "top_grasp.npy"),
                        "top_grasps": str(package_dir / "top_grasps.npy"),
                        "metadata": str(package_dir / "top_grasps_metadata.json"),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _calibration_review(path: Path, t_base: Path, t_tcp: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "approved": True,
                "operator": "tester",
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
                "T_base_camera": str(t_base),
                "T_grasp_tcp": str(t_tcp),
                "transform_validation": {
                    "ok": True,
                    "T_base_camera": {"ok": True},
                    "T_grasp_tcp": {"ok": True},
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _candidate_review(path: Path, package_dir: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "approved": True,
                "operator": "tester",
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
                "candidate_file": str(package_dir / "top_grasps.npy"),
                "top_grasp_file": str(package_dir / "top_grasp.npy"),
                "metadata_file": str(package_dir / "top_grasps_metadata.json"),
                "visualization": {
                    "ok": True,
                    "candidate_file": str(package_dir / "top_grasps.npy"),
                    "top_grasp_file": str(package_dir / "top_grasp.npy"),
                    "metadata_file": str(package_dir / "top_grasps_metadata.json"),
                },
                "candidate_validation": {
                    "ok": True,
                    "safety": {"safe_candidate_count": 1, "checked_candidate_count": 1},
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _hardware_smoke(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()
    common = {
        "ok": True,
        "created_at": created_at,
        "execute": True,
        "dry_run": False,
        "confirm_real_hardware": True,
    }
    (path / "aubo_state.json").write_text(
        json.dumps({**common, "action": "aubo-state", "aubo": {"connected": True}}),
        encoding="utf-8",
    )
    (path / "aubo_safe_point.json").write_text(
        json.dumps(
            {
                **common,
                "action": "aubo-safe-point",
                "confirm_aubo_motion": True,
                "aubo": {"connected": True},
                "aubo_motion": {"command": "move_linear", "safety_ok": True, "safety_reasons": []},
            }
        ),
        encoding="utf-8",
    )
    (path / "gripper_state.json").write_text(
        json.dumps(
            {
                **common,
                "action": "gripper-state",
                "gripper_state": {"checksum_ok": True, "has_fault": False, "motion_status": 6},
            }
        ),
        encoding="utf-8",
    )
    for action in ["open", "close"]:
        (path / f"gripper_{action}.json").write_text(
            json.dumps(
                {
                    **common,
                    "action": f"gripper-{action}",
                    "confirm_gripper_motion": True,
                    "gripper_action": {"command": action, "speed": 500, "power": 400},
                }
            ),
            encoding="utf-8",
        )
    return path


def _args(tmp_path, *, full=False, stage="plan-only", live_motion=False):
    package_dir = tmp_path / "package"
    save_candidates([_candidate()], package_dir)
    t_base = tmp_path / "T_base_camera.npy"
    t_tcp = tmp_path / "T_grasp_tcp.npy"
    np.save(t_base, np.eye(4))
    np.save(t_tcp, np.eye(4))
    argv = [
        "--T-base-camera",
        str(t_base),
        "--T-grasp-tcp",
        str(t_tcp),
        "--workspace-config",
        str(_workspace(tmp_path / "workspace.yaml")),
        "--bringup-manifest",
        str(_bringup(tmp_path / "bringup" / "ubuntu_bringup_test" / "manifest.json")),
        "--execution-log",
        str(_execution_log(tmp_path / "closed_loop_execution_log.json", package_dir, stage=stage, live_motion=live_motion)),
        "--candidate-file",
        str(package_dir / "top_grasps.npy"),
        "--top-grasp-file",
        str(package_dir / "top_grasp.npy"),
        "--metadata-file",
        str(package_dir / "top_grasps_metadata.json"),
        "--calibration-review",
        str(tmp_path / "calibration_review.json"),
        "--candidate-review",
        str(tmp_path / "candidate_review.json"),
        "--hardware-smoke-dir",
        str(tmp_path / "hardware_smoke"),
    ]
    if full:
        _calibration_review(tmp_path / "calibration_review.json", t_base, t_tcp)
        _candidate_review(tmp_path / "candidate_review.json", package_dir)
        _hardware_smoke(tmp_path / "hardware_smoke")
    return build_parser().parse_args(argv)


def test_first_grasp_status_points_to_missing_hardware_smoke_before_motion(tmp_path):
    report = build_status(_args(tmp_path, full=False))
    text = format_status(report)

    assert report["ready_for_first_staged_motion"] is False
    assert report["ready_for_first_full_execute"] is False
    assert report["next_command"].startswith("bash scripts/run_ubuntu_closed_loop.sh aubo-state")
    assert "- live_hardware_smoke: blocked" in text


def test_first_grasp_status_allows_staged_motion_before_full_execute(tmp_path):
    report = build_status(_args(tmp_path, full=True, stage="plan-only"))

    assert report["ready_for_first_staged_motion"] is True
    assert report["ready_for_first_full_execute"] is False
    assert report["next_command"].endswith("bash scripts/run_ubuntu_closed_loop.sh pre-grasp")


def test_first_grasp_status_does_not_treat_dry_run_empty_path_as_execute_ready(tmp_path):
    report = build_status(_args(tmp_path, full=True, stage="empty-path"))

    assert report["ready_for_first_staged_motion"] is True
    assert report["ready_for_first_full_execute"] is False
    assert report["latest_stage"] == "empty-path"
    assert report["latest_live_motion_stage"] == ""
    assert report["next_command"].endswith("bash scripts/run_ubuntu_closed_loop.sh pre-grasp")


def test_first_grasp_status_recommends_execute_after_live_empty_path(tmp_path):
    report = build_status(_args(tmp_path, full=True, stage="empty-path", live_motion=True))

    assert report["ready_for_first_staged_motion"] is True
    assert report["ready_for_first_full_execute"] is True
    assert report["latest_live_motion_stage"] == "empty-path"
    assert report["next_command"].endswith("bash scripts/run_ubuntu_closed_loop.sh execute")
