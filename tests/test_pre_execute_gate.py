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

from check_pre_execute_gate import build_parser, build_report
from grasp_types import GraspCandidate, save_candidates


def _candidate():
    T = np.eye(4)
    T[:3, 3] = [0.30, 0.0, 0.24]
    return GraspCandidate.from_pose(T, width=0.04, score=0.9, source="anygrasp", rank=0, collision_free=True)


def _save_identity(path: Path) -> Path:
    np.save(path, np.eye(4))
    return path


def _wide_workspace(path: Path) -> Path:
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
                "pre_grasp_offset_m: 0.10",
                "lift_distance_m: 0.08",
                "retreat_distance_m: 0.10",
                "maximum_speed_scale: 0.25",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _bringup_manifest(path: Path, *, ok=True, official=True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "ok": ok,
                "no_hardware_motion": True,
                "run_official_demo": official,
                "run_example": True,
                "summaries": [
                    {"name": "readiness", "ok": True},
                    {"name": "preflight", "ok": True, "ready_for_execute": True},
                    {"name": "official_demo", "ok": official, "official_demo_verified": official},
                ],
                "next_actions": [],
            }
        ),
        encoding="utf-8",
    )
    return path


def _execution_log(path: Path, package_dir: Path, *, provider="anygrasp", observation="realsense", result="stage_complete") -> Path:
    path.write_text(
        json.dumps(
            {
                "dry_run": True,
                "provider": provider,
                "observation_source": observation,
                "output_dir": str(package_dir),
                "result": result,
                "execution_stage": "plan-only",
                "failures": [],
                "stage_completion": {
                    "stage": "plan-only",
                    "robot_gripper_constructed": False,
                },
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


def _candidate_review(path: Path, package_dir: Path, validation: dict | None = None, *, approved=True, operator="tester") -> Path:
    validation = validation or {
        "ok": True,
        "safety": {"safe_candidate_count": 1, "checked_candidate_count": 1},
    }
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
                "approved": approved,
                "operator": operator,
                "note": "candidate visualized on object",
                "visualization_method": "open3d",
                "candidate_file": str(package_dir / "top_grasps.npy"),
                "top_grasp_file": str(package_dir / "top_grasp.npy"),
                "metadata_file": str(package_dir / "top_grasps_metadata.json"),
                "visualization_report": str(path.with_name("candidate_visualization.json")),
                "visualization": {
                    "ok": True,
                    "candidate_file": str(package_dir / "top_grasps.npy"),
                    "top_grasp_file": str(package_dir / "top_grasp.npy"),
                    "metadata_file": str(package_dir / "top_grasps_metadata.json"),
                    "visualized_candidate_count": 1,
                    "scene": {"source": "rgbd", "point_count": 100},
                },
                "candidate_validation": validation,
            }
        ),
        encoding="utf-8",
    )
    return path


def _calibration_review(
    path: Path,
    t_base: Path,
    t_tcp: Path,
    *,
    approved=True,
    operator="tester",
    validation_ok=True,
) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "reviewed_at": datetime.now(timezone.utc).isoformat(),
                "approved": approved,
                "operator": operator,
                "note": "onsite calibration and TCP checked",
                "review_method": "onsite_frame_review",
                "T_base_camera": str(t_base),
                "T_grasp_tcp": str(t_tcp),
                "T_camera_grasp": "",
                "transform_validation": {
                    "ok": validation_ok,
                    "T_base_camera": {"ok": validation_ok, "path": str(t_base)},
                    "T_grasp_tcp": {"ok": validation_ok, "path": str(t_tcp)},
                    "T_camera_grasp": {"ok": True, "provided": False},
                    "T_base_tcp": {"ok": True, "checked": False},
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def _hardware_smoke_reports(path: Path, *, dry_run=False, gripper_fault=False, old=False, gripper_motion=False) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    created_at = "2020-01-01T00:00:00+00:00" if old else datetime.now(timezone.utc).isoformat()
    common = {
        "schema_version": 1,
        "created_at": created_at,
        "ok": True,
        "execute": not dry_run,
        "confirm_real_hardware": not dry_run,
        "confirm_gripper_motion": False,
        "dry_run": dry_run,
    }
    (path / "aubo_state.json").write_text(
        json.dumps(
            {
                **common,
                "action": "aubo-state",
                "aubo": {"connected": not dry_run, "pose_matrix": np.eye(4).tolist() if not dry_run else None},
            }
        ),
        encoding="utf-8",
    )
    (path / "aubo_safe_point.json").write_text(
        json.dumps(
            {
                **common,
                "action": "aubo-safe-point",
                "confirm_aubo_motion": not dry_run,
                "aubo": {"connected": not dry_run, "current_pose_matrix": np.eye(4).tolist() if not dry_run else None},
                "aubo_motion": {
                    "command": "move_linear",
                    "target_xyz_m": [0.30, 0.0, 0.35],
                    "target_pose_matrix": np.eye(4).tolist(),
                    "speed_scale": 0.20,
                    "safety_ok": not dry_run,
                    "safety_reasons": [] if not dry_run else ["dry-run"],
                },
            }
        ),
        encoding="utf-8",
    )
    (path / "gripper_state.json").write_text(
        json.dumps(
            {
                **common,
                "action": "gripper-state",
                "gripper_state": {
                    "checksum_ok": not dry_run,
                    "has_fault": gripper_fault,
                    "fault_names": ["communication_fault"] if gripper_fault else [],
                    "opening_raw": 120,
                    "motion_status": 6,
                    "motion_status_name": "force_control_stop",
                },
            }
        ),
        encoding="utf-8",
    )
    if gripper_motion:
        for action in ["open", "close"]:
            (path / f"gripper_{action}.json").write_text(
                json.dumps(
                    {
                        **common,
                        "action": f"gripper-{action}",
                        "confirm_gripper_motion": not dry_run,
                        "gripper_action": {
                            "command": action,
                            "power": 400,
                            "speed": 500,
                        },
                    }
                ),
                encoding="utf-8",
            )
    return path


def _args(tmp_path, *, provider="anygrasp", observation="realsense", official=True, hardware_smoke=True):
    package_dir = tmp_path / "package"
    save_candidates([_candidate()], package_dir)
    t_base = _save_identity(tmp_path / "T_base_camera.npy")
    t_tcp = _save_identity(tmp_path / "T_grasp_tcp.npy")
    workspace = _wide_workspace(tmp_path / "workspace.yaml")
    manifest = _bringup_manifest(tmp_path / "bringup" / "ubuntu_bringup_test" / "manifest.json", official=official)
    log = _execution_log(tmp_path / "closed_loop_execution_log.json", package_dir, provider=provider, observation=observation)
    smoke_args = []
    if hardware_smoke:
        smoke_dir = _hardware_smoke_reports(tmp_path / "hardware_smoke")
        smoke_args = ["--hardware-smoke-dir", str(smoke_dir)]
    review = _candidate_review(tmp_path / "candidate_review.json", package_dir)
    calibration_review = _calibration_review(tmp_path / "calibration_review.json", t_base, t_tcp)
    return build_parser().parse_args(
        [
            "--bringup-manifest",
            str(manifest),
            "--execution-log",
            str(log),
            "--T-base-camera",
            str(t_base),
            "--T-grasp-tcp",
            str(t_tcp),
            "--workspace-config",
            str(workspace),
            "--calibration-review",
            str(calibration_review),
            "--candidate-review",
            str(review),
            *smoke_args,
        ]
    )


def test_pre_execute_gate_passes_with_bringup_dry_run_and_safe_package(tmp_path):
    report = build_report(_args(tmp_path))

    assert report["ok"] is True
    assert report["no_hardware_motion"] is True
    assert report["bringup"]["official_demo_verified"] is True
    assert report["hardware_smoke"]["ok"] is True
    assert report["candidate_package"]["safety"]["safe_candidate_count"] == 1
    assert report["candidate_review"]["ok"] is True


def test_pre_execute_gate_rejects_mock_provider_log(tmp_path):
    report = build_report(_args(tmp_path, provider="mock"))

    assert report["ok"] is False
    assert any("mock provider" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_unverified_official_demo(tmp_path):
    report = build_report(_args(tmp_path, official=False))

    assert report["ok"] is False
    assert any("official AnyGrasp demo" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_example_observation_by_default(tmp_path):
    report = build_report(_args(tmp_path, observation="example"))

    assert report["ok"] is False
    assert any("official example data" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_missing_hardware_smoke(tmp_path):
    report = build_report(_args(tmp_path, hardware_smoke=False))

    assert report["ok"] is False
    assert any("hardware smoke report is missing" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_missing_candidate_review(tmp_path):
    args = _args(tmp_path)
    Path(args.candidate_review).unlink()

    report = build_report(args)

    assert report["ok"] is False
    assert any("candidate visual review report is missing" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_missing_calibration_review(tmp_path):
    args = _args(tmp_path)
    Path(args.calibration_review).unlink()

    report = build_report(args)

    assert report["ok"] is False
    assert any("calibration/TCP review report is missing" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_unapproved_calibration_review(tmp_path):
    args = _args(tmp_path)
    args.calibration_review = str(_calibration_review(Path(args.calibration_review), Path(args.T_base_camera), Path(args.T_grasp_tcp), approved=False))

    report = build_report(args)

    assert report["ok"] is False
    assert any("calibration/TCP review is not approved" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_mismatched_calibration_review_tcp(tmp_path):
    args = _args(tmp_path)
    other_tcp = _save_identity(tmp_path / "other_T_grasp_tcp.npy")
    args.calibration_review = str(_calibration_review(Path(args.calibration_review), Path(args.T_base_camera), other_tcp))

    report = build_report(args)

    assert report["ok"] is False
    assert any("T_grasp_tcp does not match" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_unapproved_candidate_review(tmp_path):
    args = _args(tmp_path)
    package_dir = Path(args.candidate_file).parent
    args.candidate_review = str(_candidate_review(Path(args.candidate_review), package_dir, approved=False))

    report = build_report(args)

    assert report["ok"] is False
    assert any("candidate visual review is not approved" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_candidate_review_without_visualization(tmp_path):
    args = _args(tmp_path)
    review_path = Path(args.candidate_review)
    review = json.loads(review_path.read_text(encoding="utf-8"))
    review["visualization"] = {"ok": False}
    review_path.write_text(json.dumps(review), encoding="utf-8")

    report = build_report(args)

    assert report["ok"] is False
    assert any("passing visualization report" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_candidate_review_with_mismatched_visualization(tmp_path):
    args = _args(tmp_path)
    review_path = Path(args.candidate_review)
    review = json.loads(review_path.read_text(encoding="utf-8"))
    other_package = tmp_path / "other_package"
    other_package.mkdir()
    review["visualization"]["candidate_file"] = str(other_package / "top_grasps.npy")
    review_path.write_text(json.dumps(review), encoding="utf-8")

    report = build_report(args)

    assert report["ok"] is False
    assert any("candidate visualization candidate_file does not match" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_allows_missing_hardware_smoke_when_explicit(tmp_path):
    args = _args(tmp_path, hardware_smoke=False)
    args.allow_missing_hardware_smoke = True

    report = build_report(args)

    assert report["ok"] is True
    assert report["hardware_smoke"]["ok"] is True
    assert any(issue["level"] == "warning" for issue in report["issues"])


def test_pre_execute_gate_rejects_dry_run_hardware_smoke(tmp_path):
    args = _args(tmp_path, hardware_smoke=False)
    args.hardware_smoke_dir = str(_hardware_smoke_reports(tmp_path / "hardware_smoke_dry", dry_run=True))

    report = build_report(args)

    assert report["ok"] is False
    assert any("dry-run" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_rejects_old_hardware_smoke(tmp_path):
    args = _args(tmp_path, hardware_smoke=False)
    args.hardware_smoke_dir = str(_hardware_smoke_reports(tmp_path / "hardware_smoke_old", old=True))

    report = build_report(args)

    assert report["ok"] is False
    assert any("older than" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_requires_aubo_motion_smoke_when_requested(tmp_path):
    args = _args(tmp_path)
    args.require_aubo_motion_smoke = True

    report = build_report(args)

    assert report["ok"] is True
    assert report["hardware_smoke"]["reports"]["aubo_safe_point"]["ok"] is True


def test_pre_execute_gate_rejects_missing_aubo_motion_smoke_when_requested(tmp_path):
    args = _args(tmp_path, hardware_smoke=False)
    smoke_dir = _hardware_smoke_reports(tmp_path / "hardware_smoke_no_aubo_motion")
    (smoke_dir / "aubo_safe_point.json").unlink()
    args.hardware_smoke_dir = str(smoke_dir)
    args.require_aubo_motion_smoke = True

    report = build_report(args)

    assert report["ok"] is False
    assert any("aubo-safe-point" in issue["message"] for issue in report["issues"])


def test_pre_execute_gate_requires_gripper_motion_smoke_when_requested(tmp_path):
    args = _args(tmp_path, hardware_smoke=False)
    args.hardware_smoke_dir = str(_hardware_smoke_reports(tmp_path / "hardware_smoke_gripper_motion", gripper_motion=True))
    args.require_gripper_motion_smoke = True

    report = build_report(args)

    assert report["ok"] is True
    assert report["hardware_smoke"]["reports"]["gripper_open"]["ok"] is True
    assert report["hardware_smoke"]["reports"]["gripper_close"]["ok"] is True


def test_pre_execute_gate_rejects_missing_gripper_motion_smoke_when_requested(tmp_path):
    args = _args(tmp_path)
    args.require_gripper_motion_smoke = True

    report = build_report(args)

    assert report["ok"] is False
    assert any("gripper-open" in issue["message"] for issue in report["issues"])
    assert any("gripper-close" in issue["message"] for issue in report["issues"])
