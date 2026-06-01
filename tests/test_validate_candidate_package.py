from pathlib import Path
import json
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import GraspCandidate, save_candidates
from validate_candidate_package import main, validate_package


def _safe_candidate() -> GraspCandidate:
    T = np.eye(4)
    T[:3, 3] = [0.30, 0.0, 0.24]
    return GraspCandidate.from_pose(T, width=0.04, score=0.8, source="test_anygrasp_linux", collision_free=True)


def _unsafe_candidate() -> GraspCandidate:
    T = np.eye(4)
    T[:3, 3] = [2.0, 0.0, 0.02]
    return GraspCandidate.from_pose(T, width=0.04, score=0.1, source="test_anygrasp_linux", collision_free=True)


def _save_identity(path: Path) -> Path:
    np.save(path, np.eye(4))
    return path


def test_validate_candidate_package_accepts_standard_saved_candidates(tmp_path):
    save_candidates([_safe_candidate()], tmp_path)
    T_base_camera = _save_identity(tmp_path / "T_base_camera.npy")

    report = validate_package(
        tmp_path / "top_grasps.npy",
        tmp_path / "top_grasps_metadata.json",
        top_grasp_file=tmp_path / "top_grasp.npy",
        T_base_camera_path=T_base_camera,
        allow_identity_tcp_dry_run=True,
        workspace_config=ROOT / "config" / "grasp_safety.yaml",
        require_safe_candidate=True,
    )

    assert report["ok"] is True
    assert report["candidate_count"] == 1
    assert report["safety"]["safe_candidate_count"] == 1
    assert report["transform_sources"]["T_grasp_tcp"] == "identity_for_dry_run_only"


def test_validate_candidate_package_rejects_bad_metadata_unit(tmp_path):
    save_candidates([_safe_candidate()], tmp_path)
    metadata_path = tmp_path / "top_grasps_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["unit_length"] = "mm"
    metadata["candidates"][0]["coordinate_frame"] = "base"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    report = validate_package(
        tmp_path / "top_grasps.npy",
        metadata_path,
        top_grasp_file=tmp_path / "top_grasp.npy",
    )

    assert report["ok"] is False
    messages = "\n".join(issue["message"] for issue in report["issues"])
    assert "unit_length" in messages
    assert "coordinate_frame" in messages


def test_validate_candidate_package_requires_safe_candidate(tmp_path):
    save_candidates([_unsafe_candidate()], tmp_path)
    T_base_camera = _save_identity(tmp_path / "T_base_camera.npy")

    report = validate_package(
        tmp_path / "top_grasps.npy",
        tmp_path / "top_grasps_metadata.json",
        top_grasp_file=tmp_path / "top_grasp.npy",
        T_base_camera_path=T_base_camera,
        allow_identity_tcp_dry_run=True,
        workspace_config=ROOT / "config" / "grasp_safety.yaml",
        require_safe_candidate=True,
    )

    assert report["ok"] is False
    assert report["safety"]["safe_candidate_count"] == 0
    assert any("no candidate passed" in issue["message"] for issue in report["issues"])


def test_validate_candidate_package_cli_writes_report(monkeypatch, tmp_path):
    save_candidates([_safe_candidate()], tmp_path)
    T_base_camera = _save_identity(tmp_path / "T_base_camera.npy")
    report_path = tmp_path / "candidate_report.json"
    argv = [
        "validate_candidate_package.py",
        "--candidate-file",
        str(tmp_path / "top_grasps.npy"),
        "--top-grasp-file",
        str(tmp_path / "top_grasp.npy"),
        "--metadata-file",
        str(tmp_path / "top_grasps_metadata.json"),
        "--T-base-camera",
        str(T_base_camera),
        "--allow-identity-tcp-dry-run",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--require-safe-candidate",
        "--report-json",
        str(report_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        raise SystemExit(main())

    assert exc.value.code == 0
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["safety"]["safe_candidate_count"] == 1
