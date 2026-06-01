from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from deployment_readiness import build_report, build_report as _build_report, format_report


def _args(tmp_path, *, include_tcp=False):
    t_base = tmp_path / "T_base_camera.npy"
    t_tcp = tmp_path / "T_grasp_tcp.npy"
    np.save(t_base, np.eye(4))
    if include_tcp:
        np.save(t_tcp, np.eye(4))
    return type(
        "Args",
        (),
        {
            "sdk_root": "third_party/anygrasp_sdk",
            "checkpoint_path": "third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar",
            "robot_config": "config/robot.yaml",
            "gripper_config": "config/gripper.yaml",
            "T_base_camera": str(t_base.relative_to(ROOT)) if t_base.is_relative_to(ROOT) else str(t_base),
            "T_grasp_tcp": str(t_tcp.relative_to(ROOT)) if t_tcp.is_relative_to(ROOT) else str(t_tcp),
        },
    )()


def test_deployment_readiness_allows_dry_run_without_tcp(tmp_path):
    args = _args(tmp_path, include_tcp=False)

    report = build_report(args)
    text = format_report(report)

    assert report["ready_for_dry_run_copy"] is True
    assert report["ready_for_execute_copy"] is False
    assert "T_grasp_tcp is missing or invalid for real execute" in report["execute_blockers"]
    assert "ready_for_dry_run_copy: True" in text


def test_deployment_readiness_execute_ready_when_tcp_exists(tmp_path):
    args = _args(tmp_path, include_tcp=True)

    report = _build_report(args)

    assert report["ready_for_dry_run_copy"] is True
    assert report["ready_for_execute_copy"] is True
    assert report["execute_blockers"] == []
    assert report["script_entries"]["package"] is True
    assert report["script_entries"]["aubo_safe_point"] is True
    assert "docs/first_grasp_runbook.md" in report["required_files"]


def test_deployment_readiness_reports_missing_required_file(monkeypatch, tmp_path):
    import deployment_readiness

    monkeypatch.setattr(deployment_readiness, "REQUIRED_FILES", ["missing_entry.py"])
    args = _args(tmp_path, include_tcp=True)

    report = deployment_readiness.build_report(args)

    assert report["ready_for_dry_run_copy"] is False
    assert "required file missing: missing_entry.py" in report["dry_run_blockers"]


def test_deployment_readiness_reports_legacy_tcp_candidate(monkeypatch, tmp_path):
    import deployment_readiness

    legacy_tcp = tmp_path / "T_grasp_tcp_legacy_0512_1.npy"
    legacy_meta = tmp_path / "T_grasp_tcp_legacy_0512_1.json"
    np.save(legacy_tcp, np.eye(4))
    legacy_meta.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        deployment_readiness,
        "LEGACY_TCP_CANDIDATES",
        [str(legacy_tcp.relative_to(ROOT)) if legacy_tcp.is_relative_to(ROOT) else str(legacy_tcp)],
    )
    args = _args(tmp_path, include_tcp=False)

    report = deployment_readiness.build_report(args)
    text = deployment_readiness.format_report(report)
    candidates = report["calibration"]["legacy_T_grasp_tcp_candidates"]

    assert list(candidates.values())[0]["ok"] is True
    assert list(candidates.values())[0]["metadata_exists"] is True
    assert "legacy_T_grasp_tcp_candidates:" in text
