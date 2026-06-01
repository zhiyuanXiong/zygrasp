from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from collect_ubuntu_diagnostics import build_parser, collect


def test_collect_ubuntu_diagnostics_creates_manifest_and_zip(tmp_path):
    t_base = tmp_path / "T_base_camera.npy"
    t_tcp = tmp_path / "T_grasp_tcp.npy"
    robot_config = tmp_path / "robot.yaml"
    gripper_config = tmp_path / "gripper.yaml"
    workspace_config = tmp_path / "workspace.yaml"
    np.save(t_base, np.eye(4))
    np.save(t_tcp, np.eye(4))
    robot_config.write_text("robot:\n  sdk_root: third_party/aubo\n", encoding="utf-8")
    gripper_config.write_text("gripper:\n  port: /dev/null\n", encoding="utf-8")
    workspace_config.write_text("workspace_bounds: [0.1, 0.7, -0.3, 0.3, 0.05, 1.0]\n", encoding="utf-8")

    args = build_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path / "diagnostics"),
            "--python-bin",
            sys.executable,
            "--robot-config",
            str(robot_config),
            "--gripper-config",
            str(gripper_config),
            "--workspace-config",
            str(workspace_config),
            "--aubo-sdk-root",
            str(tmp_path / "missing_aubo"),
            "--gripper-port",
            "/dev/null",
            "--T-base-camera",
            str(t_base),
            "--T-grasp-tcp",
            str(t_tcp),
            "--timeout-s",
            "30",
        ]
    )

    result = collect(args)

    output_dir = result["output_dir"]
    zip_path = result["zip_path"]
    assert (output_dir / "manifest.json").exists()
    assert (output_dir / "reports" / "readiness.stdout.txt").exists()
    assert (output_dir / "reports" / "preflight.stdout.txt").exists()
    assert (output_dir / "reports" / "official_demo_check.stdout.txt").exists()
    assert (output_dir / "reports" / "pre_execute_gate.stdout.txt").exists()
    assert zip_path is not None and zip_path.exists()

    manifest = result["manifest"]
    assert "pre_execute_gate" in manifest["commands"]
    assert manifest["onsite_reports"]["calibration_review"]["exists"] is False
    assert manifest["onsite_reports"]["candidate_visualization"]["exists"] is False
    assert manifest["onsite_reports"]["candidate_review"]["exists"] is False
    copied_sources = {item["source"] for item in manifest["copied_files"]}
    assert "scripts/check_pre_execute_gate.py" in copied_sources
    assert "scripts/visualize_candidate_package.py" in copied_sources
    assert "scripts/review_calibration.py" in copied_sources
    assert "scripts/review_candidate_package.py" in copied_sources

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert "manifest.json" in names
    assert "reports/readiness.stdout.txt" in names
    assert "reports/official_demo_check.stdout.txt" in names
    assert "reports/pre_execute_gate.stdout.txt" in names
    assert all("license" not in name.lower() for name in names)
    assert all("checkpoint" not in name.lower() for name in names)
