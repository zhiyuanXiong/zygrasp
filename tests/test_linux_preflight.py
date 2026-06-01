from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from linux_preflight import build_report, format_report


def test_linux_preflight_report_contains_key_sections(tmp_path, monkeypatch):
    aubo_root = tmp_path / "aubo"
    aubo_root.mkdir()
    (aubo_root / "Aubo.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "utils.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "libpyauboi5.so").write_bytes(b"stub")

    robot_config = tmp_path / "robot.yaml"
    gripper_config = tmp_path / "gripper.yaml"
    robot_config.write_text(
        "\n".join(
            [
                "robot:",
                "  backend: aubo",
                f"  sdk_root: {aubo_root}",
                "  ip: 192.168.1.199",
                "  port: 8899",
            ]
        ),
        encoding="utf-8",
    )
    gripper_config.write_text(
        "\n".join(
            [
                "gripper:",
                "  port: /dev/ttyUSB0",
                "  baudrate: 115200",
                "  gripper_id: 1",
                "  speed: 500",
                "  max_width_m: 0.08",
            ]
        ),
        encoding="utf-8",
    )
    T_base_camera = tmp_path / "T_base_camera.npy"
    T_grasp_tcp = tmp_path / "T_grasp_tcp.npy"
    np.save(T_base_camera, np.eye(4))
    np.save(T_grasp_tcp, np.eye(4))

    args = type(
        "Args",
        (),
        {
            "sdk_root": str(ROOT / "third_party" / "anygrasp_sdk"),
            "checkpoint_path": str(ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "log" / "checkpoint_detection.tar"),
            "robot_config": str(robot_config),
            "gripper_config": str(gripper_config),
            "aubo_sdk_root": str(aubo_root),
            "gripper_port": "/dev/null",
            "T_base_camera": str(T_base_camera),
            "T_grasp_tcp": str(T_grasp_tcp),
            "require_tcp": True,
            "check_license": False,
        },
    )()

    report = build_report(args)
    text = format_report(report)

    assert "Ubuntu closed-loop preflight" in text
    assert "anygrasp" in report
    assert "robot" in report
    assert "gripper" in report
    assert "calibration" in report
    assert "anygrasp_license" in report
    assert report["anygrasp_license"]["enabled"] is False
    assert report["robot"]["sdk_root"]["exists"] is True
    assert report["robot"]["wrapper_files"]["Aubo.py"]["exists"] is True
    assert report["robot"]["wrapper_files"]["libpyauboi5.so"]["exists"] is True
    assert report["calibration"]["T_base_camera"]["ok"] is True
    assert report["calibration"]["T_grasp_tcp"]["ok"] is True


def test_linux_preflight_json_is_serializable(tmp_path):
    aubo_root = tmp_path / "aubo"
    aubo_root.mkdir()
    (aubo_root / "Aubo.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "utils.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "libpyauboi5.so").write_bytes(b"stub")
    robot_config = tmp_path / "robot.yaml"
    gripper_config = tmp_path / "gripper.yaml"
    robot_config.write_text("robot:\n  sdk_root: third_party/aubo\n", encoding="utf-8")
    gripper_config.write_text("gripper:\n  port: /dev/ttyUSB0\n", encoding="utf-8")
    T_base_camera = tmp_path / "T_base_camera.npy"
    np.save(T_base_camera, np.eye(4))

    args = type(
        "Args",
        (),
        {
            "sdk_root": str(ROOT / "third_party" / "anygrasp_sdk"),
            "checkpoint_path": str(ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "log" / "checkpoint_detection.tar"),
            "robot_config": str(robot_config),
            "gripper_config": str(gripper_config),
            "aubo_sdk_root": str(aubo_root),
            "gripper_port": "/dev/null",
            "T_base_camera": str(T_base_camera),
            "T_grasp_tcp": "",
            "require_tcp": False,
            "check_license": False,
        },
    )()

    report = build_report(args)
    json.dumps(report)


def test_linux_preflight_reports_legacy_tcp_candidate(tmp_path, monkeypatch):
    import linux_preflight

    legacy_tcp = tmp_path / "T_grasp_tcp_legacy_0512_1.npy"
    legacy_meta = tmp_path / "T_grasp_tcp_legacy_0512_1.json"
    np.save(legacy_tcp, np.eye(4))
    legacy_meta.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(linux_preflight, "LEGACY_TCP_CANDIDATES", [str(legacy_tcp)])

    aubo_root = tmp_path / "aubo"
    aubo_root.mkdir()
    (aubo_root / "Aubo.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "utils.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "robotcontrol.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "liblog4cplus-1.2.so.5").write_bytes(b"stub")
    (aubo_root / "libprotobuf.so.9").write_bytes(b"stub")
    (aubo_root / "libpyauboi5.so").write_bytes(b"stub")
    robot_config = tmp_path / "robot.yaml"
    gripper_config = tmp_path / "gripper.yaml"
    robot_config.write_text(f"robot:\n  sdk_root: {aubo_root}\n", encoding="utf-8")
    gripper_config.write_text("gripper:\n  port: /dev/null\n", encoding="utf-8")
    T_base_camera = tmp_path / "T_base_camera.npy"
    np.save(T_base_camera, np.eye(4))

    args = type(
        "Args",
        (),
        {
            "sdk_root": str(ROOT / "third_party" / "anygrasp_sdk"),
            "checkpoint_path": str(ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "log" / "checkpoint_detection.tar"),
            "robot_config": str(robot_config),
            "gripper_config": str(gripper_config),
            "aubo_sdk_root": str(aubo_root),
            "gripper_port": "/dev/null",
            "T_base_camera": str(T_base_camera),
            "T_grasp_tcp": "",
            "require_tcp": False,
            "check_license": False,
        },
    )()

    report = linux_preflight.build_report(args)
    text = linux_preflight.format_report(report)

    candidates = report["calibration"]["legacy_T_grasp_tcp_candidates"]
    assert list(candidates.values())[0]["ok"] is True
    assert list(candidates.values())[0]["metadata_exists"] is True
    assert "legacy_T_grasp_tcp_candidates:" in text


def test_linux_preflight_check_license_reports_skipped_on_non_linux(tmp_path, monkeypatch):
    sdk_root = tmp_path / "sdk"
    (sdk_root / "grasp_detection" / "license").mkdir(parents=True)
    (sdk_root / "license_registration").mkdir(parents=True)
    (sdk_root / "grasp_detection" / "license" / "licenseCfg.json").write_text("{}", encoding="utf-8")
    (sdk_root / "license_registration" / "license_checker").write_text("#!/bin/sh\n", encoding="utf-8")
    aubo_root = tmp_path / "aubo"
    aubo_root.mkdir()
    (aubo_root / "Aubo.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "utils.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "robotcontrol.py").write_text("print('stub')", encoding="utf-8")
    (aubo_root / "liblog4cplus-1.2.so.5").write_bytes(b"stub")
    (aubo_root / "libprotobuf.so.9").write_bytes(b"stub")
    (aubo_root / "libpyauboi5.so").write_bytes(b"stub")
    robot_config = tmp_path / "robot.yaml"
    gripper_config = tmp_path / "gripper.yaml"
    robot_config.write_text(f"robot:\n  sdk_root: {aubo_root}\n", encoding="utf-8")
    gripper_config.write_text("gripper:\n  port: /dev/null\n", encoding="utf-8")
    T_base_camera = tmp_path / "T_base_camera.npy"
    np.save(T_base_camera, np.eye(4))

    monkeypatch.setattr("linux_preflight.platform.system", lambda: "Windows")
    args = type(
        "Args",
        (),
        {
            "sdk_root": str(sdk_root),
            "checkpoint_path": str(sdk_root / "grasp_detection" / "log" / "checkpoint_detection.tar"),
            "robot_config": str(robot_config),
            "gripper_config": str(gripper_config),
            "aubo_sdk_root": str(aubo_root),
            "gripper_port": "/dev/null",
            "T_base_camera": str(T_base_camera),
            "T_grasp_tcp": "",
            "require_tcp": False,
            "check_license": True,
        },
    )()

    report = build_report(args)

    assert report["anygrasp_license"]["enabled"] is True
    assert report["anygrasp_license"]["ok"] is False
    assert "Linux executable" in report["anygrasp_license"]["reason"]
