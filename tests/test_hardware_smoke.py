from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

import hardware_smoke


def _base_args(tmp_path, action="summary"):
    robot_config = tmp_path / "robot.yaml"
    gripper_config = tmp_path / "gripper.yaml"
    robot_config.write_text(
        "\n".join(
            [
                "robot:",
                "  backend: aubo",
                "  ip: 10.0.0.2",
                "  port: 8899",
                "  sdk_root: third_party/aubo",
                "  base_linear_speed_m_s: 0.05",
            ]
        ),
        encoding="utf-8",
    )
    gripper_config.write_text(
        "\n".join(
            [
                "gripper:",
                "  port: COM_TEST",
                "  baudrate: 115200",
                "  gripper_id: 1",
                "  speed: 500",
                "  max_width_m: 0.08",
            ]
        ),
        encoding="utf-8",
    )
    return hardware_smoke.build_parser().parse_args(
        [
            action,
            "--robot-config",
            str(robot_config),
            "--gripper-config",
            str(gripper_config),
        ]
    )


def test_hardware_smoke_summary_is_dry_run(tmp_path, capsys):
    args = _base_args(tmp_path, "summary")
    args.report_json = str(tmp_path / "smoke" / "summary.json")

    code = hardware_smoke.run(args)

    assert code == 0
    text = capsys.readouterr().out
    assert '"dry_run": true' in text
    assert '"ip": "10.0.0.2"' in text
    assert '"port": "COM_TEST"' in text
    assert '"created_at":' in text
    assert (tmp_path / "smoke" / "summary.json").exists()


def test_hardware_smoke_execute_requires_real_hardware_confirmation(tmp_path):
    args = _base_args(tmp_path, "aubo-state")
    args.execute = True

    with pytest.raises(ValueError, match="requires --confirm-real-hardware"):
        hardware_smoke.run(args)


def test_hardware_smoke_gripper_motion_requires_extra_confirmation(tmp_path):
    args = _base_args(tmp_path, "gripper-close")
    args.execute = True
    args.confirm_real_hardware = True

    with pytest.raises(ValueError, match="requires --confirm-gripper-motion"):
        hardware_smoke.run(args)


def test_hardware_smoke_aubo_motion_requires_extra_confirmation(tmp_path):
    args = _base_args(tmp_path, "aubo-safe-point")
    args.execute = True
    args.confirm_real_hardware = True
    args.aubo_safe_point = "0.30,0.0,0.35"

    with pytest.raises(ValueError, match="requires --confirm-aubo-motion"):
        hardware_smoke.run(args)


def test_hardware_smoke_gripper_close_dry_run_prints_packet(tmp_path, capsys):
    args = _base_args(tmp_path, "gripper-close")
    args.gripper_power = 400

    code = hardware_smoke.run(args)

    assert code == 0
    text = capsys.readouterr().out
    assert "TX: eb 90 01 05 10" in text
    assert '"command": "close"' in text
    assert '"power": 400' in text


def test_hardware_smoke_aubo_state_dry_run(monkeypatch, tmp_path, capsys):
    calls = {"connect": 0, "pose": 0}

    class FakeAubo:
        def __init__(self, *_args, **_kwargs):
            return None

        def connect(self):
            calls["connect"] += 1

        def get_current_pose(self):
            calls["pose"] += 1
            return None

    monkeypatch.setattr(hardware_smoke, "AuboDriver", FakeAubo)
    args = _base_args(tmp_path, "aubo-state")

    code = hardware_smoke.run(args)

    assert code == 0
    assert calls == {"connect": 1, "pose": 1}
    assert '"connected": false' in capsys.readouterr().out


def test_hardware_smoke_aubo_safe_point_dry_run(monkeypatch, tmp_path, capsys):
    calls = {"connect": 0, "pose": 0, "move": 0}

    class FakeAubo:
        def __init__(self, *_args, **_kwargs):
            return None

        def connect(self):
            calls["connect"] += 1

        def get_current_pose(self):
            calls["pose"] += 1
            return None

        def move_linear(self, pose, label):
            calls["move"] += 1
            assert label == "aubo-safe-point"
            assert pose[:3, 3].tolist() == [0.3, 0.0, 0.35]

    monkeypatch.setattr(hardware_smoke, "AuboDriver", FakeAubo)
    args = _base_args(tmp_path, "aubo-safe-point")
    args.aubo_safe_point = "0.30,0.0,0.35"

    code = hardware_smoke.run(args)

    assert code == 0
    assert calls == {"connect": 1, "pose": 1, "move": 1}
    text = capsys.readouterr().out
    assert '"command": "move_linear"' in text
    assert '"safety_ok": true' in text
