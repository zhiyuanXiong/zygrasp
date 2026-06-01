from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from hardware_config import load_gripper_config, load_robot_config


def test_load_robot_config_yaml(tmp_path):
    path = tmp_path / "robot.yaml"
    path.write_text(
        "\n".join(
            [
                "robot:",
                "  backend: stub",
                "  ip: 10.0.0.2",
                "  port: 1234",
                "  sdk_root: D:\\RobotSDK",
                "  base_linear_speed_m_s: 0.03",
            ]
        ),
        encoding="utf-8",
    )

    config = load_robot_config(path)

    assert config.backend == "stub"
    assert config.ip == "10.0.0.2"
    assert config.port == 1234
    assert config.sdk_root == "D:\\RobotSDK"
    assert config.base_linear_speed_m_s == 0.03


def test_load_gripper_config_yaml(tmp_path):
    path = tmp_path / "gripper.yaml"
    path.write_text(
        "\n".join(
            [
                "gripper:",
                "  port: COM8",
                "  baudrate: 57600",
                "  gripper_id: 2",
                "  speed: 300",
                "  max_width_m: 0.07",
            ]
        ),
        encoding="utf-8",
    )

    config = load_gripper_config(path)

    assert config.port == "COM8"
    assert config.baudrate == 57600
    assert config.gripper_id == 2
    assert config.speed == 300
    assert config.max_width_m == 0.07


def test_default_hardware_config_is_ubuntu_oriented():
    robot = load_robot_config(None)
    gripper = load_gripper_config(None)

    assert robot.sdk_root == "third_party/aubo"
    assert gripper.port == "/dev/ttyUSB0"
