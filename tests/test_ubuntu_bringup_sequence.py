from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_ubuntu_bringup_sequence import build_parser, collect, _commands


def _args(tmp_path):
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
    return build_parser().parse_args(
        [
            "--output-dir",
            str(tmp_path / "bringup"),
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


def test_bringup_default_commands_never_request_execute(tmp_path):
    args = _args(tmp_path)
    commands = _commands(args, sys.executable)
    flattened = [" ".join(command) for _name, command, _always in commands]

    assert [name for name, _command, _always in commands] == ["readiness", "preflight", "official_demo"]
    assert all("--execute" not in item for item in flattened)
    assert all("--confirm-real-hardware" not in item for item in flattened)


def test_bringup_collects_manifest_without_hardware_motion(tmp_path):
    args = _args(tmp_path)

    result = collect(args)

    manifest = result["manifest"]
    assert manifest["no_hardware_motion"] is True
    assert manifest["run_official_demo"] is False
    assert manifest["run_example"] is False
    assert (result["output_dir"] / "manifest.json").exists()
    assert (result["output_dir"] / "reports" / "readiness.stdout.txt").exists()
    assert [step["name"] for step in manifest["steps"]] == ["readiness", "preflight", "official_demo"]
    assert manifest["next_actions"]


def test_bringup_run_example_adds_example_steps_without_execute(tmp_path):
    args = _args(tmp_path)
    args.run_example = True
    commands = _commands(args, sys.executable)
    flattened = [" ".join(command) for _name, command, _always in commands]

    assert [name for name, _command, _always in commands] == [
        "readiness",
        "preflight",
        "official_demo",
        "example_infer",
        "example_plan",
    ]
    assert any("--execution-stage plan-only" in item for item in flattened)
    assert all("--execute" not in item for item in flattened)
