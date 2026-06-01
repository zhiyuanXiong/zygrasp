from pathlib import Path
import json
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

import run_closed_loop_grasp as closed_loop
from grasp_types import GraspCandidate, save_candidates


def _replay_candidate(x=0.30, y=0.0, z=0.24, *, source="test_replay"):
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return GraspCandidate.from_pose(T, width=0.04, score=0.9, source=source, collision_free=True)


def _save_identity(path: Path) -> Path:
    np.save(path, np.eye(4))
    return path


def _write_depth(path: Path, value: int) -> Path:
    Image.fromarray(np.full((20, 20), value, dtype=np.uint16)).save(path)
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


def test_closed_loop_mock_retry_dry_run(monkeypatch, tmp_path):
    log_path = tmp_path / "retry_log.json"
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--dry-run",
        "--max-attempts",
        "3",
        "--mock-verifier-outcomes",
        "failure,success",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        closed_loop.main()
    except SystemExit as exc:
        assert exc.code == 0
    assert log_path.exists()


def test_closed_loop_writes_execution_log(monkeypatch, tmp_path):
    log_path = tmp_path / "execution_log.json"
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()
    assert exc.value.code == 0

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["dry_run"] is True
    assert data["result"] == "success"
    assert "MOVE_PRE_GRASP" in data["states"]
    assert "CLOSE_GRIPPER" in data["states"]
    assert data["attempts"][0]["planned_path"]["pre-grasp"]["matrix"]
    assert data["attempts"][0]["actions"]
    assert data["attempts"][0]["verification"]["success"] is True


def test_closed_loop_can_use_vision_verifier_from_before_after_depth(monkeypatch, tmp_path):
    before = _write_depth(tmp_path / "before_depth.png", 1000)
    after = _write_depth(tmp_path / "after_depth.png", 1100)
    log_path = tmp_path / "vision_log.json"
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--verifier",
        "vision",
        "--vision-before-depth",
        str(before),
        "--vision-after-depth",
        str(after),
        "--vision-depth-delta-raw",
        "30",
        "--vision-min-changed-pixels",
        "10",
        "--vision-min-changed-ratio",
        "0.01",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    data = json.loads(log_path.read_text(encoding="utf-8"))
    verification = data["attempts"][0]["verification"]
    assert verification["success"] is True
    assert verification["details"]["depth_change"]["changed_pixels"] == 400


def test_closed_loop_plan_only_does_not_build_robot(monkeypatch, tmp_path):
    log_path = tmp_path / "plan_only_log.json"
    workspace = _wide_workspace(tmp_path / "workspace.yaml")

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("plan-only must not construct robot/gripper")

    monkeypatch.setattr(closed_loop, "build_robot_and_gripper", fail_if_called)
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--execution-stage",
        "plan-only",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(workspace),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "stage_complete"
    assert data["attempts"][0]["stage_stop"] == "plan-only"
    assert "MOVE_PRE_GRASP" not in data["states"]


def test_closed_loop_empty_path_does_not_close_gripper_or_verify(monkeypatch, tmp_path):
    log_path = tmp_path / "empty_path_log.json"
    workspace = _wide_workspace(tmp_path / "workspace.yaml")
    calls = {"moves": [], "open": 0, "close": 0, "move_to": 0, "read_state": 0}

    class DummyRobot:
        def connect(self):
            return None

        def move_linear(self, _pose, label):
            calls["moves"].append(label)

        def stop(self):
            return None

    class DummyGripper:
        def open(self, *_args, **_kwargs):
            calls["open"] += 1

        def close(self, **_kwargs):
            calls["close"] += 1

        def move_to(self, *_args, **_kwargs):
            calls["move_to"] += 1

        def read_state(self):
            calls["read_state"] += 1
            raise AssertionError("empty-path should not verify grasp success")

    monkeypatch.setattr(closed_loop, "build_robot_and_gripper", lambda *_args, **_kwargs: (DummyRobot(), DummyGripper()))
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--execution-stage",
        "empty-path",
        "--verifier",
        "mock",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(workspace),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert calls["moves"] == ["pre-grasp", "grasp", "lift", "retreat"]
    assert calls["open"] == 0
    assert calls["close"] == 0
    assert calls["move_to"] == 0
    assert calls["read_state"] == 0
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "stage_complete"
    assert data["attempts"][0]["stage_stop"] == "empty-path"
    assert "verification" not in data["attempts"][0]


def test_closed_loop_can_save_generated_mock_candidates(monkeypatch, tmp_path):
    log_path = tmp_path / "execution_log.json"
    output_dir = tmp_path / "out"
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--save-candidates",
        "--output-dir",
        str(output_dir),
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert (output_dir / "top_grasp.npy").exists()
    assert (output_dir / "top_grasps.npy").exists()
    assert (output_dir / "top_grasps_metadata.json").exists()
    assert (output_dir / "closed_loop_round_001" / "top_grasp.npy").exists()
    data = json.loads(log_path.read_text(encoding="utf-8"))
    package = data["generated_candidate_packages"][0]
    assert package["round"] == 1
    assert package["latest"]["metadata"] == str(output_dir / "top_grasps_metadata.json")
    assert data["inference_rounds"][0]["generated_candidate_package"]["round"] == 1


def test_closed_loop_anygrasp_auto_saves_generated_candidates(monkeypatch, tmp_path):
    log_path = tmp_path / "execution_log.json"
    output_dir = tmp_path / "out"

    class SingleCandidateProvider:
        def predict(self, **_kwargs):
            return [_replay_candidate(z=0.24, source="fake_anygrasp")]

    monkeypatch.setattr(closed_loop, "build_provider", lambda _args: SingleCandidateProvider())
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "anygrasp",
        "--output-dir",
        str(output_dir),
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert (output_dir / "top_grasps_metadata.json").exists()
    metadata = json.loads((output_dir / "top_grasps_metadata.json").read_text(encoding="utf-8"))
    assert metadata["run_metadata"]["provider"] == "anygrasp"
    assert metadata["candidates"][0]["source"] == "fake_anygrasp"
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["generated_candidate_packages"][0]["round_dir"]["metadata"].endswith("top_grasps_metadata.json")


def test_closed_loop_passes_anygrasp_runtime_options_to_provider(monkeypatch, tmp_path):
    log_path = tmp_path / "execution_log.json"
    captured = {}

    class CapturingProvider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def predict(self, **_kwargs):
            return [_replay_candidate(z=0.24, source="fake_anygrasp")]

    monkeypatch.setattr(closed_loop, "AnyGraspProvider", CapturingProvider)
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "anygrasp",
        "--anygrasp-workspace-limits=-0.4,0.4,-0.3,0.3,0.05,1.2",
        "--max-gripper-width",
        "0.08",
        "--gripper-height",
        "0.04",
        "--top-down-grasp",
        "--dense-grasp",
        "--no-object-mask",
        "--no-collision-detection",
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert captured["workspace_limits"] == [-0.4, 0.4, -0.3, 0.3, 0.05, 1.2]
    assert captured["max_gripper_width"] == 0.08
    assert captured["gripper_height"] == 0.04
    assert captured["top_down_grasp"] is True
    assert captured["apply_object_mask"] is False
    assert captured["dense_grasp"] is True
    assert captured["collision_detection"] is False
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["anygrasp"]["workspace_limits"] == [-0.4, 0.4, -0.3, 0.3, 0.05, 1.2]
    assert data["anygrasp"]["apply_object_mask"] is False


def test_closed_loop_passes_graspnet_runtime_options_to_provider(monkeypatch, tmp_path):
    log_path = tmp_path / "execution_log.json"
    captured = {}

    class CapturingProvider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def predict(self, **_kwargs):
            return [_replay_candidate(z=0.24, source="fake_graspnet")]

    monkeypatch.setattr(closed_loop, "GraspNetProvider", CapturingProvider)
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "graspnet",
        "--graspnet-checkpoint",
        "checkpoints/custom.tar",
        "--graspnet-root",
        "third_party/custom-graspnet",
        "--num-point",
        "20001",
        "--num-view",
        "200",
        "--collision-thresh",
        "0.02",
        "--voxel-size",
        "0.015",
        "--graspnet-z-min-m",
        "0.06",
        "--graspnet-z-max-m",
        "1.0",
        "--foreground-luma-min",
        "0.3",
        "--workspace-outlier-m",
        "0.03",
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert captured["checkpoint_path"] == "checkpoints/custom.tar"
    assert captured["baseline_root"] == "third_party/custom-graspnet"
    assert captured["num_point"] == 20001
    assert captured["num_view"] == 200
    assert captured["collision_thresh"] == 0.02
    assert captured["voxel_size"] == 0.015
    assert captured["z_min_m"] == 0.06
    assert captured["z_max_m"] == 1.0
    assert captured["foreground_luma_min"] == 0.3
    assert captured["workspace_outlier_m"] == 0.03
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["provider"] == "graspnet"
    assert data["candidate_io"]["save_candidates"] is True
    assert data["graspnet"]["checkpoint_path"] == "checkpoints/custom.tar"
    assert data["attempts"][0]["candidate_source"] == "fake_graspnet"


def test_closed_loop_visual_select_candidate_executes_selected_rank(monkeypatch, tmp_path):
    log_path = tmp_path / "visual_select_log.json"
    selected = {}

    class MultiCandidateProvider:
        def predict(self, **_kwargs):
            return [
                _replay_candidate(x=0.30, z=0.24, source="candidate_top0"),
                _replay_candidate(x=0.32, z=0.24, source="candidate_top1"),
                _replay_candidate(x=0.34, z=0.24, source="candidate_top2"),
            ]

    def fake_visual_select(args, candidates, round_number, execution_log):
        selected["count"] = len(candidates)
        selected["round"] = round_number
        execution_log.setdefault("visual_selection_events", []).append({"selected_rank": 1, "candidate_count": len(candidates)})
        return [candidates[1]]

    monkeypatch.setattr(closed_loop, "build_provider", lambda _args: MultiCandidateProvider())
    monkeypatch.setattr(closed_loop, "visual_select_candidates_if_needed", fake_visual_select)
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "graspnet",
        "--visual-select-candidate",
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert selected == {"count": 3, "round": 1}
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["attempts"][0]["candidate_rank"] == 1
    assert data["attempts"][0]["candidate_source"] == "candidate_top1"
    assert data["visual_selection_events"][0]["selected_rank"] == 1


def test_visual_select_candidates_cancel_returns_empty(monkeypatch, tmp_path):
    candidates = [_replay_candidate(source="top0"), _replay_candidate(source="top1")]
    args = closed_loop.build_parser().parse_args(["--visual-select-candidate"])
    calls = {"show": 0}

    monkeypatch.setattr(closed_loop, "show_candidates_open3d", lambda *_args, **_kwargs: calls.__setitem__("show", calls["show"] + 1))
    monkeypatch.setattr("builtins.input", lambda _prompt: "")

    selected = closed_loop.visual_select_candidates_if_needed(args, candidates, 1, {})

    assert selected == []
    assert calls["show"] == 1


def test_closed_loop_composite_mock_verifier(monkeypatch, tmp_path):
    log_path = tmp_path / "composite_log.json"
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--verifier",
        "composite",
        "--composite-verifiers",
        "mock,mock",
        "--mock-verifier-outcomes",
        "success",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()
    assert exc.value.code == 0

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["attempts"][0]["verification"]["success"] is True
    assert "composite" in data["attempts"][0]["verification"]["reason"]


def test_closed_loop_uses_robot_and_gripper_config(monkeypatch, tmp_path):
    robot_config = tmp_path / "robot.yaml"
    gripper_config = tmp_path / "gripper.yaml"
    log_path = tmp_path / "config_log.json"
    robot_config.write_text(
        "\n".join(
            [
                "robot:",
                "  backend: stub",
                "  ip: 10.10.10.10",
                "  port: 1234",
                "  sdk_root: D:\\RobotSDK",
                "  base_linear_speed_m_s: 0.04",
            ]
        ),
        encoding="utf-8",
    )
    gripper_config.write_text(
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
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--robot-config",
        str(robot_config),
        "--gripper-config",
        str(gripper_config),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()
    assert exc.value.code == 0

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["robot_config"]["backend"] == "stub"
    assert data["gripper_config"]["port"] == "COM8"
    assert data["attempts"][0]["actions"][1]["speed"] == 300


def test_closed_loop_gripper_state_verifier_uses_attached_gripper(monkeypatch, tmp_path):
    log_path = tmp_path / "gripper_state_log.json"
    calls = {"close": None, "read_state": 0}

    class DummyRobot:
        def connect(self):
            return None

        def move_linear(self, *_args, **_kwargs):
            return None

        def stop(self):
            return None

    class State:
        motion_status = 6
        motion_status_name = "force_control_stop"
        fault_code = 0
        fault_names = ()
        opening_raw = 150
        power_raw = 420
        is_motion_finished = True

        @property
        def has_fault(self):
            return False

        def to_dict(self):
            return {
                "motion_status": self.motion_status,
                "motion_status_name": self.motion_status_name,
                "opening_raw": self.opening_raw,
                "power_raw": self.power_raw,
                "has_fault": self.has_fault,
            }

    class DummyGripper:
        def open(self, *_args, **_kwargs):
            return None

        def close(self, **kwargs):
            calls["close"] = kwargs

        def move_to(self, *_args, **_kwargs):
            raise AssertionError("hold close mode should not call move_to")

        def read_state(self):
            calls["read_state"] += 1
            return State()

    class SingleCandidateProvider:
        def predict(self, **_kwargs):
            return [_replay_candidate(z=0.24, source="gripper_state_test")]

    monkeypatch.setattr(closed_loop, "build_robot_and_gripper", lambda *_args, **_kwargs: (DummyRobot(), DummyGripper()))
    monkeypatch.setattr(closed_loop, "build_provider", lambda _args: SingleCandidateProvider())
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--verifier",
        "gripper_state",
        "--gripper-close-mode",
        "hold",
        "--gripper-power",
        "420",
        "--gripper-state-min-opening-raw",
        "30",
        "--gripper-state-min-power-raw",
        "300",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert calls["close"] == {"speed": 500, "power": 420, "hold": True}
    assert calls["read_state"] == 1
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "success"
    assert data["gripper_config"]["close_mode"] == "hold"
    assert data["verifier_config"]["name"] == "gripper_state"
    assert data["attempts"][0]["verification"]["success"] is True
    assert data["attempts"][0]["verification"]["details"]["opening_raw"] == 150


def test_closed_loop_exception_calls_stop(monkeypatch, tmp_path):
    log_path = tmp_path / "exception_log.json"
    stop_called = {"value": False}

    class FailingRobot:
        def connect(self):
            return None

        def move_linear(self, *_args, **_kwargs):
            raise RuntimeError("planned test failure")

        def stop(self):
            stop_called["value"] = True

    class DummyGripper:
        def open(self, *_args, **_kwargs):
            return None

        def move_to(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(closed_loop, "build_robot_and_gripper", lambda *_args, **_kwargs: (FailingRobot(), DummyGripper()))
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "1",
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(RuntimeError, match="planned test failure"):
        closed_loop.main()

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert stop_called["value"] is True
    assert data["result"] == "exception"
    assert data["robot_stop_called"] is True


def test_execute_requires_all_confirmations(monkeypatch):
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--execute",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(ValueError, match="--execute requires --confirm-real-hardware"):
        closed_loop.main()


def test_execute_requires_real_tcp_after_confirmations(monkeypatch):
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "anygrasp",
        "--execute",
        "--confirm-real-hardware",
        "--confirm-calibration",
        "--confirm-tcp",
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
        "--verifier",
        "manual",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(ValueError, match="T_grasp_tcp is required"):
        closed_loop.main()


def test_execute_forbids_mock_verifier_after_confirmations(monkeypatch, tmp_path):
    T_base_camera = _save_identity(tmp_path / "T_base_camera.npy")
    T_grasp_tcp = _save_identity(tmp_path / "T_grasp_tcp.npy")
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "anygrasp",
        "--execute",
        "--confirm-real-hardware",
        "--confirm-calibration",
        "--confirm-tcp",
        "--T-base-camera",
        str(T_base_camera),
        "--T-grasp-tcp",
        str(T_grasp_tcp),
        "--verifier",
        "mock",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(ValueError, match="requires a real verifier"):
        closed_loop.main()


def test_execute_forbids_mock_provider_after_confirmations(monkeypatch, tmp_path):
    T_base_camera = _save_identity(tmp_path / "T_base_camera.npy")
    T_grasp_tcp = _save_identity(tmp_path / "T_grasp_tcp.npy")
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--execute",
        "--confirm-real-hardware",
        "--confirm-calibration",
        "--confirm-tcp",
        "--T-base-camera",
        str(T_base_camera),
        "--T-grasp-tcp",
        str(T_grasp_tcp),
        "--verifier",
        "manual",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(ValueError, match="requires real candidates"):
        closed_loop.main()


def test_unsafe_candidates_do_not_connect_robot(monkeypatch, tmp_path):
    config = tmp_path / "reject_all.yaml"
    config.write_text(
        "\n".join(
            [
                "workspace_bounds:",
                "  xmin: -0.01",
                "  xmax: 0.01",
                "  ymin: -0.01",
                "  ymax: 0.01",
                "  zmin: 0.50",
                "  zmax: 0.60",
                "minimum_tcp_height_m: 0.50",
                "pre_grasp_offset_m: 0.10",
                "lift_distance_m: 0.08",
                "retreat_distance_m: 0.10",
                "maximum_speed_scale: 0.25",
            ]
        ),
        encoding="utf-8",
    )

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("robot/gripper should not be built before safety passes")

    monkeypatch.setattr(closed_loop, "build_robot_and_gripper", fail_if_called)
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "2",
        "--workspace-config",
        str(config),
        "--T-base-camera",
        str(ROOT / "calibration" / "T_base_camera.npy"),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()
    assert exc.value.code == 2


def test_closed_loop_replay_validates_candidate_package(monkeypatch, tmp_path):
    package_dir = tmp_path / "package"
    save_candidates([_replay_candidate()], package_dir)
    T_base_camera = _save_identity(tmp_path / "T_base_camera.npy")
    log_path = tmp_path / "replay_log.json"
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "replay",
        "--candidate-file",
        str(package_dir / "top_grasps.npy"),
        "--top-grasp-file",
        str(package_dir / "top_grasp.npy"),
        "--metadata-file",
        str(package_dir / "top_grasps_metadata.json"),
        "--T-base-camera",
        str(T_base_camera),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()
    assert exc.value.code == 0

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "success"
    assert data["replay_validation"]["ok"] is True
    assert data["replay_validation"]["safety"]["safe_candidate_count"] == 1


def test_closed_loop_replay_validation_failure_prevents_robot_build(monkeypatch, tmp_path):
    package_dir = tmp_path / "bad_package"
    save_candidates([_replay_candidate()], package_dir)
    metadata_path = package_dir / "top_grasps_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["unit_length"] = "mm"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    T_base_camera = _save_identity(tmp_path / "T_base_camera.npy")
    log_path = tmp_path / "replay_failure_log.json"

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("robot/gripper should not be built when replay validation fails")

    monkeypatch.setattr(closed_loop, "build_robot_and_gripper", fail_if_called)
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "replay",
        "--candidate-file",
        str(package_dir / "top_grasps.npy"),
        "--top-grasp-file",
        str(package_dir / "top_grasp.npy"),
        "--metadata-file",
        str(metadata_path),
        "--T-base-camera",
        str(T_base_camera),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(ValueError, match="replay candidate package validation failed"):
        closed_loop.main()

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "replay_validation_failed"
    assert data["replay_validation"]["ok"] is False
    assert any("unit_length" in issue["message"] for issue in data["replay_validation"]["issues"])


def test_closed_loop_can_reinfer_after_candidate_exhaustion(monkeypatch, tmp_path):
    log_path = tmp_path / "reinfer_log.json"
    calls = {"count": 0}

    class SingleCandidateProvider:
        def predict(self, **_kwargs):
            calls["count"] += 1
            return [_replay_candidate(z=0.24, source=f"round_{calls['count']}")]

    monkeypatch.setattr(closed_loop, "build_provider", lambda _args: SingleCandidateProvider())
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "2",
        "--max-inference-rounds",
        "2",
        "--mock-verifier-outcomes",
        "failure,success",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    assert calls["count"] == 2
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "success"
    assert len(data["inference_rounds"]) == 2
    assert data["attempts"][0]["inference_round"] == 1
    assert data["attempts"][1]["inference_round"] == 2
    assert data["round_transitions"] == ["inference round 1 exhausted; starting inference round 2"]


def test_closed_loop_default_does_not_reinfer(monkeypatch, tmp_path):
    log_path = tmp_path / "single_round_log.json"
    calls = {"count": 0}

    class SingleCandidateProvider:
        def predict(self, **_kwargs):
            calls["count"] += 1
            return [_replay_candidate(z=0.24)]

    monkeypatch.setattr(closed_loop, "build_provider", lambda _args: SingleCandidateProvider())
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--max-attempts",
        "2",
        "--mock-verifier-outcomes",
        "failure",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(ROOT / "config" / "grasp_safety.yaml"),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 2
    assert calls["count"] == 1
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "failed"
    assert len(data["inference_rounds"]) == 1


def test_closed_loop_example_observation_records_rgbd_paths(monkeypatch, tmp_path):
    log_path = tmp_path / "example_log.json"
    capture_dir = tmp_path / "capture"
    workspace_config = tmp_path / "workspace.yaml"
    workspace_config.write_text(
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
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "mock",
        "--observation-source",
        "example",
        "--capture-dir",
        str(capture_dir),
        "--max-attempts",
        "1",
        "--mock-verifier-outcomes",
        "success",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(workspace_config),
        "--execution-log",
        str(log_path),
        "--sdk-root",
        str(ROOT / "third_party" / "anygrasp_sdk"),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["observation_source"] == "example"
    assert data["output_dir"] == "output/grasp_runs"
    assert data["observations"][0]["source"] == "official_example"
    assert Path(data["observations"][0]["color"]).exists()
    assert Path(data["observations"][0]["depth"]).exists()


def test_closed_loop_example_plan_logs_candidate_package_and_no_hardware(monkeypatch, tmp_path):
    log_path = tmp_path / "example_plan_log.json"
    capture_dir = tmp_path / "capture"
    output_dir = tmp_path / "out"
    workspace_config = _wide_workspace(tmp_path / "workspace.yaml")

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("example plan-only must not construct robot/gripper")

    class SingleCandidateProvider:
        def predict(self, **_kwargs):
            return [_replay_candidate(z=0.24, source="fake_anygrasp_example")]

    monkeypatch.setattr(closed_loop, "build_robot_and_gripper", fail_if_called)
    monkeypatch.setattr(closed_loop, "build_provider", lambda _args: SingleCandidateProvider())
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "anygrasp",
        "--observation-source",
        "example",
        "--capture-dir",
        str(capture_dir),
        "--output-dir",
        str(output_dir),
        "--execution-stage",
        "plan-only",
        "--max-attempts",
        "1",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(workspace_config),
        "--execution-log",
        str(log_path),
        "--sdk-root",
        str(ROOT / "third_party" / "anygrasp_sdk"),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["result"] == "stage_complete"
    assert data["observation_source"] == "example"
    assert data["capture_dir"] == str(capture_dir)
    assert data["output_dir"] == str(output_dir)
    assert data["candidate_io"]["save_candidates"] is True
    assert data["latest_candidate_package"]["latest"]["metadata"] == str(output_dir / "top_grasps_metadata.json")
    assert data["stage_completion"]["stage"] == "plan-only"
    assert data["stage_completion"]["robot_gripper_constructed"] is False
    assert data["attempts"][0]["candidate_source"] == "fake_anygrasp_example"


def test_closed_loop_realsense_uses_matching_input_and_output_run_dirs(monkeypatch, tmp_path):
    log_path = tmp_path / "realsense_log.json"
    capture_root = tmp_path / "input" / "realsense_runs"
    output_root = tmp_path / "output" / "grasp_runs"
    workspace_config = _wide_workspace(tmp_path / "workspace.yaml")

    class FakeCamera:
        def __init__(self, **_kwargs):
            return None

        def start(self):
            return None

        def stop(self):
            return None

        def get_frames(self):
            color_bgr = np.full((6, 6, 3), 120, dtype=np.uint8)
            depth = np.full((6, 6), 500, dtype=np.uint16)
            return color_bgr, depth

        def intrinsics(self):
            return {"width": 6, "height": 6, "fx": 100.0, "fy": 100.0, "cx": 3.0, "cy": 3.0, "depth_scale": 0.001}

    class SingleCandidateProvider:
        def predict(self, **kwargs):
            assert Path(kwargs["color_path"]).name == "color.png"
            assert Path(kwargs["depth_path"]).name == "depth.png"
            assert Path(kwargs["intrinsics_path"]).name == "intrinsics.json"
            return [_replay_candidate(z=0.24, source="fake_realsense_graspnet")]

    monkeypatch.setattr(closed_loop, "RealSenseCamera", FakeCamera)
    monkeypatch.setattr(closed_loop, "build_provider", lambda _args: SingleCandidateProvider())
    argv = [
        "run_closed_loop_grasp.py",
        "--provider",
        "graspnet",
        "--observation-source",
        "realsense",
        "--capture-dir",
        str(capture_root),
        "--output-dir",
        str(output_root),
        "--capture-index",
        "7",
        "--execution-stage",
        "plan-only",
        "--max-attempts",
        "1",
        "--T-base-camera",
        str(_save_identity(tmp_path / "T_base_camera.npy")),
        "--workspace-config",
        str(workspace_config),
        "--execution-log",
        str(log_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        closed_loop.main()

    assert exc.value.code == 0
    input_run = capture_root / "rs_000007"
    output_run = output_root / "rs_000007"
    assert (input_run / "color.png").exists()
    assert (input_run / "depth.png").exists()
    assert (input_run / "intrinsics.json").exists()
    assert (input_run / "manifest.json").exists()
    assert (output_run / "top_grasp.npy").exists()
    assert (output_run / "top_grasps.npy").exists()
    assert (output_run / "top_grasps_metadata.json").exists()
    assert (output_run / "manifest.json").exists()
    output_manifest = json.loads((output_run / "manifest.json").read_text(encoding="utf-8"))
    assert output_manifest["run_id"] == "rs_000007"
    assert output_manifest["input_run_dir"] == str(input_run)
    assert output_manifest["files"]["top_grasps"] == "top_grasps.npy"
    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["capture_dir"] == str(capture_root)
    assert data["output_dir"] == str(output_run)
    assert data["observations"][0]["run_id"] == "rs_000007"
    assert data["observations"][0]["run_dir"] == str(input_run)
    assert data["latest_candidate_package"]["latest"]["metadata"] == str(output_run / "top_grasps_metadata.json")
