from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from success_detection import CompositeVerifier, GripperStateVerifier, ManualVerifier, MockSequenceVerifier, VisionVerifier, build_verifier


class DummyGripperState:
    def __init__(
        self,
        *,
        motion_status=6,
        motion_status_name="force_control_stop",
        fault_code=0,
        fault_names=(),
        opening_raw=120,
        power_raw=400,
        is_motion_finished=True,
    ):
        self.motion_status = motion_status
        self.motion_status_name = motion_status_name
        self.fault_code = fault_code
        self.fault_names = tuple(fault_names)
        self.opening_raw = opening_raw
        self.power_raw = power_raw
        self.is_motion_finished = is_motion_finished

    @property
    def has_fault(self):
        return self.fault_code != 0

    def to_dict(self):
        return {
            "motion_status": self.motion_status,
            "motion_status_name": self.motion_status_name,
            "fault_code": self.fault_code,
            "fault_names": list(self.fault_names),
            "opening_raw": self.opening_raw,
            "power_raw": self.power_raw,
            "is_motion_finished": self.is_motion_finished,
        }


def test_manual_verifier_success(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt: "success")

    result = ManualVerifier().verify()

    assert result.success is True
    assert "operator" in result.reason


def test_manual_verifier_failure_after_invalid(monkeypatch):
    answers = iter(["maybe", "failure"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    result = ManualVerifier().verify()

    assert result.success is False
    assert "operator" in result.reason


def test_mock_sequence_reuses_last_outcome():
    verifier = MockSequenceVerifier([False, True])

    assert verifier.verify().success is False
    assert verifier.verify().success is True
    assert verifier.verify().success is True


def _write_rgb(path: Path, value: int) -> Path:
    Image.fromarray(np.full((20, 20, 3), value, dtype=np.uint8)).save(path)
    return path


def _write_depth(path: Path, value: int) -> Path:
    Image.fromarray(np.full((20, 20), value, dtype=np.uint16)).save(path)
    return path


def test_build_verifier_and_empty_vision_fails_closed():
    assert build_verifier("mock", "failure,success").verify().success is False
    result = GripperStateVerifier().verify()
    assert result.success is False
    assert "no attached" in result.reason
    vision = VisionVerifier().verify()
    assert vision.success is False
    assert "needs before/after" in vision.reason


def test_vision_verifier_detects_depth_scene_change(tmp_path):
    before = _write_depth(tmp_path / "before.png", 1000)
    after = _write_depth(tmp_path / "after.png", 1100)

    result = VisionVerifier(
        before_depth_path=before,
        after_depth_path=after,
        depth_delta_raw=30,
        min_changed_pixels=10,
        min_changed_ratio=0.01,
    ).verify()

    assert result.success is True
    assert result.details["depth_change"]["changed_pixels"] == 400


def test_vision_verifier_rejects_small_change(tmp_path):
    before = _write_rgb(tmp_path / "before.png", 50)
    after = _write_rgb(tmp_path / "after.png", 60)

    result = VisionVerifier(
        before_color_path=before,
        after_color_path=after,
        color_delta_raw=35,
        min_changed_pixels=10,
        min_changed_ratio=0.01,
    ).verify()

    assert result.success is False
    assert "below thresholds" in result.reason


def test_vision_verifier_uses_capture_after_callback(tmp_path):
    before = _write_depth(tmp_path / "before.png", 1000)
    after = _write_depth(tmp_path / "after.png", 900)
    verifier = VisionVerifier(
        before_depth_path=before,
        capture_after=lambda: {"depth": str(after)},
        depth_delta_raw=30,
        min_changed_pixels=10,
        min_changed_ratio=0.01,
    )

    result = verifier.verify()

    assert result.success is True
    assert result.details["after_depth"] == str(after)


def test_gripper_state_verifier_success_from_attached_gripper():
    class Gripper:
        def read_state(self):
            return DummyGripperState(opening_raw=140, power_raw=500)

    verifier = GripperStateVerifier(min_opening_raw=20, min_power_raw=300)
    verifier.attach_gripper(Gripper())

    result = verifier.verify()

    assert result.success is True
    assert "opening_raw=140" in result.reason
    assert result.details["power_raw"] == 500


def test_gripper_state_verifier_rejects_fault_or_fully_closed_state():
    faulted = GripperStateVerifier(state_reader=lambda: DummyGripperState(fault_code=0x02, fault_names=("overheat_fault",)))
    no_object = GripperStateVerifier(state_reader=lambda: DummyGripperState(motion_status=2, motion_status_name="min_closed_in_place", opening_raw=0))

    assert faulted.verify().success is False
    result = no_object.verify()

    assert result.success is False
    assert "not a configured" in result.reason


def test_gripper_state_verifier_supports_configured_status_thresholds():
    verifier = GripperStateVerifier(
        state_reader=lambda: DummyGripperState(motion_status=3, motion_status_name="stopped_in_place", opening_raw=50),
        success_statuses="3,stopped_in_place",
        min_opening_raw=40,
    )

    assert verifier.verify().success is True


def test_composite_verifier_all_success():
    verifier = CompositeVerifier([MockSequenceVerifier([True]), MockSequenceVerifier([True])])

    result = verifier.verify()

    assert result.success is True
    assert "composite" in result.reason


def test_composite_verifier_any_failure():
    verifier = CompositeVerifier([MockSequenceVerifier([True]), MockSequenceVerifier([False])])

    result = verifier.verify()

    assert result.success is False
    assert "False" in result.reason


def test_build_composite_verifier_default_is_explicitly_blocked_by_unimplemented_child():
    verifier = build_verifier("composite")

    result = verifier.verify()

    assert result.success is False
    assert "gripper_state has no attached" in result.reason


def test_build_composite_verifier_with_mock_children():
    verifier = build_verifier("composite", mock_outcomes="success", composite_verifiers="mock,mock")

    assert verifier.verify().success is True
