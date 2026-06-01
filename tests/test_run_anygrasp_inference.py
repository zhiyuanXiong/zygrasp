from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

import run_anygrasp_inference
from grasp_types import GraspCandidate


def _candidate():
    import numpy as np

    T = np.eye(4)
    T[:3, 3] = [0.1, 0.0, 0.3]
    return GraspCandidate.from_pose(T, width=0.04, score=0.8, source="fake_anygrasp", rank=0)


def test_mock_inference_records_rgbd_metadata(monkeypatch, tmp_path):
    color = ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "example_data" / "color.png"
    depth = ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "example_data" / "depth.png"
    output = tmp_path / "out"

    argv = [
        "run_anygrasp_inference.py",
        "--provider",
        "mock",
        "--inspect-rgbd",
        "--color",
        str(color),
        "--depth",
        str(depth),
        "--output-dir",
        str(output),
        "--max-grasps",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    run_anygrasp_inference.main()

    metadata = json.loads((output / "top_grasps_metadata.json").read_text(encoding="utf-8"))
    assert metadata["input_frame_paths"]["color"] == str(color)
    assert metadata["run_metadata"]["rgbd"]["valid_point_count"] > 0
    assert metadata["run_metadata"]["rgbd"]["intrinsics"]["source"] == "official_anygrasp_demo_default"
    assert len(metadata["candidates"]) == 2


def test_official_example_shortcut_feeds_anygrasp_provider(monkeypatch, tmp_path):
    output = tmp_path / "out"
    captured = {}

    class FakeAnyGraspProvider:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def predict(self, **kwargs):
            captured["predict"] = kwargs
            return [_candidate()]

    monkeypatch.setattr(run_anygrasp_inference, "AnyGraspProvider", FakeAnyGraspProvider)
    argv = [
        "run_anygrasp_inference.py",
        "--provider",
        "anygrasp",
        "--official-example",
        "--output-dir",
        str(output),
        "--max-grasps",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    run_anygrasp_inference.main()

    color = ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "example_data" / "color.png"
    depth = ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "example_data" / "depth.png"
    assert captured["predict"]["color_path"] == str(color)
    assert captured["predict"]["depth_path"] == str(depth)
    metadata = json.loads((output / "top_grasps_metadata.json").read_text(encoding="utf-8"))
    assert metadata["input_frame_paths"]["color"] == str(color)
    assert metadata["run_metadata"]["rgbd"]["intrinsics"]["source"] == "official_anygrasp_demo_default"
    assert metadata["candidates"][0]["source"] == "fake_anygrasp"
