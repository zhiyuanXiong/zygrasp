from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import GraspCandidate, load_candidates, save_candidates


def test_candidate_validation_and_roundtrip(tmp_path):
    T = np.eye(4)
    T[:3, 3] = [0.3, 0.0, 1.0]
    candidate = GraspCandidate.from_pose(T, width=0.04, score=0.9, source="test", collision_free=True)

    save_candidates([candidate], tmp_path)
    loaded = load_candidates(tmp_path / "top_grasps.npy", tmp_path / "top_grasps_metadata.json")

    assert len(loaded) == 1
    assert np.allclose(loaded[0].T_camera_grasp, T)
    assert loaded[0].width == 0.04
    assert loaded[0].score == 0.9
    assert loaded[0].source == "test"


def test_rejects_bad_transform():
    T = np.eye(4)
    T[3, 3] = 2.0
    try:
        GraspCandidate.from_pose(T)
    except ValueError as exc:
        assert "last row" in str(exc)
    else:
        raise AssertionError("bad transform was accepted")
