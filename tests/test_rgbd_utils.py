from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from rgbd_utils import load_intrinsics, official_example_intrinsics, rgbd_to_points


def test_official_example_rgbd_to_points():
    color = ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "example_data" / "color.png"
    depth = ROOT / "third_party" / "anygrasp_sdk" / "grasp_detection" / "example_data" / "depth.png"

    points, colors, intr, metadata = rgbd_to_points(color, depth)

    assert points.shape[1] == 3
    assert colors.shape[1] == 3
    assert points.shape[0] == colors.shape[0]
    assert points.shape[0] == metadata["valid_point_count"]
    assert intr.source == "official_anygrasp_demo_default"
    assert np.all(points[:, 2] > 0)


def test_intrinsics_json_cam_k(tmp_path):
    path = tmp_path / "intrinsics.json"
    path.write_text(
        json.dumps(
            {
                "width": 2,
                "height": 2,
                "cam_K": [100.0, 0.0, 1.0, 0.0, 101.0, 1.5, 0.0, 0.0, 1.0],
                "depth_scale": 0.001,
            }
        ),
        encoding="utf-8",
    )

    intr = load_intrinsics(path)

    assert intr.width == 2
    assert intr.height == 2
    assert intr.fx == 100.0
    assert intr.fy == 101.0
    assert intr.cx == 1.0
    assert intr.cy == 1.5


def test_official_example_intrinsics_defaults():
    intr = official_example_intrinsics()
    assert intr.fx == 927.17
    assert intr.depth_scale == 0.001
