from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from realsense_capture import save_capture, save_capture_run_folder


def test_save_capture_writes_rgb_color_png(tmp_path):
    color_bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)
    depth = np.array([[123]], dtype=np.uint16)
    intrinsics = {
        "width": 1,
        "height": 1,
        "fx": 1.0,
        "fy": 1.0,
        "cx": 0.0,
        "cy": 0.0,
        "depth_scale": 0.001,
    }

    save_capture(tmp_path, 0, color_bgr, depth, intrinsics)

    saved_rgb = np.asarray(Image.open(tmp_path / "color_000000.png"))
    assert saved_rgb.tolist() == [[[30, 20, 10]]]
    assert (tmp_path / "depth_000000.png").exists()
    assert (tmp_path / "intrinsics_000000.json").exists()


def test_save_capture_run_folder_writes_input_manifest(tmp_path):
    color_bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)
    depth = np.array([[123]], dtype=np.uint16)
    intrinsics = {
        "width": 1,
        "height": 1,
        "fx": 1.0,
        "fy": 1.0,
        "cx": 0.0,
        "cy": 0.0,
        "depth_scale": 0.001,
    }

    run_dir = save_capture_run_folder(tmp_path, 2, color_bgr, depth, intrinsics)

    assert run_dir == tmp_path / "rs_000002"
    assert np.asarray(Image.open(run_dir / "color.png")).tolist() == [[[30, 20, 10]]]
    assert (run_dir / "depth.png").exists()
    assert (run_dir / "depth_vis.png").exists()
    assert (run_dir / "intrinsics.json").exists()
    assert (run_dir / "manifest.json").exists()
