from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from review_calibration import build_parser, build_review


def _save_transform(path: Path, translation=(0.0, 0.0, 0.0)) -> Path:
    T = np.eye(4)
    T[:3, 3] = translation
    np.save(path, T)
    return path


def _args(tmp_path, *extra):
    t_base = _save_transform(tmp_path / "T_base_camera.npy", translation=(0.2, 0.0, 0.4))
    t_tcp = _save_transform(tmp_path / "T_grasp_tcp.npy", translation=(0.0, 0.0, -0.175))
    return build_parser().parse_args(
        [
            "--T-base-camera",
            str(t_base),
            "--T-grasp-tcp",
            str(t_tcp),
            "--operator",
            "tester",
            "--note",
            "onsite frame direction checked",
            *extra,
        ]
    )


def test_review_calibration_builds_approved_report(tmp_path):
    review = build_review(_args(tmp_path, "--approve"))

    assert review["approved"] is True
    assert review["operator"] == "tester"
    assert review["transform_validation"]["ok"] is True
    assert review["transform_validation"]["T_base_camera"]["ok"] is True
    assert review["transform_validation"]["T_grasp_tcp"]["translation_m"] == [0.0, 0.0, -0.175]


def test_review_calibration_can_check_composed_base_tcp(tmp_path):
    t_camera_grasp = _save_transform(tmp_path / "T_camera_grasp.npy", translation=(0.1, 0.0, 0.2))
    review = build_review(_args(tmp_path, "--T-camera-grasp", str(t_camera_grasp), "--approve"))

    composed = review["transform_validation"]["T_base_tcp"]

    assert composed["checked"] is True
    assert composed["ok"] is True
    assert np.allclose(composed["translation_m"], [0.3, 0.0, 0.425])


def test_review_calibration_approval_requires_operator(tmp_path):
    args = _args(tmp_path, "--approve")
    args.operator = ""

    with pytest.raises(ValueError, match="operator"):
        build_review(args)


def test_review_calibration_rejects_approval_when_transform_invalid(tmp_path):
    args = _args(tmp_path, "--approve")
    bad = np.eye(4)
    bad[3, 3] = 2.0
    np.save(args.T_grasp_tcp, bad)

    with pytest.raises(ValueError, match="transform validation failed"):
        build_review(args)
