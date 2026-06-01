from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = ROOT / "calibration"
if str(CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(CALIBRATION_DIR))

from legacy_tcp_from_grasp import PROFILES, make_legacy_grasp_B, make_legacy_grasp_tcp, write_legacy_tcp


def test_legacy_tcp_is_inverse_of_old_grasp_B():
    T_grasp_B = make_legacy_grasp_B(tool_length_m=0.175, x_offset_m=0.0009, y_offset_m=0.0029)
    T_grasp_tcp = make_legacy_grasp_tcp(tool_length_m=0.175, x_offset_m=0.0009, y_offset_m=0.0029)

    assert np.allclose(T_grasp_B @ T_grasp_tcp, np.eye(4))
    assert np.allclose(T_grasp_tcp[:3, 3], [-0.0009, -0.0029, -0.175])


def test_write_legacy_tcp_saves_matrix_text_and_metadata(tmp_path):
    output = tmp_path / "T_grasp_tcp_legacy.npy"

    metadata = write_legacy_tcp(output=output, profile=PROFILES["grasp_0512_1"])

    saved = np.load(output)
    assert np.allclose(saved, make_legacy_grasp_tcp(tool_length_m=0.175))
    assert Path(metadata["text_output"]).exists()
    assert Path(metadata["metadata_output"]).exists()
    assert metadata["legacy_formula"] == "T_move_pick = T_obj_base @ inv(T_grasp_B)"
    assert metadata["derivation"] == "T_grasp_tcp = inv(T_grasp_B)"
