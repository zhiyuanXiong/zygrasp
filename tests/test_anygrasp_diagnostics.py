from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from anygrasp_diagnostics import diagnose_anygrasp_sdk, format_report


def test_anygrasp_diagnostics_current_blocker():
    report = diagnose_anygrasp_sdk(ROOT / "third_party" / "anygrasp_sdk", ROOT / "lisence" / "checkpoint_detection.tar")

    assert report["sdk_root_exists"] is True
    assert report["files"]["gsnet"]["exists"] is True
    assert report["files"]["license_cfg"]["exists"] is True
    assert report["files"]["checkpoint_detection"]["exists"] is True
    assert report["blocker_code"] in {"D/H", "E", "H", "I"}
    assert "dependencies" in report
    assert "torch" in report["dependencies"]
    assert "pointnet2._ext" in report["dependencies"]
    assert report["graspnetAPI_source_exists"] is True


def test_anygrasp_diagnostics_missing_checkpoint(tmp_path):
    report = diagnose_anygrasp_sdk(ROOT / "third_party" / "anygrasp_sdk", tmp_path / "missing.tar")

    assert report["blocker_code"] == "C"
    assert "checkpoint" in report["blocker_reason"]


def test_anygrasp_diagnostics_format_report():
    report = diagnose_anygrasp_sdk(ROOT / "third_party" / "anygrasp_sdk", ROOT / "lisence" / "checkpoint_detection.tar")
    text = format_report(report)

    assert "blocker:" in text
    assert "dependencies:" in text
    assert "pointnet2_source_exists:" in text
    assert "graspnetAPI_source_exists:" in text
    assert "gsnet" in text
