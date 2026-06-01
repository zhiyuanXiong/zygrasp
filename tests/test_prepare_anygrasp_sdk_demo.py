from pathlib import Path
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prepare_anygrasp_sdk_demo import (
    apply_plan,
    build_plan,
    format_plan,
    plan_to_dict,
    python_tag_for_version,
)


def _write(path: Path, data: bytes = b"demo") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _make_minimal_sdk(tmp_path: Path, python_tag: str = "310") -> tuple[Path, Path, Path, Path]:
    sdk = tmp_path / "anygrasp_sdk"
    binary_suffix = f"cpython-{python_tag}-x86_64-linux-gnu.so"
    _write(sdk / "grasp_detection" / "gsnet_versions" / f"gsnet.{binary_suffix}", b"gsnet")
    _write(sdk / "grasp_tracking" / "tracker_versions" / f"tracker.{binary_suffix}", b"tracker")
    _write(sdk / "license_registration" / "lib_cxx_versions" / f"lib_cxx.{binary_suffix}", b"lib")

    license_zip = tmp_path / "license.zip"
    with zipfile.ZipFile(license_zip, "w") as zf:
        zf.writestr("license/licenseCfg.json", "{}")
        zf.writestr("license/user.lic", "licensed")

    detection_checkpoint = tmp_path / "checkpoint_detection.tar"
    tracking_checkpoint = tmp_path / "checkpoint_tracking.tar"
    _write(detection_checkpoint, b"detection")
    _write(tracking_checkpoint, b"tracking")
    return sdk, license_zip, detection_checkpoint, tracking_checkpoint


def test_python_tag_for_version_matches_official_names():
    assert python_tag_for_version(3, 6) == "36m"
    assert python_tag_for_version(3, 7) == "37m"
    assert python_tag_for_version(3, 10) == "310"
    assert python_tag_for_version(3, 13) == "313"

    with pytest.raises(ValueError):
        python_tag_for_version(2, 7)


def test_build_plan_selects_expected_resources(tmp_path):
    sdk, license_zip, detection_checkpoint, tracking_checkpoint = _make_minimal_sdk(tmp_path)
    plan = build_plan(
        sdk,
        license_zip,
        detection_checkpoint,
        tracking_checkpoint,
        python_tag="310",
    )
    rendered = format_plan(plan)
    as_dict = plan_to_dict(plan)

    assert plan.missing_sources == ()
    assert "gsnet.cpython-310-x86_64-linux-gnu.so" in rendered
    assert "tracker.cpython-310-x86_64-linux-gnu.so" in rendered
    assert "python demo.py --checkpoint_path log/checkpoint_detection.tar --top_down_grasp" in rendered
    assert as_dict["python_tag"] == "310"
    assert len(as_dict["steps"]) == 8


def test_apply_plan_copies_binaries_checkpoints_and_license(tmp_path):
    sdk, license_zip, detection_checkpoint, tracking_checkpoint = _make_minimal_sdk(tmp_path)
    plan = build_plan(
        sdk,
        license_zip,
        detection_checkpoint,
        tracking_checkpoint,
        python_tag="310",
    )

    apply_plan(plan)

    assert (sdk / "grasp_detection" / "gsnet.so").read_bytes() == b"gsnet"
    assert (sdk / "grasp_detection" / "lib_cxx.so").read_bytes() == b"lib"
    assert (sdk / "grasp_detection" / "log" / "checkpoint_detection.tar").read_bytes() == b"detection"
    assert (sdk / "grasp_detection" / "license" / "licenseCfg.json").read_text() == "{}"
    assert (sdk / "grasp_tracking" / "tracker.so").read_bytes() == b"tracker"
    assert (sdk / "grasp_tracking" / "log" / "checkpoint_tracking.tar").read_bytes() == b"tracking"
    assert (sdk / "grasp_tracking" / "license" / "user.lic").read_text() == "licensed"


def test_apply_plan_rejects_unsafe_license_zip_member(tmp_path):
    sdk, license_zip, detection_checkpoint, tracking_checkpoint = _make_minimal_sdk(tmp_path)
    with zipfile.ZipFile(license_zip, "w") as zf:
        zf.writestr("../outside.txt", "bad")

    plan = build_plan(
        sdk,
        license_zip,
        detection_checkpoint,
        tracking_checkpoint,
        python_tag="310",
        include_tracking=False,
    )

    with pytest.raises(ValueError, match="Unsafe license archive member"):
        apply_plan(plan)


def test_build_plan_reports_missing_python_binary(tmp_path):
    sdk, license_zip, detection_checkpoint, tracking_checkpoint = _make_minimal_sdk(tmp_path, python_tag="310")
    plan = build_plan(
        sdk,
        license_zip,
        detection_checkpoint,
        tracking_checkpoint,
        python_tag="311",
        include_tracking=False,
    )

    missing = "\n".join(str(path) for path in plan.missing_sources)
    assert "gsnet.cpython-311-x86_64-linux-gnu.so" in missing
