from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_anygrasp_official_demo import (
    build_demo_command,
    build_license_command,
    build_parser,
    build_report,
    format_report,
)


def _write(path: Path, data: bytes = b"demo") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _minimal_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    project = tmp_path / "project"
    sdk = project / "third_party" / "anygrasp_sdk"
    detection = sdk / "grasp_detection"
    _write(detection / "demo.py", b"print('demo')\n")
    _write(detection / "example_data" / "color.png", b"color")
    _write(detection / "example_data" / "depth.png", b"depth")
    _write(detection / "gsnet.so", b"\x7fELF")
    _write(detection / "lib_cxx.so", b"\x7fELF")
    _write(detection / "license" / "licenseCfg.json", b"{}")
    _write(sdk / "license_registration" / "license_checker", b"\x7fELF")
    _write(sdk / "pointnet2" / "pointnet2" / "__init__.py", b"")
    checkpoint = detection / "log" / "checkpoint_detection.tar"
    _write(checkpoint, b"checkpoint")
    return project, sdk, checkpoint


def test_build_official_demo_commands_use_sdk_layout(tmp_path):
    project, sdk, checkpoint = _minimal_project(tmp_path)

    license_command, license_cwd = build_license_command(sdk)
    demo_command, demo_cwd = build_demo_command("python", sdk, checkpoint)

    assert license_command[-2:] == ["-c", str(sdk / "grasp_detection" / "license" / "licenseCfg.json")]
    assert license_cwd == sdk / "license_registration"
    assert demo_cwd == sdk / "grasp_detection"
    assert demo_command == [
        "python",
        "demo.py",
        "--checkpoint_path",
        "log/checkpoint_detection.tar",
        "--top_down_grasp",
    ]
    assert project.exists()


def test_check_report_defaults_to_no_hardware_static_check(tmp_path):
    project, _sdk, _checkpoint = _minimal_project(tmp_path)
    args = build_parser().parse_args(
        [
            "--project-root",
            str(project),
            "--sdk-root",
            "third_party/anygrasp_sdk",
            "--checkpoint-path",
            "third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar",
        ]
    )

    report = build_report(args)
    text = format_report(report)

    assert report["license_check"] is None
    assert report["detection_demo"] is None
    assert report["official_demo_verified"] is False
    assert report["blocker_code"] in {"D/H", "D", "E", "F", "G", "H", "I"}
    assert "This check never opens AUBO or EG2-4C connections." in report["notes"]
    assert "planned commands:" in text


def test_check_report_classifies_missing_checkpoint(tmp_path):
    project, _sdk, checkpoint = _minimal_project(tmp_path)
    checkpoint.unlink()
    args = build_parser().parse_args(
        [
            "--project-root",
            str(project),
            "--sdk-root",
            "third_party/anygrasp_sdk",
            "--checkpoint-path",
            "third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar",
        ]
    )

    report = build_report(args)

    assert report["blocker_code"] == "C"
    assert "checkpoint" in report["blocker_reason"]
