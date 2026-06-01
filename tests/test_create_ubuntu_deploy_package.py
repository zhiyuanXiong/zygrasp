from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from create_ubuntu_deploy_package import build_manifest, create_archive, iter_package_files


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_deploy_package_manifest_excludes_local_environment_and_pytest_output():
    files = iter_package_files()
    names = [_rel(path) for path in files]
    manifest = build_manifest(files)

    assert manifest["ok_for_copy_package"] is True
    assert "scripts/run_ubuntu_closed_loop.sh" in names
    assert "scripts/create_ubuntu_deploy_package.py" in names
    assert "scripts/visualize_candidate_package.py" in names
    assert "scripts/review_calibration.py" in names
    assert "scripts/first_grasp_status.py" in names
    assert "docs/first_grasp_runbook.md" in names
    assert "third_party/anygrasp_sdk/grasp_detection/demo.py" in names
    assert "calibration/T_grasp_tcp_legacy_0512_1.npy" in names
    assert not any(name.startswith(".conda/") for name in names)
    assert not any(name.startswith(".tmp/") for name in names)
    assert not any("__pycache__" in name for name in names)
    assert not any(name.startswith("output/pytest_") for name in names)
    assert not any(name.startswith("output/") for name in names)
    assert len(names) == len(set(names))


def test_deploy_package_archive_has_top_level_directory(tmp_path):
    files = [
        ROOT / "scripts" / "run_ubuntu_closed_loop.sh",
        ROOT / "requirements-ubuntu20-anygrasp.txt",
    ]
    archive = tmp_path / "deploy.tar.gz"

    create_archive(files, archive, "anygrasp")

    with tarfile.open(archive, "r:gz") as tar:
        names = tar.getnames()
    assert "anygrasp/scripts/run_ubuntu_closed_loop.sh" in names
    assert "anygrasp/requirements-ubuntu20-anygrasp.txt" in names
