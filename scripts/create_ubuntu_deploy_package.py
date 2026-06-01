"""Create an auditable Ubuntu deployment archive for the AnyGrasp project."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
import json
from pathlib import Path
import sys
import tarfile
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INCLUDE_ROOTS = [
    "AGENTS.md",
    "GRASPNET_BASELINE_DEPLOY.md",
    "PORTABLE_E_DRIVE.md",
    "pytest.ini",
    "requirements-graspnet-baseline-demo.txt",
    "requirements-ubuntu20-anygrasp.txt",
    "scripts/anygrasp-conda-explicit.txt",
    "scripts/anygrasp-pip-freeze.txt",
    "calibration",
    "checkpoints",
    "config",
    "docs",
    "grasp",
    "input",
    "jiazhua",
    "lisence",
    "scripts",
    "tests",
    "third_party",
]

EXCLUDE_PARTS = {
    ".conda",
    ".git",
    ".pytest_cache",
    ".tmp",
    "__pycache__",
    "build",
    "dist",
    "tmp",
    "temp",
}

EXCLUDE_GLOBS = [
    "*.pyc",
    "*.pyo",
    "*.egg-info",
    "output/pytest_*",
    "output/diagnostics/*",
    "output/bringup/*",
    "output/hardware_smoke/*",
    "output/closed_loop_round_*",
]


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def _is_excluded(relative_path: str, path: Path) -> bool:
    parts = set(Path(relative_path).parts)
    if parts & EXCLUDE_PARTS:
        return True
    for pattern in EXCLUDE_GLOBS:
        if fnmatch.fnmatch(relative_path, pattern):
            return True
    if relative_path.startswith("output/"):
        return True
    return False


def iter_package_files() -> list[Path]:
    files: list[Path] = []
    seen: set[str] = set()
    for root_name in INCLUDE_ROOTS:
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        if root.is_file():
            relative = _relative(root)
            if not _is_excluded(relative, root) and relative not in seen:
                files.append(root)
                seen.add(relative)
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            relative = _relative(path)
            if not _is_excluded(relative, path) and relative not in seen:
                files.append(path)
                seen.add(relative)
    return sorted(files, key=lambda item: _relative(item))


def _sum_size(files: Iterable[Path]) -> int:
    return sum(path.stat().st_size for path in files if path.exists())


def _has_path(files: list[Path], relative_path: str) -> bool:
    target = relative_path.replace("\\", "/")
    return any(_relative(path) == target for path in files)


def build_manifest(files: list[Path], *, archive_path: Path | None = None, dry_run: bool = True) -> dict:
    required_for_copy = [
        "scripts/setup_ubuntu20_anygrasp.sh",
        "scripts/run_ubuntu_closed_loop.sh",
        "scripts/create_ubuntu_deploy_package.py",
        "scripts/visualize_candidate_package.py",
        "scripts/review_calibration.py",
        "scripts/review_candidate_package.py",
        "scripts/first_grasp_status.py",
        "requirements-ubuntu20-anygrasp.txt",
        "third_party/anygrasp_sdk/grasp_detection/demo.py",
        "third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar",
        "third_party/anygrasp_sdk/grasp_detection/license/licenseCfg.json",
        "third_party/aubo/Aubo.py",
        "config/robot.yaml",
        "config/gripper.yaml",
        "config/grasp_safety.yaml",
        "docs/first_grasp_runbook.md",
        "calibration/T_base_camera.npy",
        "calibration/T_grasp_tcp_legacy_0512_1.npy",
    ]
    excluded_examples = [
        ".conda",
        ".tmp",
        "output/pytest_*",
        "__pycache__",
        "output/diagnostics",
        "output/bringup",
        "output/hardware_smoke",
        "output/top_grasp*.npy",
        "output/closed_loop_execution_log.json",
    ]
    missing_required = [path for path in required_for_copy if not _has_path(files, path)]
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "dry_run": dry_run,
        "archive_path": "" if archive_path is None else str(archive_path),
        "file_count": len(files),
        "total_size_bytes": _sum_size(files),
        "include_roots": INCLUDE_ROOTS,
        "excluded": excluded_examples,
        "required_for_copy": required_for_copy,
        "missing_required_for_copy": missing_required,
        "ok_for_copy_package": not missing_required,
        "files": [_relative(path) for path in files],
        "next_steps": [
            "Copy the archive to Ubuntu 20.04 and extract it.",
            "Run bash scripts/run_ubuntu_closed_loop.sh readiness.",
            "Run bash scripts/setup_ubuntu20_anygrasp.sh.",
            "Run bash scripts/run_ubuntu_closed_loop.sh preflight --check-license.",
        ],
    }


def create_archive(files: list[Path], archive_path: Path, top_level: str) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=f"{top_level}/{_relative(path)}", recursive=False)


def format_manifest(manifest: dict) -> str:
    lines = [
        "Ubuntu deploy package",
        f"dry_run: {manifest['dry_run']}",
        f"ok_for_copy_package: {manifest['ok_for_copy_package']}",
        f"file_count: {manifest['file_count']}",
        f"total_size_bytes: {manifest['total_size_bytes']}",
        f"archive_path: {manifest['archive_path'] or '(not written)'}",
    ]
    if manifest["missing_required_for_copy"]:
        lines.append("missing_required_for_copy:")
        lines.extend(f"- {path}" for path in manifest["missing_required_for_copy"])
    lines.append("excluded:")
    lines.extend(f"- {path}" for path in manifest["excluded"])
    lines.append("next_steps:")
    lines.extend(f"- {item}" for item in manifest["next_steps"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output/deploy")
    parser.add_argument("--archive-name", default="")
    parser.add_argument("--top-level", default="anygrasp")
    parser.add_argument("--apply", action="store_true", help="Actually write the .tar.gz archive.")
    parser.add_argument("--manifest", default="", help="Write manifest JSON to this path.")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    files = iter_package_files()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_name = args.archive_name or f"anygrasp_ubuntu20_deploy_{stamp}.tar.gz"
    archive_path = PROJECT_ROOT / args.output_dir / archive_name
    manifest = build_manifest(files, archive_path=archive_path if args.apply else None, dry_run=not args.apply)
    text = json.dumps(manifest, indent=2) if args.json else format_manifest(manifest)
    print(text)
    manifest_path = PROJECT_ROOT / args.manifest if args.manifest else None
    if manifest_path:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.apply:
        if not manifest["ok_for_copy_package"]:
            print("Refusing to create archive because required deploy files are missing.", file=sys.stderr)
            return 2
        create_archive(files, archive_path, args.top_level)
    return 0 if manifest["ok_for_copy_package"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
