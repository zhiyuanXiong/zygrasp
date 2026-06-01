"""Prepare official AnyGrasp SDK demo resources.

This helper only arranges files for the official SDK demos. It does not run
AnyGrasp inference, call the license checker, or touch robot hardware. The
default mode is a dry-run plan; pass ``--apply`` to copy/extract files.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
from typing import Iterable, Sequence
import zipfile


DEFAULT_PLATFORM_TAG = "x86_64-linux-gnu"


@dataclass(frozen=True)
class PlanStep:
    action: str
    source: Path
    destination: Path
    description: str


@dataclass(frozen=True)
class PreparationPlan:
    sdk_root: Path
    python_tag: str
    include_tracking: bool
    steps: tuple[PlanStep, ...]
    missing_sources: tuple[Path, ...]


def python_tag_for_version(major: int, minor: int) -> str:
    """Return the CPython ABI tag used by the official AnyGrasp binaries."""
    if major != 3:
        raise ValueError(f"AnyGrasp SDK supports Python 3.x, got {major}.{minor}")
    if minor in {6, 7}:
        return f"{major}{minor}m"
    return f"{major}{minor}"


def current_python_tag() -> str:
    return python_tag_for_version(sys.version_info.major, sys.version_info.minor)


def expected_sdk_binary(module_name: str, python_tag: str, platform_tag: str = DEFAULT_PLATFORM_TAG) -> str:
    return f"{module_name}.cpython-{python_tag}-{platform_tag}.so"


def _resolved(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def build_plan(
    sdk_root: str | Path,
    license_zip: str | Path,
    detection_checkpoint: str | Path | None,
    tracking_checkpoint: str | Path | None,
    python_tag: str | None = None,
    include_tracking: bool = True,
    platform_tag: str = DEFAULT_PLATFORM_TAG,
) -> PreparationPlan:
    sdk = _resolved(sdk_root)
    tag = python_tag or current_python_tag()
    detection_dir = sdk / "grasp_detection"
    tracking_dir = sdk / "grasp_tracking"
    license_registration = sdk / "license_registration"

    gsnet_name = expected_sdk_binary("gsnet", tag, platform_tag)
    lib_cxx_name = expected_sdk_binary("lib_cxx", tag, platform_tag)
    tracker_name = expected_sdk_binary("tracker", tag, platform_tag)

    steps: list[PlanStep] = [
        PlanStep(
            "copy_file",
            detection_dir / "gsnet_versions" / gsnet_name,
            detection_dir / "gsnet.so",
            "detection SDK binary",
        ),
        PlanStep(
            "copy_file",
            license_registration / "lib_cxx_versions" / lib_cxx_name,
            detection_dir / "lib_cxx.so",
            "detection license runtime binary",
        ),
        PlanStep(
            "extract_license",
            _resolved(license_zip),
            detection_dir / "license",
            "detection license folder",
        ),
    ]
    if detection_checkpoint is not None:
        steps.append(
            PlanStep(
                "copy_file",
                _resolved(detection_checkpoint),
                detection_dir / "log" / "checkpoint_detection.tar",
                "detection checkpoint",
            )
        )

    if include_tracking:
        steps.extend(
            [
                PlanStep(
                    "copy_file",
                    tracking_dir / "tracker_versions" / tracker_name,
                    tracking_dir / "tracker.so",
                    "tracking SDK binary",
                ),
                PlanStep(
                    "copy_file",
                    license_registration / "lib_cxx_versions" / lib_cxx_name,
                    tracking_dir / "lib_cxx.so",
                    "tracking license runtime binary",
                ),
                PlanStep(
                    "extract_license",
                    _resolved(license_zip),
                    tracking_dir / "license",
                    "tracking license folder",
                ),
            ]
        )
        if tracking_checkpoint is not None:
            steps.append(
                PlanStep(
                    "copy_file",
                    _resolved(tracking_checkpoint),
                    tracking_dir / "log" / "checkpoint_tracking.tar",
                    "tracking checkpoint",
                )
            )

    missing: list[Path] = []
    for step in steps:
        if not step.source.exists() and step.source not in missing:
            missing.append(step.source)

    return PreparationPlan(
        sdk_root=sdk,
        python_tag=tag,
        include_tracking=include_tracking,
        steps=tuple(steps),
        missing_sources=tuple(missing),
    )


def _safe_license_members(zip_path: Path) -> list[tuple[zipfile.ZipInfo, Path]]:
    with zipfile.ZipFile(zip_path) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        normalized = [PurePosixPath(info.filename.replace("\\", "/")) for info in infos]
        for member in normalized:
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Unsafe license archive member: {member}")

        stripped: list[Path] = []
        if normalized:
            first_parts = normalized[0].parts
            common_root = first_parts[0] if len(first_parts) > 1 else None
            strip_root = bool(common_root and all(len(path.parts) > 1 and path.parts[0] == common_root for path in normalized))
        else:
            strip_root = False

        for member in normalized:
            parts = member.parts[1:] if strip_root else member.parts
            if not parts:
                continue
            stripped.append(Path(*parts))
        return list(zip(infos, stripped))


def _extract_license_zip(zip_path: Path, destination: Path, overwrite: bool) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    dest_root = destination.resolve()
    members = _safe_license_members(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        for info, relative_path in members:
            target = (destination / relative_path).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise ValueError(f"Unsafe license extraction target: {target}") from exc
            if target.exists() and not overwrite:
                raise FileExistsError(f"Refusing to overwrite {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)


def apply_plan(plan: PreparationPlan, overwrite: bool = True) -> None:
    if plan.missing_sources:
        missing = "\n".join(f"- {path}" for path in plan.missing_sources)
        raise FileNotFoundError(f"Missing required AnyGrasp SDK resources:\n{missing}")

    for step in plan.steps:
        if step.action == "copy_file":
            if step.destination.exists() and not overwrite:
                raise FileExistsError(f"Refusing to overwrite {step.destination}")
            step.destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(step.source, step.destination)
        elif step.action == "extract_license":
            _extract_license_zip(step.source, step.destination, overwrite=overwrite)
        else:
            raise ValueError(f"Unknown plan action: {step.action}")


def demo_commands(plan: PreparationPlan) -> list[str]:
    detection_dir = plan.sdk_root / "grasp_detection"
    commands = [
        f"cd {detection_dir}",
        "../license_registration/license_checker -c license/licenseCfg.json",
        "python demo.py --checkpoint_path log/checkpoint_detection.tar --top_down_grasp",
    ]
    if plan.include_tracking:
        tracking_dir = plan.sdk_root / "grasp_tracking"
        commands.extend(
            [
                f"cd {tracking_dir}",
                "../license_registration/license_checker -c license/licenseCfg.json",
                "python demo.py --checkpoint_path log/checkpoint_tracking.tar",
            ]
        )
    return commands


def plan_to_dict(plan: PreparationPlan) -> dict[str, object]:
    return {
        "sdk_root": str(plan.sdk_root),
        "python_tag": plan.python_tag,
        "include_tracking": plan.include_tracking,
        "missing_sources": [str(path) for path in plan.missing_sources],
        "steps": [
            {
                "action": step.action,
                "source": str(step.source),
                "destination": str(step.destination),
                "description": step.description,
            }
            for step in plan.steps
        ],
        "linux_demo_commands_after_apply": demo_commands(plan),
    }


def format_plan(plan: PreparationPlan) -> str:
    lines = [
        "AnyGrasp SDK demo preparation plan",
        f"sdk_root: {plan.sdk_root}",
        f"python_tag: {plan.python_tag}",
        f"include_tracking: {plan.include_tracking}",
        "steps:",
    ]
    for step in plan.steps:
        lines.append(f"- {step.description}: {step.action} {step.source} -> {step.destination}")
    if plan.missing_sources:
        lines.append("missing sources:")
        for path in plan.missing_sources:
            lines.append(f"- {path}")
    else:
        lines.append("missing sources: none")
    lines.append("Linux commands to run after --apply:")
    for command in demo_commands(plan):
        lines.append(f"- {command}")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--sdk-root", type=Path, default=None)
    parser.add_argument("--license-zip", type=Path, default=None)
    parser.add_argument("--detection-checkpoint", type=Path, default=None)
    parser.add_argument("--tracking-checkpoint", type=Path, default=None)
    parser.add_argument("--python-tag", default=None, help="Official binary tag, for example 310, 311, or 36m.")
    parser.add_argument("--platform-tag", default=DEFAULT_PLATFORM_TAG)
    parser.add_argument("--detection-only", action="store_true", help="Skip tracking demo preparation.")
    parser.add_argument("--no-detection-checkpoint", action="store_true")
    parser.add_argument("--no-tracking-checkpoint", action="store_true")
    parser.add_argument("--apply", action="store_true", help="Copy/extract files. Omit for dry-run.")
    parser.add_argument("--no-overwrite", action="store_true", help="Fail if a destination file already exists.")
    parser.add_argument("--json", action="store_true", help="Print the plan as JSON.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = args.project_root.resolve()
    sdk_root = args.sdk_root or project_root / "third_party" / "anygrasp_sdk"
    license_zip = args.license_zip or project_root / "lisence" / "license_ZhiyuanXiong.zip"
    detection_checkpoint = None if args.no_detection_checkpoint else args.detection_checkpoint or project_root / "lisence" / "checkpoint_detection.tar"
    tracking_checkpoint = None if args.no_tracking_checkpoint else args.tracking_checkpoint or project_root / "lisence" / "checkpoint_tracking.tar"

    plan = build_plan(
        sdk_root=sdk_root,
        license_zip=license_zip,
        detection_checkpoint=detection_checkpoint,
        tracking_checkpoint=tracking_checkpoint,
        python_tag=args.python_tag,
        include_tracking=not args.detection_only,
        platform_tag=args.platform_tag,
    )

    if args.json:
        print(json.dumps(plan_to_dict(plan), indent=2))
    else:
        print(format_plan(plan))
        if not args.apply:
            print("\nDry-run only. Re-run with --apply to copy/extract files.")

    if args.apply:
        apply_plan(plan, overwrite=not args.no_overwrite)
        print("Applied AnyGrasp SDK demo preparation plan.")
    elif plan.missing_sources:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
