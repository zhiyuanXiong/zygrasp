"""Generate a T_grasp_tcp candidate from the old E:/Grasp TCP convention.

The old E:/Grasp code did not store a standalone ``T_grasp_tcp.npy``. It folded
the gripper/tool offset into the pick pose:

    T_move_pick = T_obj_base @ inv(T_grasp_B)

This helper exports that integrated offset as the explicit transform used by
the new closed-loop pipeline:

    T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp

The generated matrix is still a calibration asset that must be checked onsite
before real robot execution, because AnyGrasp's grasp frame is not guaranteed
to be identical to the old object-frame pose used by E:/Grasp.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import validate_transform


@dataclass(frozen=True)
class LegacyTcpProfile:
    name: str
    tool_length_m: float
    x_offset_m: float = 0.0009
    y_offset_m: float = 0.0029
    d_up_m: float = -0.10
    source_files: tuple[str, ...] = ()
    note: str = ""


PROFILES: dict[str, LegacyTcpProfile] = {
    "grasp_0512_1": LegacyTcpProfile(
        name="grasp_0512_1",
        tool_length_m=0.175,
        source_files=(
            "E:/Grasp/demo_test_AUBO_grasp.py:1456-1499",
            "E:/Grasp/demo_test_AUBO_grasp.py:1609",
        ),
        note="Pick-only script with EG2-4C control; tracking_data_name=0512_1.",
    ),
    "auto_pose_default": LegacyTcpProfile(
        name="auto_pose_default",
        tool_length_m=0.17,
        source_files=(
            "E:/Grasp/auto_pose/grasp/shiyan.py:827-871",
            "E:/Grasp/auto_pose/grasp/shissyan.py:827-871",
        ),
        note="Auto-pose scripts default tool_length.",
    ),
}


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def make_legacy_grasp_B(
    *,
    tool_length_m: float,
    x_offset_m: float = 0.0009,
    y_offset_m: float = 0.0029,
) -> np.ndarray:
    """Return the old E:/Grasp T_grasp_B matrix."""
    T = np.eye(4, dtype=float)
    T[:3, 3] = [float(x_offset_m), float(y_offset_m), float(tool_length_m)]
    return validate_transform(T, "T_grasp_B")


def make_legacy_grasp_tcp(
    *,
    tool_length_m: float,
    x_offset_m: float = 0.0009,
    y_offset_m: float = 0.0029,
) -> np.ndarray:
    """Return ``inv(T_grasp_B)`` as an explicit T_grasp_tcp candidate."""
    T_grasp_B = make_legacy_grasp_B(
        tool_length_m=tool_length_m,
        x_offset_m=x_offset_m,
        y_offset_m=y_offset_m,
    )
    return validate_transform(np.linalg.inv(T_grasp_B), "T_grasp_tcp")


def _metadata_path_for(output: Path) -> Path:
    return output.with_suffix(".json")


def _txt_path_for(output: Path) -> Path:
    return output.with_suffix(".txt")


def _jsonable_matrix(T: np.ndarray) -> list[list[float]]:
    return np.asarray(T, dtype=float).tolist()


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def write_legacy_tcp(
    *,
    output: str | Path,
    profile: LegacyTcpProfile,
    tool_length_m: float | None = None,
    x_offset_m: float | None = None,
    y_offset_m: float | None = None,
    metadata_output: str | Path | None = None,
    txt_output: str | Path | None = None,
) -> dict[str, Any]:
    """Write a legacy-derived T_grasp_tcp candidate and metadata."""
    output_path = resolve_project_path(output)
    metadata_path = resolve_project_path(metadata_output) if metadata_output else _metadata_path_for(output_path)
    txt_path = resolve_project_path(txt_output) if txt_output else _txt_path_for(output_path)

    x_m = profile.x_offset_m if x_offset_m is None else float(x_offset_m)
    y_m = profile.y_offset_m if y_offset_m is None else float(y_offset_m)
    length_m = profile.tool_length_m if tool_length_m is None else float(tool_length_m)

    T_grasp_B = make_legacy_grasp_B(tool_length_m=length_m, x_offset_m=x_m, y_offset_m=y_m)
    T_grasp_tcp = make_legacy_grasp_tcp(tool_length_m=length_m, x_offset_m=x_m, y_offset_m=y_m)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, T_grasp_tcp)
    np.savetxt(txt_path, T_grasp_tcp, fmt="%.10f")

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile.name,
        "source_files": list(profile.source_files),
        "source_note": profile.note,
        "unit_length": "m",
        "legacy_formula": "T_move_pick = T_obj_base @ inv(T_grasp_B)",
        "closed_loop_formula": "T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp",
        "derivation": "T_grasp_tcp = inv(T_grasp_B)",
        "parameters": {
            "x_offset_m": x_m,
            "y_offset_m": y_m,
            "tool_length_m": length_m,
            "d_up_m": profile.d_up_m,
        },
        "T_grasp_B": _jsonable_matrix(T_grasp_B),
        "T_grasp_tcp": _jsonable_matrix(T_grasp_tcp),
        "output": _display_path(output_path),
        "text_output": _display_path(txt_path),
        "metadata_output": _display_path(metadata_path),
        "limitations": [
            "Derived from the old integrated E:/Grasp object-frame TCP offset.",
            "Verify the AnyGrasp grasp frame convention against the mounted EG2-4C before real execution.",
            "Do not treat this as a fresh physical TCP measurement until onsite checks pass.",
        ],
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="grasp_0512_1")
    parser.add_argument("--tool-length-m", type=float, default=None, help="Override profile tool length.")
    parser.add_argument("--x-offset-m", type=float, default=None, help="Override profile x offset.")
    parser.add_argument("--y-offset-m", type=float, default=None, help="Override profile y offset.")
    parser.add_argument("--output", default="calibration/T_grasp_tcp_legacy_0512_1.npy")
    parser.add_argument("--metadata-output", default="")
    parser.add_argument("--txt-output", default="")
    parser.add_argument("--json", action="store_true", help="Print metadata as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    profile = PROFILES[args.profile]
    metadata = write_legacy_tcp(
        output=args.output,
        profile=profile,
        tool_length_m=args.tool_length_m,
        x_offset_m=args.x_offset_m,
        y_offset_m=args.y_offset_m,
        metadata_output=args.metadata_output or None,
        txt_output=args.txt_output or None,
    )
    if args.json:
        print(json.dumps(metadata, indent=2))
    else:
        print(f"wrote T_grasp_tcp: {metadata['output']}")
        print(f"wrote text copy: {metadata['text_output']}")
        print(f"wrote metadata: {metadata['metadata_output']}")
        print("derived_from: T_grasp_tcp = inv(T_grasp_B)")
        print("warning: verify this legacy-derived TCP onsite before real robot execution.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
