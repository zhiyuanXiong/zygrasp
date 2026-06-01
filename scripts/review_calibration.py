"""Record an onsite review for hand-eye calibration and gripper TCP files."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import validate_transform


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _load_transform(path: Path, label: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)
    matrix = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path)
    return validate_transform(matrix, label)


def _transform_report(path: Path, label: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": label,
        "path": str(path),
        "exists": path.exists(),
        "ok": False,
    }
    try:
        matrix = _load_transform(path, label)
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result

    rotation = matrix[:3, :3]
    result.update(
        {
            "ok": True,
            "translation_m": matrix[:3, 3].astype(float).tolist(),
            "translation_norm_m": float(np.linalg.norm(matrix[:3, 3])),
            "rotation_det": float(np.linalg.det(rotation)),
            "orthogonality_error": float(np.linalg.norm(rotation.T @ rotation - np.eye(3))),
            "matrix": matrix.astype(float).tolist(),
        }
    )
    return result


def _composition_report(
    T_base_camera: dict[str, Any],
    T_camera_grasp: dict[str, Any],
    T_grasp_tcp: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "checked": False,
        "ok": False,
        "formula": "T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp",
    }
    if not (T_base_camera.get("ok") and T_camera_grasp.get("ok") and T_grasp_tcp.get("ok")):
        result["reason"] = "composition skipped because at least one transform is invalid"
        return result
    try:
        T_base_tcp = (
            np.asarray(T_base_camera["matrix"], dtype=float)
            @ np.asarray(T_camera_grasp["matrix"], dtype=float)
            @ np.asarray(T_grasp_tcp["matrix"], dtype=float)
        )
        T_base_tcp = validate_transform(T_base_tcp, "T_base_tcp")
    except Exception as exc:
        result["checked"] = True
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    result.update(
        {
            "checked": True,
            "ok": True,
            "translation_m": T_base_tcp[:3, 3].astype(float).tolist(),
            "matrix": T_base_tcp.astype(float).tolist(),
        }
    )
    return result


def build_review(args: argparse.Namespace) -> dict[str, Any]:
    approved = bool(args.approve)
    operator = args.operator.strip()
    note = args.note.strip()

    T_base_camera = _transform_report(_project_path(args.T_base_camera), "T_base_camera")
    T_grasp_tcp = _transform_report(_project_path(args.T_grasp_tcp), "T_grasp_tcp")
    if args.T_camera_grasp:
        T_camera_grasp = _transform_report(_project_path(args.T_camera_grasp), "T_camera_grasp")
        composition = _composition_report(T_base_camera, T_camera_grasp, T_grasp_tcp)
    else:
        T_camera_grasp = {
            "label": "T_camera_grasp",
            "path": "",
            "exists": False,
            "provided": False,
            "ok": True,
            "reason": "not provided; T_base_tcp composition not checked",
        }
        composition = {
            "checked": False,
            "ok": True,
            "formula": "T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp",
            "reason": "T_camera_grasp not provided",
        }

    validation_ok = bool(
        T_base_camera.get("ok")
        and T_grasp_tcp.get("ok")
        and T_camera_grasp.get("ok")
        and composition.get("ok")
    )
    if approved and not operator:
        raise ValueError("cannot approve calibration review without --operator")
    if approved and not note:
        raise ValueError("cannot approve calibration review without --note")
    if approved and not validation_ok:
        raise ValueError("cannot approve calibration review because transform validation failed")

    return {
        "schema_version": 1,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "no_hardware_motion": True,
        "approved": approved,
        "operator": operator,
        "note": note,
        "review_method": args.method,
        "T_base_camera": args.T_base_camera,
        "T_grasp_tcp": args.T_grasp_tcp,
        "T_camera_grasp": args.T_camera_grasp,
        "transform_validation": {
            "ok": validation_ok,
            "T_base_camera": T_base_camera,
            "T_grasp_tcp": T_grasp_tcp,
            "T_camera_grasp": T_camera_grasp,
            "T_base_tcp": composition,
        },
        "approval_statement": (
            "T_base_camera has been revalidated onsite and T_grasp_tcp matches the mounted gripper TCP convention."
            if approved
            else "Calibration/TCP review has not been approved."
        ),
        "next_action": (
            "Run pre-execute after candidate visual review and live hardware smoke reports pass."
            if approved and validation_ok
            else "Validate onsite frame directions, TCP, and transform files, then rerun with --approve."
        ),
    }


def format_review(review: dict[str, Any]) -> str:
    validation = review["transform_validation"]
    lines = [
        "Calibration/TCP review",
        f"approved: {review['approved']}",
        f"operator: {review['operator']}",
        f"method: {review['review_method']}",
        f"T_base_camera_ok: {validation['T_base_camera'].get('ok')}",
        f"T_grasp_tcp_ok: {validation['T_grasp_tcp'].get('ok')}",
        f"T_base_tcp_checked: {validation['T_base_tcp'].get('checked')}",
        f"validation_ok: {validation['ok']}",
        f"note: {review['note']}",
        f"next_action: {review['next_action']}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="calibration/T_grasp_tcp.npy")
    parser.add_argument("--T-camera-grasp", default="", help="Optional candidate grasp pose for T_base_tcp composition check.")
    parser.add_argument("--method", default="onsite_frame_review")
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--operator", default="")
    parser.add_argument("--note", default="")
    parser.add_argument("--output", default="output/calibration_review.json")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    review = build_review(args)
    output = _project_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(review, indent=2))
    else:
        print(format_review(review))
        print(f"review_json: {output}")
    return 0 if review["approved"] and review["transform_validation"]["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
