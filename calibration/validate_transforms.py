"""Validate hand-eye and TCP transforms for grasp execution."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import validate_transform


def load_transform(path: str | Path, name: str) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{name} not found: {p}")
    mat = np.load(p) if p.suffix.lower() == ".npy" else np.loadtxt(p)
    return validate_transform(mat, name)


def describe_transform(name: str, T: np.ndarray) -> None:
    R = T[:3, :3]
    t = T[:3, 3]
    print(f"{name}:")
    with np.printoptions(precision=8, suppress=True):
        print(T)
    print(f"{name}.translation_m: {t}")
    print(f"{name}.det_R: {np.linalg.det(R):.8f}")
    print(f"{name}.orthogonality_error: {np.linalg.norm(R.T @ R - np.eye(3)):.8e}")
    norm = float(np.linalg.norm(t))
    if norm > 3.0:
        print(f"[warning] {name} translation norm is {norm:.3f} m; verify units and frame direction.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate grasp transform files and compose T_base_tcp.")
    parser.add_argument("--T-base-camera", required=True, help="4x4 camera-to-base transform.")
    parser.add_argument("--T-grasp-tcp", default="", help="4x4 grasp-to-TCP transform.")
    parser.add_argument("--T-camera-grasp", default="", help="Optional 4x4 grasp pose in camera frame.")
    parser.add_argument(
        "--allow-identity-tcp-dry-run",
        action="store_true",
        help="Use identity T_grasp_tcp only for dry-run validation when no true TCP calibration exists.",
    )
    args = parser.parse_args()

    T_base_camera = load_transform(args.T_base_camera, "T_base_camera")
    if args.T_grasp_tcp:
        T_grasp_tcp = load_transform(args.T_grasp_tcp, "T_grasp_tcp")
        tcp_note = "loaded from file"
    elif args.allow_identity_tcp_dry_run:
        T_grasp_tcp = np.eye(4, dtype=float)
        tcp_note = "identity_for_dry_run_only"
    else:
        raise ValueError(
            "T_grasp_tcp is required for real execution. "
            "For offline checks only, pass --allow-identity-tcp-dry-run."
        )

    describe_transform("T_base_camera", T_base_camera)
    print(f"T_grasp_tcp source: {tcp_note}")
    describe_transform("T_grasp_tcp", T_grasp_tcp)

    if args.T_camera_grasp:
        T_camera_grasp = load_transform(args.T_camera_grasp, "T_camera_grasp")
    else:
        T_camera_grasp = np.eye(4, dtype=float)
        print("T_camera_grasp source: identity example")
    describe_transform("T_camera_grasp", T_camera_grasp)

    T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp
    describe_transform("T_base_tcp", validate_transform(T_base_tcp, "T_base_tcp"))
    print("formula: T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp")
    print("warning: do not use old calibration matrices for real grasping before onsite verification.")


if __name__ == "__main__":
    main()
