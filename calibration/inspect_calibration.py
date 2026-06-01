"""Inspect an existing hand-eye calibration matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to a 4x4 .npy or txt transform.")
    args = parser.parse_args()

    path = Path(args.path)
    T = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {T.shape}")

    R = T[:3, :3]
    t = T[:3, 3]
    print(f"path: {path}")
    print("T:")
    with np.printoptions(precision=8, suppress=True):
        print(T)
    print(f"translation_m: {t}")
    print(f"det_R: {np.linalg.det(R):.8f}")
    print(f"orthogonality_error: {np.linalg.norm(R.T @ R - np.eye(3)):.8e}")


if __name__ == "__main__":
    main()
