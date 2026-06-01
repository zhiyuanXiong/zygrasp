"""Hand-eye calibration utility.

This is a cleaned-up extraction of the hand-eye part from:
    E:\\Grasp\\calibration\\calibration.py

Expected old-project dataset layout:
    dataset/
      camera_calibration_pose/0.npy, 1.npy, ...
      r.txt
      t.txt

The output is a 4x4 transform intended for grasp execution:
    T_base_camera.npy

For the old E:\\Grasp project, the default mode is hand-to-eye.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_id_list(text: str | None, pose_dir: Path) -> list[int]:
    """Parse id list. If not provided, infer ids from *.npy files."""
    if text:
        return [int(x.strip()) for x in text.split(",") if x.strip()]
    ids = []
    for path in pose_dir.glob("*.npy"):
        try:
            ids.append(int(path.stem))
        except ValueError:
            continue
    return sorted(ids)


def as_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def load_end_pose_to_base(id_list: list[int], pose_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load end-effector-to-base transforms from old project .npy poses."""
    rvecs = []
    tvecs = []
    for idx in id_list:
        T_end_to_base = np.load(pose_dir / f"{idx}.npy")
        R = T_end_to_base[:3, :3]
        t = T_end_to_base[:3, 3]
        rvec, _ = cv2.Rodrigues(R)
        rvecs.append(rvec.reshape(3))
        tvecs.append(t.reshape(3))
    return np.asarray(rvecs, dtype=float), np.asarray(tvecs, dtype=float)


def load_base_pose_to_end(id_list: list[int], pose_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load base-to-end transforms, matching old hand-to-eye default."""
    rvecs = []
    tvecs = []
    for idx in id_list:
        T_end_to_base = np.load(pose_dir / f"{idx}.npy")
        T_base_to_end = np.linalg.inv(T_end_to_base)
        R = T_base_to_end[:3, :3]
        t = T_base_to_end[:3, 3]
        rvec, _ = cv2.Rodrigues(R)
        rvecs.append(rvec.reshape(3))
        tvecs.append(t.reshape(3))
    return np.asarray(rvecs, dtype=float), np.asarray(tvecs, dtype=float)


def _read_vec3_txt(path: Path) -> np.ndarray:
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.replace(",", "\t").split()
            if len(parts) < 3:
                continue
            rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.asarray(rows, dtype=float)


def load_board_pose_to_camera(r_path: Path, t_path: Path, translation_scale: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """Load calibration-board pose in camera frame.

    Old project `t.txt` is in millimeters, so default translation_scale=0.001.
    `r.txt` is Rodrigues rotation vector in radians.
    """
    rvecs = _read_vec3_txt(r_path)
    tvecs = _read_vec3_txt(t_path) * translation_scale
    if len(rvecs) != len(tvecs):
        raise ValueError(f"r/t length mismatch: {len(rvecs)} vs {len(tvecs)}")
    return rvecs, tvecs


def calibrate_hand_eye(
    id_list: list[int],
    pose_dir: Path,
    r_path: Path,
    t_path: Path,
    mode: str = "hand-to-eye",
) -> np.ndarray:
    """Run OpenCV hand-eye calibration.

    mode:
        hand-to-eye: camera fixed outside robot, matches old project default.
        hand-in-eye: camera mounted on end effector.
    """
    if mode == "hand-in-eye":
        robot_rvecs, robot_tvecs = load_end_pose_to_base(id_list, pose_dir)
    elif mode == "hand-to-eye":
        robot_rvecs, robot_tvecs = load_base_pose_to_end(id_list, pose_dir)
    else:
        raise ValueError("mode must be hand-to-eye or hand-in-eye")

    board_rvecs, board_tvecs = load_board_pose_to_camera(r_path, t_path)

    if len(id_list) != len(board_rvecs):
        raise ValueError(f"id/board pose count mismatch: {len(id_list)} vs {len(board_rvecs)}")

    R, t = cv2.calibrateHandEye(robot_rvecs, robot_tvecs, board_rvecs, board_tvecs)
    return as_transform(R, t)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute hand-eye calibration from E:\\Grasp-style data.")
    parser.add_argument("--dataset", default=r"E:\Grasp\calibration\img\0512_1")
    parser.add_argument("--pose-dir", default="", help="Override camera_calibration_pose directory.")
    parser.add_argument("--r-path", default="", help="Override r.txt path.")
    parser.add_argument("--t-path", default="", help="Override t.txt path.")
    parser.add_argument("--ids", default="", help="Comma separated ids, default inferred from pose dir.")
    parser.add_argument("--mode", choices=["hand-to-eye", "hand-in-eye"], default="hand-to-eye")
    parser.add_argument("--output", default=r"D:\anygrasp\calibration\T_base_camera.npy")
    parser.add_argument("--also-txt", action="store_true", help="Also save a readable .txt copy.")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    pose_dir = Path(args.pose_dir) if args.pose_dir else dataset / "camera_calibration_pose"
    r_path = Path(args.r_path) if args.r_path else dataset / "r.txt"
    t_path = Path(args.t_path) if args.t_path else dataset / "t.txt"
    id_list = parse_id_list(args.ids, pose_dir)

    print(f"dataset: {dataset}")
    print(f"pose_dir: {pose_dir}")
    print(f"r_path: {r_path}")
    print(f"t_path: {t_path}")
    print(f"mode: {args.mode}")
    print(f"ids: {id_list}")

    T = calibrate_hand_eye(id_list, pose_dir, r_path, t_path, args.mode)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, T)
    if args.also_txt:
        np.savetxt(output.with_suffix(".txt"), T, fmt="%.10f")

    print("T_base_camera:")
    with np.printoptions(precision=8, suppress=True):
        print(T)
    print(f"saved: {output}")


if __name__ == "__main__":
    main()
