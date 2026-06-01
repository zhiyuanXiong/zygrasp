"""抓取坐标变换工具。

真实抓取最容易错的地方就是坐标系。这里把核心公式单独放出来：

    T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp

含义：
    T_camera_grasp: GraspNet 输出的抓取位姿，处在相机/点云坐标系下。
    T_base_camera: 手眼标定结果，把相机坐标变到机器人 base 坐标。
    T_grasp_tcp: 抓取坐标系到夹爪 TCP 坐标系的固定修正。
"""

from __future__ import annotations

import numpy as np


def load_transform(path: str | None, default_identity: bool = True) -> np.ndarray:
    """读取 4x4 变换矩阵。

    支持 .npy 或文本格式。没提供路径时默认返回单位阵，方便 dry-run。
    """
    if not path:
        if default_identity:
            return np.eye(4, dtype=float)
        raise ValueError("transform path is required")
    if path.lower().endswith(".npy"):
        mat = np.load(path)
    else:
        mat = np.loadtxt(path)
    mat = np.asarray(mat, dtype=float)
    if mat.shape != (4, 4):
        raise ValueError(f"{path} is not a 4x4 matrix, actual shape={mat.shape}")
    return mat


def make_pregrasp(T_base_tcp: np.ndarray, approach_offset_m: float = 0.10) -> np.ndarray:
    """生成预抓取位姿。

    这里约定 TCP 坐标系的 z 轴为 approach 方向。
    预抓取点 = 沿 TCP z 轴反方向退出 approach_offset_m。
    如果你的夹爪 TCP 方向不同，改这里。
    """
    T = T_base_tcp.copy()
    approach_axis_base = T_base_tcp[:3, 2]
    T[:3, 3] = T_base_tcp[:3, 3] - approach_offset_m * approach_axis_base
    return T


def lift_pose(T_base_tcp: np.ndarray, lift_offset_m: float = 0.08) -> np.ndarray:
    """生成抬升位姿。默认沿机器人 base 的 +Z 抬升。"""
    T = T_base_tcp.copy()
    T[2, 3] += lift_offset_m
    return T


def compose_grasp_tcp(
    T_camera_grasp: np.ndarray,
    T_base_camera: np.ndarray,
    T_grasp_tcp: np.ndarray,
) -> np.ndarray:
    """把 GraspNet 位姿转换为机器人 TCP 目标位姿。"""
    return T_base_camera @ T_camera_grasp @ T_grasp_tcp


def print_matrix(name: str, mat: np.ndarray) -> None:
    print(f"{name}:")
    with np.printoptions(precision=6, suppress=True):
        print(mat)
