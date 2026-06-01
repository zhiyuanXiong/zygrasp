"""机械臂控制接口骨架。

这个文件参考了 E:\\Grasp\\AUBO\\Aubo.py 的接口形状：
    - move_to_specified_pose_on_base(T)
    - move_to_specified_pose_on_base_line(T)
    - get_current_end_pose()

但这里默认不连接机械臂、不执行运动，只打印目标位姿。
后续你确定机器人型号、IP、SDK 可用后，再把 AUBO/ROKAE/UR/xArm 的真实调用接到这里。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class MotionConfig:
    linear_speed_m_s: float = 0.05
    joint_speed_rad_s: float = 0.3


class RobotDriverStub:
    def __init__(self, dry_run: bool = True, config: MotionConfig | None = None):
        self.dry_run = dry_run
        self.config = config or MotionConfig()

    def connect(self) -> None:
        if self.dry_run:
            print("[robot dry-run] robot is not connected.")
            return
        raise NotImplementedError("在这里接入真实机械臂 SDK。")

    def move_joint_safe(self, name: str = "home") -> None:
        """回安全点/初始点。真实接机器人后先实现这个。"""
        if self.dry_run:
            print(f"[robot dry-run] move_joint_safe: {name}")
            return
        raise NotImplementedError

    def move_linear(self, T_base_tcp: np.ndarray, label: str) -> None:
        """线性移动到 base 坐标系下的 TCP 位姿。"""
        if self.dry_run:
            pos = T_base_tcp[:3, 3]
            print(f"[robot dry-run] move_linear {label}: pos(m)={pos}, speed={self.config.linear_speed_m_s}")
            return
        raise NotImplementedError

    def stop(self) -> None:
        if self.dry_run:
            print("[robot dry-run] stop")
            return
        raise NotImplementedError
