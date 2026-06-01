"""从 GraspNet 抓取位姿生成机械臂和夹爪动作计划。

这个脚本是整合入口，先 dry-run 打印动作，不直接抓。

典型真实流程：
    1. GraspNet 选出一个 T_camera_grasp 和 grasp_width_m。
    2. 读取手眼标定 T_base_camera。
    3. 读取夹爪 TCP 修正 T_grasp_tcp。
    4. 计算 T_base_tcp。
    5. 机械臂走 pre-grasp -> grasp。
    6. 夹爪按 GraspNet width 闭合。
    7. 抬升。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np

from inspire_gripper_driver import InspireSerialGripper
from aubo_driver import AuboConfig, AuboDriver
from robot_driver_stub import RobotDriverStub
from transforms import (
    compose_grasp_tcp,
    lift_pose,
    load_transform,
    make_pregrasp,
    print_matrix,
)


@dataclass
class GripperWidthMap:
    """把 GraspNet 的 width(m) 映射到夹爪 0-1000 命令。

    你需要按实际 EG2-4C 最大开口修改 width_max_m。
    """

    width_min_m: float = 0.0
    width_max_m: float = 0.08
    pos_closed: int = 0
    pos_open: int = 1000

    def to_position(self, width_m: float) -> int:
        width_m = max(self.width_min_m, min(self.width_max_m, width_m))
        alpha = (width_m - self.width_min_m) / (self.width_max_m - self.width_min_m)
        return round(self.pos_closed + alpha * (self.pos_open - self.pos_closed))


def example_camera_grasp() -> np.ndarray:
    """示例抓取位姿。

    真实使用时不要用这个。应该从 GraspNet pred_decode 后选 top grasp，
    把 rotation_matrix 和 translation 组成这个 4x4 矩阵。
    """
    T = np.eye(4, dtype=float)
    T[:3, 3] = [0.0, 0.0, 0.55]
    return T


def run_plan(args: argparse.Namespace) -> None:
    # 1. 读取 GraspNet 抓取位姿。--example 用单位旋转的假位姿，只用于看流程。
    T_camera_grasp = example_camera_grasp() if args.example else load_transform(args.grasp_pose, default_identity=False)

    # 2. 读取手眼和 TCP 修正。没有路径时用单位阵，方便 dry-run，但不能真实抓。
    T_base_camera = load_transform(args.T_base_camera)
    T_grasp_tcp = load_transform(args.T_grasp_tcp)

    # 3. 坐标转换：相机抓取位姿 -> 机器人 base 下 TCP 位姿。
    T_base_tcp = compose_grasp_tcp(T_camera_grasp, T_base_camera, T_grasp_tcp)
    T_pre = make_pregrasp(T_base_tcp, args.approach_offset_m)
    T_lift = lift_pose(T_base_tcp, args.lift_offset_m)

    print_matrix("T_camera_grasp", T_camera_grasp)
    print_matrix("T_base_tcp", T_base_tcp)
    print_matrix("T_pregrasp", T_pre)
    print_matrix("T_lift", T_lift)

    # 4. GraspNet width -> 夹爪位置命令。
    width_map = GripperWidthMap(width_max_m=args.gripper_max_width_m)
    gripper_target = width_map.to_position(args.grasp_width_m)
    print(f"grasp_width_m={args.grasp_width_m:.4f} -> gripper_target={gripper_target}")

    # 5. 初始化 robot/gripper。默认 dry-run。
    dry_run = not args.execute
    if args.robot == "aubo":
        robot = AuboDriver(
            config=AuboConfig(
                ip=args.aubo_ip,
                port=args.aubo_port,
                linear_speed_m_s=args.robot_linear_speed,
            ),
            dry_run=dry_run,
        )
    else:
        robot = RobotDriverStub(dry_run=dry_run)
    gripper = InspireSerialGripper(
        port=args.gripper_port,
        baudrate=args.gripper_baudrate,
        gripper_id=args.gripper_id,
        dry_run=dry_run,
    )

    # 6. 执行动作计划。真实抓取前请逐步打开，不要第一次就 --execute 全流程。
    robot.connect()
    robot.move_linear(T_pre, "pre-grasp")
    gripper.open(speed=args.gripper_speed)
    robot.move_linear(T_base_tcp, "grasp")
    gripper.move_to(gripper_target)
    robot.move_linear(T_lift, "lift")


def main() -> None:
    parser = argparse.ArgumentParser(description="GraspNet -> robot/gripper dry-run grasp planner.")
    parser.add_argument("--example", action="store_true", help="Use an example grasp pose instead of --grasp-pose.")
    parser.add_argument("--grasp-pose", default="", help="4x4 T_camera_grasp from GraspNet, .npy or txt.")
    parser.add_argument("--T-base-camera", default="", help="4x4 hand-eye matrix. Required for real grasping.")
    parser.add_argument("--T-grasp-tcp", default="", help="4x4 correction from GraspNet grasp frame to gripper TCP.")
    parser.add_argument("--grasp-width-m", type=float, default=0.04, help="Grasp width from GraspNet in meters.")
    parser.add_argument("--gripper-max-width-m", type=float, default=0.08, help="Max gripper opening in meters.")
    parser.add_argument("--approach-offset-m", type=float, default=0.10, help="Pre-grasp retreat distance.")
    parser.add_argument("--lift-offset-m", type=float, default=0.08, help="Post-grasp lift distance.")
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--gripper-baudrate", type=int, default=115200)
    parser.add_argument("--gripper-id", type=int, default=1)
    parser.add_argument("--gripper-speed", type=int, default=500)
    parser.add_argument("--robot", choices=["aubo", "stub"], default="aubo", help="Robot backend. Defaults to AUBO on Linux deployment.")
    parser.add_argument("--aubo-ip", default="192.168.1.199", help="AUBO controller IP configured for the mounted robot.")
    parser.add_argument("--aubo-port", type=int, default=8899, help="AUBO controller port configured for the mounted robot.")
    parser.add_argument("--robot-linear-speed", type=float, default=0.05, help="Linear speed for robot motion.")
    parser.add_argument("--execute", action="store_true", help="Execute hardware commands. Robot stub is not implemented yet.")
    args = parser.parse_args()

    run_plan(args)


if __name__ == "__main__":
    main()
