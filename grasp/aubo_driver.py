"""AUBO mechanical arm driver wrapper.

中文导览：
    这个文件负责 AUBO 机械臂控制，是闭环抓取里的“手臂驱动层”。

    上层调用位置：
        run_closed_loop_grasp.py 会通过 build_robot_and_gripper() 创建 AuboDriver。
        只有传入 --execute 后 dry_run 才会变成 False，才会真正连接机械臂。

    主要功能：
        connect()        连接 AUBO 控制器。
        move_linear(T)   按 4x4 TCP 位姿做直线运动。
        move_pose(T)     按 4x4 TCP 位姿做普通笛卡尔运动。
        get_current_pose() 读取当前末端位姿。
        stop()           尝试调用 SDK 停止接口。

    最常调的参数：
        --aubo-ip:
            控制器 IP，默认 192.168.1.199。
        --aubo-port:
            控制器端口，默认 8899。
        --aubo-sdk-root:
            AUBO Python SDK/so 文件目录，默认 third_party/aubo。
        --speed-scale:
            上层速度比例，最终会乘到 base_linear_speed_m_s。
        config/robot.yaml:
            可以固定配置 IP、端口、SDK 路径和基础直线速度。

    注意：
        这个驱动假设上层传入的 T_base_tcp 已经完成手眼标定、TCP 修正和安全检查。
        不要绕过 run_closed_loop_grasp.py 直接给这里发未知位姿。

This wrapper is based on the AUBO Python wrapper used by the old project:
    - robot model/family: AUBO via pyauboi5 SDK
    - default controller IP: 192.168.1.199
    - default port: 8899

Safety:
    The class keeps dry-run as the default. It only imports/connects the
    real AUBO SDK when dry_run=False, which is enabled by --execute in
    run_closed_loop_grasp.py.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_AUBO_ROOT = Path("third_party/aubo")
DEFAULT_AUBO_IP = "192.168.1.199"
DEFAULT_AUBO_PORT = 8899


@dataclass
class AuboConfig:
    """AUBO 运行配置。

    linear_speed_m_s 是基础直线速度；闭环主程序里还会乘以 --speed-scale。
    """

    ip: str = DEFAULT_AUBO_IP
    port: int = DEFAULT_AUBO_PORT
    sdk_root: Path = DEFAULT_AUBO_ROOT
    linear_speed_m_s: float = 0.05


class AuboDriver:
    """AUBO 机械臂驱动。

    dry_run=True 时只打印将要执行的动作；dry_run=False 时才导入 SDK 并连接硬件。
    """

    def __init__(self, config: AuboConfig | None = None, dry_run: bool = True):
        self.config = config or AuboConfig()
        if not self.config.sdk_root.is_absolute():
            self.config.sdk_root = PROJECT_ROOT / self.config.sdk_root
        self.dry_run = dry_run
        self._aubo = None

    def _prepare_sdk_path(self) -> None:
        """把 AUBO SDK 目录加入 sys.path/LD_LIBRARY_PATH。"""
        root = self.config.sdk_root
        if not root.exists():
            raise FileNotFoundError(
                f"AUBO SDK root not found: {root}. Copy the AUBO Python SDK/wrapper to this path "
                "or pass --aubo-sdk-root."
            )
        dll_dir = root / "Dlls"
        candidates = [root, dll_dir, root / "lib", root / "linux_so", root / "python"]
        for path in candidates:
            if not path.exists():
                continue
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            os.environ["LD_LIBRARY_PATH"] = path_str + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
        if hasattr(os, "add_dll_directory") and dll_dir.exists():
            os.add_dll_directory(str(dll_dir))
        if platform.system().lower() == "linux":
            self._preload_linux_shared_libraries(root)

    def _preload_linux_shared_libraries(self, root: Path) -> None:
        candidates = [
            root / "liblog4cplus-1.2.so.5",
            root / "libprotobuf.so.9",
            root / "libpyauboi5.so",
        ]
        for lib in candidates:
            if lib.exists():
                try:
                    import ctypes

                    ctypes.CDLL(str(lib), mode=getattr(ctypes, "RTLD_GLOBAL", 0))
                except OSError as exc:
                    raise OSError(f"failed to preload AUBO library {lib}: {exc}") from exc

    def connect(self) -> None:
        """连接机械臂。

        优先使用 DirectAuboAdapter；如果失败，再尝试旧项目里的 Aubo.py wrapper。
        """
        if self.dry_run:
            print(f"[aubo dry-run] would connect to {self.config.ip}:{self.config.port}")
            return

        self._prepare_sdk_path()

        direct_error: Exception | None = None
        try:
            self._aubo = DirectAuboAdapter(self.config)
        except Exception as exc:
            direct_error = exc
        else:
            print(f"[aubo] connected using direct SDK adapter: {self.config.ip}:{self.config.port}")
            return

        try:
            # Import after shared-library path setup. Some deployments copy the
            # old wrapper as Aubo.py; newer deployments may only provide utils.py.
            from Aubo import Aubo
        except ImportError:
            raise RuntimeError(f"AUBO direct adapter failed: {direct_error}") from direct_error
        else:
            try:
                self._aubo = Aubo(ip=self.config.ip, port=self.config.port)
            except TypeError:
                self._aubo = Aubo()
            print(f"[aubo] connected using configured wrapper: {self.config.ip}:{self.config.port}")

    def move_linear(self, T_base_tcp: np.ndarray, label: str) -> None:
        """直线移动到目标 TCP 位姿。

        T_base_tcp 是机器人 base 坐标系下的 4x4 位姿矩阵，单位 m。
        """
        if self.dry_run:
            pos = T_base_tcp[:3, 3]
            print(f"[aubo dry-run] move_linear {label}: pos(m)={pos}, speed={self.config.linear_speed_m_s}")
            return
        if self._aubo is None:
            raise RuntimeError("AUBO is not connected. Call connect() first.")
        self._aubo.move_to_specified_pose_on_base_line(T_base_tcp)

    def move_pose(self, T_base_tcp: np.ndarray, label: str) -> None:
        if self.dry_run:
            pos = T_base_tcp[:3, 3]
            print(f"[aubo dry-run] move_pose {label}: pos(m)={pos}")
            return
        if self._aubo is None:
            raise RuntimeError("AUBO is not connected. Call connect() first.")
        self._aubo.move_to_specified_pose_on_base(T_base_tcp)

    def get_current_pose(self) -> np.ndarray | None:
        if self.dry_run:
            print("[aubo dry-run] get_current_pose")
            return None
        if self._aubo is None:
            raise RuntimeError("AUBO is not connected. Call connect() first.")
        return self._aubo.get_current_end_pose()

    def stop(self) -> None:
        if self.dry_run:
            print("[aubo dry-run] stop")
            return
        # The old wrapper does not expose a simple stop method here.
        target = getattr(self._aubo, "robot", self._aubo)
        for method_name in ("move_stop", "stop", "robot_shutdown"):
            method = getattr(target, method_name, None)
            if callable(method):
                method()
                print(f"[aubo] stop requested via {method_name}")
                return
        print("[aubo] stop requested; no SDK-specific stop method was found.")


class DirectAuboAdapter:
    """Minimal direct adapter for AUBO Python SDK deployments with utils.py.

    中文说明：
        这里把 4x4 位姿转换成 AUBO SDK 需要的 pos + rpy，再调用底层 SDK。
        如果现场 SDK 版本不一致，优先检查这里的 connect、move_to_target_in_line
        和 T2pose 的欧拉角约定。
    """

    def __init__(self, config: AuboConfig):
        from utils import Auboi5Robot, RobotErrorType, logger, logger_init

        self._Auboi5Robot = Auboi5Robot
        self._RobotErrorType = RobotErrorType
        self._logger = logger
        logger_init()
        Auboi5Robot.initialize()
        self.robot = Auboi5Robot()
        self.handle = self.robot.create_context()
        result = self.robot.connect(config.ip, config.port)
        self.robot.enable_robot_event()
        if result != RobotErrorType.RobotError_SUCC:
            raise RuntimeError(f"AUBO connect failed: {config.ip}:{config.port}, result={result}")
        if hasattr(self.robot, "set_end_max_line_velc"):
            self.robot.set_end_max_line_velc(config.linear_speed_m_s)

    def move_to_specified_pose_on_base(self, T: np.ndarray) -> None:
        pos, rpy = self.T2pose(T)
        self.robot.move_to_target_in_cartesian(pos, rpy)

    def move_to_specified_pose_on_base_line(self, T: np.ndarray) -> None:
        pos, rpy = self.T2pose(T)
        self.robot.move_to_target_in_line(pos, rpy)

    def get_current_end_pose(self) -> np.ndarray:
        current = self.robot.get_current_waypoint()
        current_rpy = self.robot.quaternion_to_rpy(current["ori"])
        R = self.Euler2Rotation(current_rpy)
        return np.concatenate(
            (
                np.concatenate((R, np.array(current["pos"], dtype=float).reshape((3, 1))), axis=1),
                np.array([[0.0, 0.0, 0.0, 1.0]], dtype=float),
            ),
            axis=0,
        )

    def Euler2Rotation(self, euler) -> np.ndarray:
        gamma, beta, alpha = euler
        import math as m

        return np.array(
            [
                [
                    m.cos(alpha) * m.cos(beta),
                    m.cos(alpha) * m.sin(beta) * m.sin(gamma) - m.sin(alpha) * m.cos(gamma),
                    m.cos(alpha) * m.sin(beta) * m.cos(gamma) + m.sin(alpha) * m.sin(gamma),
                ],
                [
                    m.sin(alpha) * m.cos(beta),
                    m.sin(alpha) * m.sin(beta) * m.sin(gamma) + m.cos(alpha) * m.cos(gamma),
                    m.sin(alpha) * m.sin(beta) * m.cos(gamma) - m.cos(alpha) * m.sin(gamma),
                ],
                [
                    -m.sin(beta),
                    m.cos(beta) * m.sin(gamma),
                    m.cos(beta) * m.cos(gamma),
                ],
            ],
            dtype=float,
        )

    def T2pose(self, T: np.ndarray):
        """把 4x4 位姿转成 SDK 使用的 (x,y,z) + (rx,ry,rz) 欧拉角。"""
        pos = T[:3, 3].flatten()
        R = T[:3, :3]
        beta_y = np.arctan2(-R[2][0], np.sqrt(np.square(R[0][0]) + np.square(R[1][0]))) * 180.0 / np.pi
        alpha_z = np.arctan2(R[1][0], R[0][0]) * 180.0 / np.pi
        gamma_x = np.arctan2(R[2][1], R[2][2]) * 180.0 / np.pi
        return (pos[0], pos[1], pos[2]), (gamma_x, beta_y, alpha_z)

    def __del__(self):
        try:
            robot = getattr(self, "robot", None)
            if robot is not None and getattr(robot, "connected", False):
                robot.disconnect()
        finally:
            Auboi5Robot = getattr(self, "_Auboi5Robot", None)
            if Auboi5Robot is not None:
                Auboi5Robot.uninitialize()
