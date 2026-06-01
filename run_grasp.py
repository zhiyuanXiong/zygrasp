"""主目录抓取入口。

这个文件故意保持很薄，只把命令转交给真正的闭环主程序：
    grasp/run_closed_loop_grasp.py

主线默认行为：
    1. 使用 GraspNet 权重生成抓取候选。
    2. 使用 RealSense 现场采集 RGB-D。
    3. 必须打开 Open3D 可视化候选，让你输入 rank 后才继续。
    4. 输入输出默认一一对应：
       input/realsense_runs/rs_xxxxxx -> output/grasp_runs/rs_xxxxxx。

注意：
    默认仍然不自动执行真实机械臂。真实抓取必须额外传：
        --execute --confirm-real-hardware --confirm-calibration --confirm-tcp
    并提供真实的 --T-base-camera 和 --T-grasp-tcp。

这样做的好处是：
    1. 你可以在项目主目录运行 `python run_grasp.py ...`。
    2. 原来的 `grasp/`、`scripts/` 目录结构不用搬动，其他脚本和测试不会坏。
    3. 所有真实抓取逻辑仍然集中在 `grasp/run_closed_loop_grasp.py`。

常用示例：
    # 主线默认：RealSense + GraspNet + Open3D 可视化选择；不执行机械臂
    python run_grasp.py --dry-run

    # 运行后会生成类似下面的对应文件：
    # input/realsense_runs/rs_000000/color.png
    # input/realsense_runs/rs_000000/depth.png
    # input/realsense_runs/rs_000000/intrinsics.json
    # output/grasp_runs/rs_000000/top_grasps.npy
    # output/grasp_runs/rs_000000/top_grasps_metadata.json
    # output/grasp_runs/rs_000000/manifest.json

    # 真实抓取：可视化选择 rank 后再执行
    python run_grasp.py \
        --execute --confirm-real-hardware --confirm-calibration --confirm-tcp \
        --T-base-camera calibration/T_base_camera.npy \
        --T-grasp-tcp calibration/T_grasp_tcp.npy

如果你只是想看离线 RGB-D 的抓取位姿演示，不需要闭环/标定/机械臂/夹爪，
请运行 scripts/demo_rsr_grasp_open3d.py。
"""

from __future__ import annotations

import sys

from grasp.run_closed_loop_grasp import main as closed_loop_main


def _has_option(argv: list[str], option: str) -> bool:
    prefix = option + "="
    return any(item == option or item.startswith(prefix) for item in argv[1:])


def main_argv(argv: list[str]) -> list[str]:
    """给主入口补上主线默认参数，显式传入的参数优先。"""

    result = [argv[0]]
    if not _has_option(argv, "--provider"):
        result.extend(["--provider", "graspnet"])
    if not _has_option(argv, "--observation-source"):
        result.extend(["--observation-source", "realsense"])
    if not _has_option(argv, "--capture-dir"):
        result.extend(["--capture-dir", "input/realsense_runs"])
    if not _has_option(argv, "--output-dir"):
        result.extend(["--output-dir", "output/grasp_runs"])
    if "--no-visual-select-candidate" not in argv[1:] and not _has_option(argv, "--visual-select-candidate"):
        result.append("--visual-select-candidate")
    result.extend(item for item in argv[1:] if item != "--no-visual-select-candidate")
    return result


def main() -> None:
    original_argv = list(sys.argv)
    sys.argv = main_argv(original_argv)
    try:
        closed_loop_main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
