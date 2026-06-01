"""RealSense RGB-D capture utilities for AnyGrasp/GraspNet.

中文导览：
    这个文件负责 RealSense 相机采集，是闭环抓取的“眼睛”。

    在闭环主程序里：
        run_closed_loop_grasp.py --observation-source realsense
        会创建 RealSenseCamera，采一帧 color/depth/intrinsics 保存到
        input/realsense_runs/rs_xxxxxx。

    单独测试相机：
        python grasp/realsense_capture.py --once
        python grasp/realsense_capture.py --save-point-cloud

    保存结果：
        color_000000.png / depth_000000.png 是旧的单目录保存格式。
        主流程默认使用新的一帧一目录格式：
            input/realsense_runs/rs_000000/color.png
            input/realsense_runs/rs_000000/depth.png
            input/realsense_runs/rs_000000/depth_vis.png
            input/realsense_runs/rs_000000/intrinsics.json
            input/realsense_runs/rs_000000/manifest.json

    最常调的参数：
        --color-width / --color-height:
            彩色图分辨率，默认 1280x720。
        --depth-width / --depth-height:
            深度图分辨率，默认 640x480。
        --fps:
            帧率，默认 15。现场 USB 带宽不稳时可以降分辨率或帧率。
        --no-align:
            默认把 depth 对齐到 color。AnyGrasp 通常建议保持对齐。

This is a cleaned-up version of the RealSense logic found in
E:\\Grasp\\calibration\\realsense.py.  It keeps the useful behavior:
aligned depth-to-color frames, raw depth saving, camera intrinsics export,
and optional point-cloud export.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _import_realsense():
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise ImportError(
            "pyrealsense2 is not installed. Install Intel RealSense SDK/runtime "
            "and run: python -m pip install pyrealsense2"
        ) from exc
    return rs


class RealSenseCamera:
    """RealSense 相机封装。

    start() 打开数据流，get_frames() 取一帧 BGR + depth_u16，intrinsics()
    返回 AnyGrasp 点云转换需要的 fx/fy/cx/cy/depth_scale。
    """

    def __init__(
        self,
        color_width: int = 1280,
        color_height: int = 720,
        depth_width: int = 640,
        depth_height: int = 480,
        fps: int = 15,
        align_to_color: bool = True,
    ):
        self.rs = _import_realsense()
        self.color_width = color_width
        self.color_height = color_height
        self.depth_width = depth_width
        self.depth_height = depth_height
        self.fps = fps
        self.align_to_color = align_to_color
        self.pipeline = self.rs.pipeline()
        self.config = self.rs.config()
        self.align = self.rs.align(self.rs.stream.color) if align_to_color else None
        self.profile = None

    def start(self) -> None:
        """启动 color/depth 流，并等待自动曝光稳定。"""
        self.config.enable_stream(
            self.rs.stream.depth,
            self.depth_width,
            self.depth_height,
            self.rs.format.z16,
            self.fps,
        )
        self.config.enable_stream(
            self.rs.stream.color,
            self.color_width,
            self.color_height,
            self.rs.format.bgr8,
            self.fps,
        )
        self.profile = self.pipeline.start(self.config)

        # Let auto-exposure settle for a few frames.
        for _ in range(15):
            self.pipeline.wait_for_frames()

    def stop(self) -> None:
        self.pipeline.stop()

    def get_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """读取一帧对齐后的 color/depth。

        color_bgr 是 OpenCV BGR 格式；depth_u16 是 RealSense 原始深度。
        转米时使用 intrinsics()["depth_scale"]。
        """
        frames = self.pipeline.wait_for_frames()
        if self.align is not None:
            frames = self.align.process(frames)

        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise RuntimeError("Failed to read RealSense color/depth frames.")

        color_bgr = np.asanyarray(color_frame.get_data())
        depth_u16 = np.asanyarray(depth_frame.get_data())
        return color_bgr, depth_u16

    def intrinsics(self) -> dict[str, Any]:
        """导出相机内参。

        后续 rgbd_utils.py 会用这些参数把深度图反投影成点云。
        """
        if self.profile is None:
            raise RuntimeError("Camera is not started.")

        color_stream = self.profile.get_stream(self.rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        depth_sensor = self.profile.get_device().first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())

        return {
            "width": int(intr.width),
            "height": int(intr.height),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "cx": float(intr.ppx),
            "cy": float(intr.ppy),
            "coeffs": [float(x) for x in intr.coeffs],
            "depth_scale": depth_scale,
            "cam_K": [
                float(intr.fx),
                0.0,
                float(intr.ppx),
                0.0,
                float(intr.fy),
                float(intr.ppy),
                0.0,
                0.0,
                1.0,
            ],
        }


def colorize_depth(depth_u16: np.ndarray) -> np.ndarray:
    return cv2.applyColorMap(cv2.convertScaleAbs(depth_u16, alpha=0.03), cv2.COLORMAP_JET)


def depth_to_points(depth_u16: np.ndarray, intrinsics: dict[str, Any]) -> np.ndarray:
    depth_m = depth_u16.astype(np.float32) * float(intrinsics["depth_scale"])
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth_m
    x = (u - float(intrinsics["cx"])) * z / float(intrinsics["fx"])
    y = (v - float(intrinsics["cy"])) * z / float(intrinsics["fy"])
    points = np.stack((x, y, z), axis=-1)
    return points.reshape(-1, 3)


def save_capture(
    out_dir: Path,
    index: int,
    color_bgr: np.ndarray,
    depth_u16: np.ndarray,
    intrinsics: dict[str, Any],
    save_point_cloud: bool = False,
) -> None:
    """保存一帧 RealSense 数据到磁盘。

    闭环主程序保存文件后，再把路径传给 AnyGraspProvider。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(color_rgb).save(out_dir / f"color_{index:06d}.png")
    cv2.imwrite(str(out_dir / f"depth_{index:06d}.png"), depth_u16)

    with (out_dir / f"intrinsics_{index:06d}.json").open("w", encoding="utf-8") as f:
        json.dump(intrinsics, f, indent=2)

    if save_point_cloud:
        points = depth_to_points(depth_u16, intrinsics)
        valid = points[:, 2] > 0
        np.save(out_dir / f"points_{index:06d}.npy", points[valid])


def run_folder_name(index: int) -> str:
    return f"rs_{int(index):06d}"


def save_capture_run_folder(
    out_root: Path,
    index: int,
    color_bgr: np.ndarray,
    depth_u16: np.ndarray,
    intrinsics: dict[str, Any],
    save_point_cloud: bool = False,
) -> Path:
    """保存一帧到 input/realsense_runs/rs_xxxxxx 这种一帧一目录格式。"""

    run_dir = out_root / run_folder_name(index)
    run_dir.mkdir(parents=True, exist_ok=True)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(color_rgb).save(run_dir / "color.png")
    cv2.imwrite(str(run_dir / "depth.png"), depth_u16)
    Image.fromarray(colorize_depth(depth_u16)).save(run_dir / "depth_vis.png")

    with (run_dir / "intrinsics.json").open("w", encoding="utf-8") as f:
        json.dump(intrinsics, f, indent=2)

    manifest = {
        "schema_version": 1,
        "run_id": run_folder_name(index),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "files": {
            "color": "color.png",
            "depth": "depth.png",
            "depth_vis": "depth_vis.png",
            "intrinsics": "intrinsics.json",
        },
        "intrinsics": intrinsics,
    }
    if save_point_cloud:
        points = depth_to_points(depth_u16, intrinsics)
        valid = points[:, 2] > 0
        np.save(run_dir / "points.npy", points[valid])
        manifest["files"]["points"] = "points.npy"
    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return run_dir


def run_viewer(args: argparse.Namespace) -> None:
    camera = RealSenseCamera(
        color_width=args.color_width,
        color_height=args.color_height,
        depth_width=args.depth_width,
        depth_height=args.depth_height,
        fps=args.fps,
        align_to_color=not args.no_align,
    )
    camera.start()
    index = args.start_index
    try:
        intr = camera.intrinsics()
        print("RealSense intrinsics:")
        print(json.dumps(intr, indent=2))

        if args.once:
            color_bgr, depth_u16 = camera.get_frames()
            save_capture(Path(args.out_dir), index, color_bgr, depth_u16, intr, args.save_point_cloud)
            print(f"saved capture {index:06d} to {args.out_dir}")
            return

        while True:
            color_bgr, depth_u16 = camera.get_frames()
            depth_vis = colorize_depth(depth_u16)
            cv2.imshow("RealSense Color", color_bgr)
            cv2.imshow("RealSense Depth", depth_vis)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == ord(" "):
                save_capture(Path(args.out_dir), index, color_bgr, depth_u16, intr, args.save_point_cloud)
                print(f"saved capture {index:06d} to {args.out_dir}")
                index += 1
    finally:
        camera.stop()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture aligned RGB-D frames from Intel RealSense.")
    # 这些参数只控制相机采集；抓取算法的裁剪范围在 AnyGrasp 的
    # --anygrasp-workspace-limits 中调。
    parser.add_argument("--out-dir", default="input/realsense_runs", help="Directory for saved captures.")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--color-width", type=int, default=1280)
    parser.add_argument("--color-height", type=int, default=720)
    parser.add_argument("--depth-width", type=int, default=640)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--no-align", action="store_true", help="Disable depth-to-color alignment.")
    parser.add_argument("--once", action="store_true", help="Capture one frame and exit.")
    parser.add_argument("--save-point-cloud", action="store_true", help="Also save valid XYZ points as .npy.")
    args = parser.parse_args()
    run_viewer(args)


if __name__ == "__main__":
    main()
