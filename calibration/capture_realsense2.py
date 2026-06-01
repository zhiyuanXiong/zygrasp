"""RealSense calibration capture for AnyGrasp.

This script brings the useful RealSense workflow from Any6D's
`archive/entrypoints/capture_realsense2.py` into this project, then adapts it
for hand-eye calibration and grasp point-cloud capture.

Default output layout:

calibration/realsense_dataset/
  camera_calibration_images/
    left/00.png              aligned color image
    right/depth_00.png       aligned raw uint16 depth image
  camera_calibration_pose/
    0.npy                    optional AUBO TCP pose in robot base frame
  point_clouds/
    points_00.npy            valid XYZ points in camera frame, meters
    points_00.ply            optional Open3D point cloud
  intrinsics.json
  cam_K.txt

Default mode does not touch the robot. Add `--save-robot-pose --execute` only
after the AUBO connection has been verified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from aubo_driver import AuboConfig, AuboDriver  # noqa: E402


def import_realsense():
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise ImportError(
            "pyrealsense2 is required for RealSense capture. It is the RealSense Python SDK."
        ) from exc
    return rs


class RealSenseCapture:
    """Aligned RealSense color/depth capture with Any6D-style filters."""

    def __init__(
        self,
        color_width: int = 1280,
        color_height: int = 720,
        depth_width: int = 640,
        depth_height: int = 480,
        fps: int = 15,
        use_filters: bool = True,
    ):
        self.rs = import_realsense()
        self.color_width = color_width
        self.color_height = color_height
        self.depth_width = depth_width
        self.depth_height = depth_height
        self.fps = fps
        self.use_filters = use_filters

        self.pipeline = self.rs.pipeline()
        self.config = self.rs.config()
        self.config.enable_stream(self.rs.stream.depth, depth_width, depth_height, self.rs.format.z16, fps)
        self.config.enable_stream(self.rs.stream.color, color_width, color_height, self.rs.format.bgr8, fps)
        self.align = self.rs.align(self.rs.stream.color)

        self.spatial = self.rs.spatial_filter()
        self.temporal = self.rs.temporal_filter()
        self.hole_filling = self.rs.hole_filling_filter()

        self.profile = None
        self.intrinsics = None
        self.depth_scale = 1.0

    def start(self) -> None:
        self.profile = self.pipeline.start(self.config)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = self.profile.get_stream(self.rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

        print("Warming RealSense frames...")
        for _ in range(30):
            self.pipeline.wait_for_frames()

    def stop(self) -> None:
        self.pipeline.stop()

    def get_frames(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        frames = self.pipeline.wait_for_frames()
        aligned = self.align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to read RealSense color/depth frames.")

        if self.use_filters:
            depth_frame = self.spatial.process(depth_frame)
            depth_frame = self.temporal.process(depth_frame)
            depth_frame = self.hole_filling.process(depth_frame)

        color_bgr = np.asanyarray(color_frame.get_data())
        depth_u16 = np.asanyarray(depth_frame.get_data())
        depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_u16, alpha=0.03), cv2.COLORMAP_JET)
        return color_bgr, depth_u16, depth_vis

    def intrinsics_dict(self) -> dict[str, Any]:
        if self.intrinsics is None:
            raise RuntimeError("RealSense is not started.")
        intr = self.intrinsics
        return {
            "width": int(intr.width),
            "height": int(intr.height),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "cx": float(intr.ppx),
            "cy": float(intr.ppy),
            "coeffs": [float(x) for x in intr.coeffs],
            "depth_scale": float(self.depth_scale),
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


def next_index(dataset_dir: Path, start_index: int | None) -> int:
    if start_index is not None:
        return start_index
    color_dir = dataset_dir / "camera_calibration_images" / "left"
    indices = []
    for path in color_dir.glob("*.png"):
        try:
            indices.append(int(path.stem))
        except ValueError:
            pass
    return max(indices, default=-1) + 1


def depth_to_points(depth_u16: np.ndarray, intr: dict[str, Any]) -> np.ndarray:
    depth_m = depth_u16.astype(np.float32) * float(intr["depth_scale"])
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth_m
    x = (u - float(intr["cx"])) * z / float(intr["fx"])
    y = (v - float(intr["cy"])) * z / float(intr["fy"])
    points = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    return points[points[:, 2] > 0]


def save_ply(path: Path, points: np.ndarray, color_bgr: np.ndarray | None = None, depth_u16: np.ndarray | None = None) -> None:
    try:
        import open3d as o3d
    except ImportError:
        print("[warning] open3d is not installed; skipped PLY export.")
        return

    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points.astype(np.float64))

    if color_bgr is not None and depth_u16 is not None:
        colors = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).reshape(-1, 3).astype(np.float32) / 255.0
        valid = depth_u16.reshape(-1) > 0
        pc.colors = o3d.utility.Vector3dVector(colors[valid].astype(np.float64))

    o3d.io.write_point_cloud(str(path), pc)


def save_intrinsics(dataset_dir: Path, intr: dict[str, Any]) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with (dataset_dir / "intrinsics.json").open("w", encoding="utf-8") as f:
        json.dump(intr, f, indent=2)
    np.savetxt(dataset_dir / "cam_K.txt", np.array(intr["cam_K"], dtype=float).reshape(3, 3))


def save_sample(
    dataset_dir: Path,
    index: int,
    color_bgr: np.ndarray,
    depth_u16: np.ndarray,
    intr: dict[str, Any],
    robot_pose: np.ndarray | None,
    save_points: bool,
    save_ply_file: bool,
) -> None:
    color_dir = dataset_dir / "camera_calibration_images" / "left"
    depth_dir = dataset_dir / "camera_calibration_images" / "right"
    pose_dir = dataset_dir / "camera_calibration_pose"
    point_dir = dataset_dir / "point_clouds"
    for path in (color_dir, depth_dir, pose_dir, point_dir):
        path.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(color_dir / f"{index:02d}.png"), color_bgr)
    cv2.imwrite(str(depth_dir / f"depth_{index:02d}.png"), depth_u16)

    if robot_pose is not None:
        np.save(pose_dir / f"{index}.npy", robot_pose)

    if save_points or save_ply_file:
        points = depth_to_points(depth_u16, intr)
        if save_points:
            np.save(point_dir / f"points_{index:02d}.npy", points)
        if save_ply_file:
            save_ply(point_dir / f"points_{index:02d}.ply", points, color_bgr=color_bgr, depth_u16=depth_u16)

    print(f"saved sample {index:02d} to {dataset_dir}")


def build_robot(args: argparse.Namespace) -> AuboDriver | None:
    if not args.save_robot_pose:
        return None
    robot = AuboDriver(
        config=AuboConfig(ip=args.aubo_ip, port=args.aubo_port),
        dry_run=not args.execute,
    )
    robot.connect()
    return robot


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture RealSense calibration images and point clouds.")
    parser.add_argument("--dataset-dir", default="calibration/realsense_dataset")
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--color-width", type=int, default=1280)
    parser.add_argument("--color-height", type=int, default=720)
    parser.add_argument("--depth-width", type=int, default=640)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--no-filters", action="store_true", help="Disable Any6D-style depth filters.")
    parser.add_argument("--no-point-cloud", action="store_true", help="Do not save .npy point clouds.")
    parser.add_argument("--save-ply", action="store_true", help="Also save colored .ply point clouds.")
    parser.add_argument("--save-robot-pose", action="store_true", help="Save AUBO current TCP pose with each sample.")
    parser.add_argument("--execute", action="store_true", help="Actually connect to AUBO when saving robot pose.")
    parser.add_argument("--aubo-ip", default="192.168.1.199")
    parser.add_argument("--aubo-port", type=int, default=8899)
    parser.add_argument("--once", action="store_true", help="Save one sample and exit.")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    index = next_index(dataset_dir, args.start_index)
    robot = build_robot(args)

    camera = RealSenseCapture(
        color_width=args.color_width,
        color_height=args.color_height,
        depth_width=args.depth_width,
        depth_height=args.depth_height,
        fps=args.fps,
        use_filters=not args.no_filters,
    )
    camera.start()
    try:
        intr = camera.intrinsics_dict()
        save_intrinsics(dataset_dir, intr)
        print("Press SPACE to save sample; ESC to quit.")
        print(json.dumps(intr, indent=2))

        while True:
            color_bgr, depth_u16, depth_vis = camera.get_frames()
            cv2.imshow("RealSense Color", color_bgr)
            cv2.imshow("RealSense Depth", depth_vis)

            key = cv2.waitKey(1) & 0xFF
            should_save = args.once or key == ord(" ")
            if should_save:
                robot_pose = None
                if robot is not None:
                    robot_pose = robot.get_current_pose()
                    if robot_pose is None:
                        print("[warning] robot pose was not saved because AUBO is in dry-run mode.")
                save_sample(
                    dataset_dir=dataset_dir,
                    index=index,
                    color_bgr=color_bgr,
                    depth_u16=depth_u16,
                    intr=intr,
                    robot_pose=robot_pose,
                    save_points=not args.no_point_cloud,
                    save_ply_file=args.save_ply,
                )
                index += 1
                if args.once:
                    break

            if key == 27:
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
