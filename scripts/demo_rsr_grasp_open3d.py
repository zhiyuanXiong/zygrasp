"""Open3D offline demo: show top grasp poses on one saved RealSense RGB-D pair.

默认模式会调用 GraspNet Baseline，用模型输出的 score 排序并显示前 5 个抓取位姿。
也可以用 --mode anygrasp 调 AnyGraspProvider。它不会连接 AUBO/夹爪，只负责离线推理和可视化。

如果 AnyGrasp 环境还没配好，可以临时用 --mode simulated 看点云和简易启发式位姿。

这个文件只是“抓取位姿演示”：
    - 不做 RealSense 实时采集闭环；
    - 不使用 T_base_camera/T_grasp_tcp 标定去转换到机械臂坐标；
    - 不控制 AUBO；
    - 不控制 Inspire 夹爪；
    - 不做抓取成功检测或失败重试。

真实主线抓取入口是项目根目录的 run_grasp.py：
    python run_grasp.py --dry-run
    python run_grasp.py --execute --confirm-real-hardware --confirm-calibration --confirm-tcp ...

你最常改的图片路径和相机参数放在文件最下方的“用户配置区”。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANYGRASP_PYTHON = Path("/home/xzy/anaconda3/envs/anygrasp_py39/bin/python")


def _absolute_without_resolving_symlinks(path: str | Path) -> Path:
    return Path(path).expanduser().absolute()


def _path_is_inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _arg_value(argv: list[str], option: str) -> str | None:
    for idx, item in enumerate(argv):
        if item == option and idx + 1 < len(argv):
            return argv[idx + 1]
        prefix = option + "="
        if item.startswith(prefix):
            return item[len(prefix) :]
    return None


def _requested_mode(argv: list[str]) -> str:
    return _arg_value(argv, "--mode") or "graspnet"


def should_reexec_into_venv(current_executable: str | Path, project_root: Path = PROJECT_ROOT) -> Path | None:
    """如果当前不是项目 .venv 的 Python，则返回应该切换到的解释器路径。

    这里故意不用 resolve() 比较路径，因为 venv/bin/python 通常是指向 /bin/python3
    的符号链接；如果完全解析符号链接，会误以为系统 Python 和项目 venv 是同一个。
    AnyGrasp 推理通常要用 conda 环境，所以这里只自动接管 /bin 或 /usr/bin 下的系统 Python。
    """

    venv_dir = _absolute_without_resolving_symlinks(project_root / ".venv")
    venv_python = venv_dir / "bin" / "python"
    current = _absolute_without_resolving_symlinks(current_executable)

    if not venv_python.exists():
        return None
    if current == venv_python or _path_is_inside(current, venv_dir):
        return None
    if current.parent not in {Path("/bin"), Path("/usr/bin")}:
        return None
    return venv_python


def should_reexec_for_mode(
    current_executable: str | Path,
    argv: list[str],
    *,
    project_root: Path = PROJECT_ROOT,
    anygrasp_python: Path = DEFAULT_ANYGRASP_PYTHON,
) -> Path | None:
    """根据运行模式选择 Python：AnyGrasp 用 conda，simulated 用 .venv。"""

    current = _absolute_without_resolving_symlinks(current_executable)
    anygrasp = _absolute_without_resolving_symlinks(anygrasp_python)
    mode = _requested_mode(argv)
    if mode in {"anygrasp", "graspnet"} and anygrasp.exists() and current != anygrasp:
        return anygrasp
    return should_reexec_into_venv(current, project_root)


def reexec_into_expected_python_if_needed() -> None:
    """重启到当前模式需要的 Python，避免 Open3D/AnyGrasp SDK 版本错配。"""

    target_python = should_reexec_for_mode(sys.executable, sys.argv, project_root=PROJECT_ROOT)
    if target_python is None:
        return
    print(f"[zygrasp] switch Python to: {target_python}", flush=True)
    os.execv(str(target_python), [str(target_python), *sys.argv])


if __name__ == "__main__":
    reexec_into_expected_python_if_needed()


import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DemoInput:
    color_path: Path
    depth_path: Path


@dataclass(frozen=True)
class CameraConfig:
    """相机内参。

    depth_scale 表示 depth 图一个原始单位等于多少米。RealSense 常见值是 0.001，
    即 depth png 里的 500 表示 0.5 m。
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 0.001


@dataclass(frozen=True)
class ScenePoints:
    points: np.ndarray
    colors: np.ndarray
    color_path: Path
    depth_path: Path


@dataclass(frozen=True)
class SimulatedGrasp:
    T_camera_grasp: np.ndarray
    center: np.ndarray
    approach_axis: np.ndarray
    closing_axis: np.ndarray
    width_m: float
    score: float
    rank: int = 0
    source: str = "simulated"
    native_grasp: object | None = None


@dataclass(frozen=True)
class AnyGraspRunConfig:
    """AnyGrasp 推理参数。

    默认只取模型排序后的前 5 个抓取。workspace_limits 是相机坐标系裁剪盒：
    xmin,xmax,ymin,ymax,zmin,zmax，单位 m；抓偏时优先调这里。
    """

    max_grasps: int = 5
    sdk_root: Path = Path("third_party/anygrasp_sdk")
    checkpoint_path: Path = Path("third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    max_gripper_width: float = 0.10
    gripper_height: float = 0.03
    top_down_grasp: bool = False
    apply_object_mask: bool = True
    dense_grasp: bool = False
    collision_detection: bool = True
    workspace_limits: str = ""


@dataclass(frozen=True)
class GraspNetRunConfig:
    """GraspNet Baseline 推理参数。"""

    max_grasps: int = 5
    checkpoint_path: Path = Path("checkpoints/graspnet-baseline/checkpoint-rs.tar")
    baseline_root: Path = Path("third_party/graspnet-baseline")
    num_point: int = 20000
    num_view: int = 300
    collision_thresh: float = 0.01
    voxel_size: float = 0.01
    foreground_luma_min: float = 0.24
    workspace_outlier_m: float = 0.02


def project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _camera_intrinsics_dict(camera: CameraConfig) -> dict[str, float | int]:
    return {
        "width": int(camera.width),
        "height": int(camera.height),
        "fx": float(camera.fx),
        "fy": float(camera.fy),
        "cx": float(camera.cx),
        "cy": float(camera.cy),
        "depth_scale": float(camera.depth_scale),
    }


def _candidate_to_demo_grasp(candidate) -> SimulatedGrasp:
    T = np.asarray(candidate.T_camera_grasp, dtype=np.float64)
    closing_axis = T[:3, 0].copy()
    approach_axis = T[:3, 2].copy()
    if np.linalg.norm(closing_axis) > 1e-8:
        closing_axis = closing_axis / np.linalg.norm(closing_axis)
    if np.linalg.norm(approach_axis) > 1e-8:
        approach_axis = approach_axis / np.linalg.norm(approach_axis)
    return SimulatedGrasp(
        T_camera_grasp=T,
        center=T[:3, 3].copy(),
        approach_axis=approach_axis,
        closing_axis=closing_axis,
        width_m=float(getattr(candidate, "width", 0.0)),
        score=float(getattr(candidate, "score", 0.0)),
        rank=int(getattr(candidate, "rank", 0)),
        source=str(getattr(candidate, "source", "anygrasp")),
    )


def _graspnet_grasp_to_demo(grasp, rank: int) -> SimulatedGrasp:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(grasp.rotation_matrix, dtype=np.float64)
    T[:3, 3] = np.asarray(grasp.translation, dtype=np.float64).reshape(3)
    closing_axis = T[:3, 0].copy()
    approach_axis = T[:3, 2].copy()
    if np.linalg.norm(closing_axis) > 1e-8:
        closing_axis = closing_axis / np.linalg.norm(closing_axis)
    if np.linalg.norm(approach_axis) > 1e-8:
        approach_axis = approach_axis / np.linalg.norm(approach_axis)
    return SimulatedGrasp(
        T_camera_grasp=T,
        center=T[:3, 3].copy(),
        approach_axis=approach_axis,
        closing_axis=closing_axis,
        width_m=float(getattr(grasp, "width", 0.0)),
        score=float(getattr(grasp, "score", 0.0)),
        rank=rank,
        source="graspnet",
        native_grasp=grasp,
    )


def _grasp_geometry_mode(grasp: SimulatedGrasp) -> str:
    """GraspNet 位姿使用官方 API 的夹爪几何，避免自定义线框轴约定画错。"""

    if grasp.source == "graspnet" and grasp.native_grasp is not None:
        return "graspnet_native"
    return "line_frame"


def grasp_palette_color(rank: int) -> np.ndarray:
    """Open3D 抓取候选颜色：top1 固定红色，后续候选用不同颜色区分。"""

    palette = [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 0.55, 0.05]),
        np.array([1.0, 0.9, 0.05]),
        np.array([0.1, 0.7, 1.0]),
        np.array([0.55, 0.2, 1.0]),
    ]
    return palette[int(rank) % len(palette)].copy()


def predict_anygrasp_grasps(
    demo_input: DemoInput,
    camera: CameraConfig,
    config: AnyGraspRunConfig,
    *,
    provider_factory: Callable[..., object] | None = None,
) -> list[SimulatedGrasp]:
    """调用 AnyGraspProvider.predict，返回模型排序后的 top-N 抓取候选。"""

    color_path = project_path(demo_input.color_path)
    depth_path = project_path(demo_input.depth_path)
    workspace_limits = config.workspace_limits
    if provider_factory is None:
        grasp_dir = PROJECT_ROOT / "grasp"
        if str(grasp_dir) not in sys.path:
            sys.path.insert(0, str(grasp_dir))
        from providers.anygrasp_provider import AnyGraspProvider, parse_workspace_limits

        workspace_limits = parse_workspace_limits(config.workspace_limits)
        provider_factory = AnyGraspProvider

    provider_kwargs = {
        "sdk_root": project_path(config.sdk_root),
        "checkpoint_path": project_path(config.checkpoint_path),
        "max_gripper_width": config.max_gripper_width,
        "gripper_height": config.gripper_height,
        "top_down_grasp": config.top_down_grasp,
        "apply_object_mask": config.apply_object_mask,
        "dense_grasp": config.dense_grasp,
        "collision_detection": config.collision_detection,
        "workspace_limits": workspace_limits or None,
    }

    intrinsics_data = _camera_intrinsics_dict(camera)
    with tempfile.NamedTemporaryFile("w", suffix="_zygrasp_intrinsics.json", encoding="utf-8", delete=True) as f:
        json.dump(intrinsics_data, f)
        f.flush()
        provider = provider_factory(**provider_kwargs)
        candidates = provider.predict(
            color_path=color_path,
            depth_path=depth_path,
            intrinsics_path=Path(f.name),
            max_grasps=max(1, int(config.max_grasps)),
        )
    grasps = [_candidate_to_demo_grasp(candidate) for candidate in candidates]
    return grasps[: max(1, int(config.max_grasps))]


def _make_graspnet_workspace_mask(points: np.ndarray, colors: np.ndarray, config: GraspNetRunConfig) -> np.ndarray:
    z = points[:, 2]
    luma = 0.2126 * colors[:, 0] + 0.7152 * colors[:, 1] + 0.0722 * colors[:, 2]
    valid = np.isfinite(points).all(axis=1) & (z > 0)
    foreground = valid & (luma >= float(config.foreground_luma_min))
    if foreground.sum() < 50:
        z_cut = np.percentile(z[valid], 65) if np.any(valid) else 1.0
        foreground = valid & (z <= z_cut)
    if foreground.sum() < 3:
        return valid

    fg_points = points[foreground]
    mins = fg_points.min(axis=0) - float(config.workspace_outlier_m)
    maxs = fg_points.max(axis=0) + float(config.workspace_outlier_m)
    workspace = valid & np.all((points >= mins) & (points <= maxs), axis=1)
    return workspace


def run_graspnet_baseline(scene: ScenePoints, camera: CameraConfig, config: GraspNetRunConfig):
    """运行 GraspNet Baseline，返回已按 score 排序的 GraspGroup。"""

    baseline_root = project_path(config.baseline_root)
    checkpoint_path = project_path(config.checkpoint_path)
    if int(config.num_point) < 20000:
        raise ValueError("GraspNet Baseline requires --num-point >= 20000 for its PointNet++ sampling layers")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"GraspNet checkpoint not found: {checkpoint_path}")
    for subdir in ["models", "dataset", "utils"]:
        path = baseline_root / subdir
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    api_root = PROJECT_ROOT / "third_party" / "graspnetAPI"
    if str(api_root) not in sys.path:
        sys.path.insert(0, str(api_root))

    import torch
    import open3d as o3d
    from graspnet import GraspNet, pred_decode
    from graspnetAPI import GraspGroup
    from collision_detector import ModelFreeCollisionDetector

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = GraspNet(
        input_feature_dim=0,
        num_view=int(config.num_view),
        num_angle=12,
        num_depth=4,
        cylinder_radius=0.05,
        hmin=-0.02,
        hmax_list=[0.01, 0.02, 0.03, 0.04],
        is_training=False,
    )
    net.to(device)
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()

    workspace_mask = _make_graspnet_workspace_mask(scene.points, scene.colors, config)
    cloud_masked = scene.points[workspace_mask].astype(np.float32)
    if cloud_masked.shape[0] < 3:
        raise ValueError("GraspNet workspace produced too few points")
    if cloud_masked.shape[0] >= int(config.num_point):
        idxs = np.random.default_rng(0).choice(cloud_masked.shape[0], int(config.num_point), replace=False)
    else:
        rng = np.random.default_rng(0)
        idxs1 = np.arange(cloud_masked.shape[0])
        idxs2 = rng.choice(cloud_masked.shape[0], int(config.num_point) - cloud_masked.shape[0], replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
    cloud_sampled = torch.from_numpy(cloud_masked[idxs][None].astype(np.float32)).to(device)
    end_points = {"point_clouds": cloud_sampled}

    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)
    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())

    if float(config.collision_thresh) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
        detector = ModelFreeCollisionDetector(np.asarray(pcd.points), voxel_size=float(config.voxel_size))
        collision_mask = detector.detect(gg, approach_dist=0.05, collision_thresh=float(config.collision_thresh))
        gg = gg[~collision_mask]
    gg.nms()
    gg.sort_by_score()
    return gg


def predict_graspnet_grasps(
    demo_input: DemoInput,
    camera: CameraConfig,
    config: GraspNetRunConfig,
    *,
    runner: Callable[[ScenePoints, CameraConfig, GraspNetRunConfig], object] | None = None,
) -> list[SimulatedGrasp]:
    scene = load_rgbd_as_points(demo_input, camera, z_min_m=0.05, z_max_m=1.2, stride=1)
    gg = (runner or run_graspnet_baseline)(scene, camera, config)
    count = min(len(gg), max(1, int(config.max_grasps)))
    return [_graspnet_grasp_to_demo(gg[idx], idx) for idx in range(count)]


def load_rgbd_as_points(
    demo_input: DemoInput,
    camera: CameraConfig,
    *,
    z_min_m: float = 0.05,
    z_max_m: float = 1.2,
    stride: int = 1,
) -> ScenePoints:
    """把一对 RGB/depth 图转成彩色点云。

    stride 可以降采样：1 表示保留全部像素，2 表示隔一个像素取一个点。
    """

    color_path = project_path(demo_input.color_path)
    depth_path = project_path(demo_input.depth_path)
    if not color_path.exists():
        raise FileNotFoundError(f"color image not found: {color_path}")
    if not depth_path.exists():
        raise FileNotFoundError(f"depth image not found: {depth_path}")

    color = np.asarray(Image.open(color_path).convert("RGB"), dtype=np.float32) / 255.0
    depth_raw = np.asarray(Image.open(depth_path), dtype=np.float32)
    if color.shape[:2] != depth_raw.shape[:2]:
        raise ValueError(f"color/depth shape mismatch: {color.shape[:2]} vs {depth_raw.shape[:2]}")
    if color.shape[1] != camera.width or color.shape[0] != camera.height:
        raise ValueError(
            f"camera config width/height {camera.width}x{camera.height} does not match image "
            f"{color.shape[1]}x{color.shape[0]}"
        )
    if stride < 1:
        raise ValueError("stride must be >= 1")

    depth_m = depth_raw * float(camera.depth_scale)
    v_full, u_full = np.indices(depth_m.shape, dtype=np.float32)
    mask = (depth_m > float(z_min_m)) & (depth_m < float(z_max_m))
    if stride > 1:
        stride_mask = (u_full.astype(int) % stride == 0) & (v_full.astype(int) % stride == 0)
        mask &= stride_mask
    if not np.any(mask):
        raise ValueError(f"no valid depth points in range [{z_min_m}, {z_max_m}] m")

    z = depth_m[mask]
    u = u_full[mask]
    v = v_full[mask]
    x = (u - float(camera.cx)) * z / float(camera.fx)
    y = (v - float(camera.cy)) * z / float(camera.fy)
    points = np.stack([x, y, z], axis=1).astype(np.float64)
    colors = color[mask].astype(np.float64)
    return ScenePoints(points=points, colors=colors, color_path=color_path, depth_path=depth_path)


def estimate_best_grasp(
    points: np.ndarray,
    *,
    sample_count: int = 4000,
    gripper_width_m: float = 0.08,
) -> SimulatedGrasp:
    """用点云启发式估计一个“模拟最佳抓取姿态”。

    算法很简单：
        1. 取离相机最近的一批点，近似认为是桌面上的目标物体前景。
        2. 中心点取这些点的中位数。
        3. PCA 的第一主轴作为夹爪闭合方向。
        4. approach 方向默认沿相机 +Z，即从相机朝物体方向。

    这只是可视化 demo，不等价于 AnyGrasp 的真实抓取质量评分。
    """

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be Nx3, got {pts.shape}")
    if pts.shape[0] < 3:
        raise ValueError("at least 3 points are required to estimate a grasp")

    order = np.argsort(pts[:, 2])
    selected = pts[order[: min(int(sample_count), pts.shape[0])]]
    center = np.median(selected, axis=0)
    centered = selected - center
    _u, _s, vh = np.linalg.svd(centered, full_matrices=False)

    closing_axis = vh[0]
    closing_axis[2] = 0.0
    if np.linalg.norm(closing_axis) < 1e-8:
        closing_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    closing_axis = closing_axis / np.linalg.norm(closing_axis)

    approach_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    binormal_axis = np.cross(approach_axis, closing_axis)
    if np.linalg.norm(binormal_axis) < 1e-8:
        binormal_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    binormal_axis = binormal_axis / np.linalg.norm(binormal_axis)
    closing_axis = np.cross(binormal_axis, approach_axis)
    closing_axis = closing_axis / np.linalg.norm(closing_axis)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = closing_axis
    T[:3, 1] = binormal_axis
    T[:3, 2] = approach_axis
    T[:3, 3] = center
    z_span = float(np.percentile(selected[:, 2], 90) - np.percentile(selected[:, 2], 10))
    score = 1.0 / (1.0 + z_span)
    return SimulatedGrasp(
        T_camera_grasp=T,
        center=center,
        approach_axis=approach_axis,
        closing_axis=closing_axis,
        width_m=float(gripper_width_m),
        score=score,
    )


def make_open3d_geometries(
    scene: ScenePoints,
    grasps: list[SimulatedGrasp],
    *,
    frame_size_m: float,
    finger_length_m: float,
):
    """创建 Open3D 点云和抓取位姿几何。

    GraspNet 的 rotation/depth/width 有自己的夹爪坐标约定，必须用官方
    to_open3d_geometry() 画；否则自定义线框容易看起来和物体重叠。
    """

    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required. Install open3d or run this script in the anygrasp environment.") from exc

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(scene.points)
    pcd.colors = o3d.utility.Vector3dVector(scene.colors)

    geometries = [pcd]
    for idx, grasp in enumerate(grasps):
        color = grasp_palette_color(idx)
        if _grasp_geometry_mode(grasp) == "graspnet_native":
            native_geometry = grasp.native_grasp.to_open3d_geometry(color=tuple(float(v) for v in color))
            if isinstance(native_geometry, (list, tuple)):
                geometries.extend(native_geometry)
            else:
                geometries.append(native_geometry)
            continue

        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=frame_size_m * (1.0 if idx == 0 else 0.7))
        frame.transform(grasp.T_camera_grasp)

        c = grasp.center
        x = grasp.closing_axis
        z = grasp.approach_axis
        half_w = max(grasp.width_m, 0.02) * 0.5
        base_left = c - x * half_w
        base_right = c + x * half_w
        tip_left = base_left + z * finger_length_m
        tip_right = base_right + z * finger_length_m
        wrist = c - z * finger_length_m * 0.6
        line_points = np.vstack([base_left, tip_left, base_right, tip_right, base_left, base_right, wrist, c])
        lines = np.array(
            [
                [0, 1],
                [2, 3],
                [4, 5],
                [6, 7],
            ],
            dtype=np.int32,
        )
        gripper = o3d.geometry.LineSet()
        gripper.points = o3d.utility.Vector3dVector(line_points)
        gripper.lines = o3d.utility.Vector2iVector(lines)
        gripper.colors = o3d.utility.Vector3dVector(np.tile(color, (lines.shape[0], 1)))
        geometries.extend([frame, gripper])
    return geometries


def _print_grasps(grasps: list[SimulatedGrasp], camera: CameraConfig) -> None:
    print(f"grasp_count: {len(grasps)}")
    for idx, grasp in enumerate(grasps):
        z = float(grasp.center[2])
        if abs(z) > 1e-9:
            u = float(camera.cx + grasp.center[0] * camera.fx / z)
            v = float(camera.cy + grasp.center[1] * camera.fy / z)
            pixel = f"pixel=({u:.1f}, {v:.1f})"
        else:
            pixel = "pixel=(nan, nan)"
        print(
            f"rank={idx} source={grasp.source} model_rank={grasp.rank} "
            f"score={grasp.score:.6f} width_m={grasp.width_m:.6f} center_m={grasp.center} {pixel}"
        )
        print(f"T_camera_grasp[{idx}]:")
        with np.printoptions(precision=6, suppress=True):
            print(grasp.T_camera_grasp)


def show_demo(
    demo_input: DemoInput,
    camera: CameraConfig,
    *,
    mode: str,
    anygrasp_config: AnyGraspRunConfig,
    graspnet_config: GraspNetRunConfig,
    z_min_m: float,
    z_max_m: float,
    stride: int,
    sample_count: int,
    gripper_width_m: float,
    frame_size_m: float,
    finger_length_m: float,
    show_open3d: bool = True,
) -> list[SimulatedGrasp]:
    scene = load_rgbd_as_points(demo_input, camera, z_min_m=z_min_m, z_max_m=z_max_m, stride=stride)
    if mode == "anygrasp":
        grasps = predict_anygrasp_grasps(demo_input, camera, anygrasp_config)
    elif mode == "graspnet":
        grasps = predict_graspnet_grasps(demo_input, camera, graspnet_config)
    elif mode == "simulated":
        grasps = [estimate_best_grasp(scene.points, sample_count=sample_count, gripper_width_m=gripper_width_m)]
    else:
        raise ValueError(f"unsupported mode: {mode}")
    print(f"color: {scene.color_path}")
    print(f"depth: {scene.depth_path}")
    print(f"point_count: {scene.points.shape[0]}")
    print(f"mode: {mode}")
    _print_grasps(grasps, camera)

    if not show_open3d:
        return grasps

    import open3d as o3d

    geometries = make_open3d_geometries(scene, grasps, frame_size_m=frame_size_m, finger_length_m=finger_length_m)
    o3d.visualization.draw_geometries(
        geometries,
        window_name=f"RSR {mode} top grasp poses",
        width=1280,
        height=720,
    )
    return grasps


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Show top grasp poses on an RSR RGB-D pair.")
    parser.add_argument("--mode", choices=["graspnet", "anygrasp", "simulated"], default="graspnet", help="Use GraspNet, AnyGrasp, or the old heuristic demo.")
    parser.add_argument("--color", default="", help="Override RGB image path.")
    parser.add_argument("--depth", default="", help="Override 16-bit depth image path.")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--depth-scale", type=float, default=None)
    parser.add_argument("--z-min-m", type=float, default=0.05)
    parser.add_argument("--z-max-m", type=float, default=1.2)
    parser.add_argument("--stride", type=int, default=2, help="Point-cloud downsample stride for display.")
    parser.add_argument("--sample-count", type=int, default=4000, help="Nearest points used to estimate the simulated grasp.")
    parser.add_argument("--gripper-width-m", type=float, default=0.08)
    parser.add_argument("--frame-size-m", type=float, default=0.05)
    parser.add_argument("--finger-length-m", type=float, default=0.08)
    parser.add_argument("--top-k", type=int, default=5, help="Number of model candidates to show.")
    parser.add_argument("--graspnet-checkpoint", default=str(DEFAULT_GRASPNET_CONFIG.checkpoint_path))
    parser.add_argument("--graspnet-root", default=str(DEFAULT_GRASPNET_CONFIG.baseline_root))
    parser.add_argument("--num-point", type=int, default=DEFAULT_GRASPNET_CONFIG.num_point)
    parser.add_argument("--num-view", type=int, default=DEFAULT_GRASPNET_CONFIG.num_view)
    parser.add_argument("--collision-thresh", type=float, default=DEFAULT_GRASPNET_CONFIG.collision_thresh)
    parser.add_argument("--voxel-size", type=float, default=DEFAULT_GRASPNET_CONFIG.voxel_size)
    parser.add_argument("--foreground-luma-min", type=float, default=DEFAULT_GRASPNET_CONFIG.foreground_luma_min)
    parser.add_argument("--workspace-outlier-m", type=float, default=DEFAULT_GRASPNET_CONFIG.workspace_outlier_m)
    parser.add_argument("--sdk-root", default=str(DEFAULT_ANYGRASP_CONFIG.sdk_root))
    parser.add_argument("--checkpoint-path", default=str(DEFAULT_ANYGRASP_CONFIG.checkpoint_path))
    parser.add_argument("--max-gripper-width", type=float, default=DEFAULT_ANYGRASP_CONFIG.max_gripper_width)
    parser.add_argument("--gripper-height", type=float, default=DEFAULT_ANYGRASP_CONFIG.gripper_height)
    parser.add_argument("--top-down-grasp", action="store_true", help="Pass top_down_grasp=True to AnyGrasp.")
    parser.add_argument("--no-object-mask", action="store_true", help="Pass apply_object_mask=False to AnyGrasp.")
    parser.add_argument("--dense-grasp", action="store_true", help="Pass dense_grasp=True to AnyGrasp.")
    parser.add_argument("--no-collision-detection", action="store_true", help="Pass collision_detection=False to AnyGrasp.")
    parser.add_argument("--anygrasp-workspace-limits", default=DEFAULT_ANYGRASP_CONFIG.workspace_limits)
    parser.add_argument("--no-show", action="store_true", help="Only print the simulated grasp pose; do not open Open3D.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    color_path = Path(args.color) if args.color else DEFAULT_COLOR_PATH
    depth_path = Path(args.depth) if args.depth else DEFAULT_DEPTH_PATH
    camera = CameraConfig(
        width=DEFAULT_CAMERA.width,
        height=DEFAULT_CAMERA.height,
        fx=DEFAULT_CAMERA.fx if args.fx is None else args.fx,
        fy=DEFAULT_CAMERA.fy if args.fy is None else args.fy,
        cx=DEFAULT_CAMERA.cx if args.cx is None else args.cx,
        cy=DEFAULT_CAMERA.cy if args.cy is None else args.cy,
        depth_scale=DEFAULT_CAMERA.depth_scale if args.depth_scale is None else args.depth_scale,
    )
    anygrasp_config = AnyGraspRunConfig(
        max_grasps=max(1, int(args.top_k)),
        sdk_root=Path(args.sdk_root),
        checkpoint_path=Path(args.checkpoint_path),
        max_gripper_width=args.max_gripper_width,
        gripper_height=args.gripper_height,
        top_down_grasp=args.top_down_grasp,
        apply_object_mask=not args.no_object_mask,
        dense_grasp=args.dense_grasp,
        collision_detection=not args.no_collision_detection,
        workspace_limits=args.anygrasp_workspace_limits,
    )
    graspnet_config = GraspNetRunConfig(
        max_grasps=max(1, int(args.top_k)),
        checkpoint_path=Path(args.graspnet_checkpoint),
        baseline_root=Path(args.graspnet_root),
        num_point=args.num_point,
        num_view=args.num_view,
        collision_thresh=args.collision_thresh,
        voxel_size=args.voxel_size,
        foreground_luma_min=args.foreground_luma_min,
        workspace_outlier_m=args.workspace_outlier_m,
    )
    show_demo(
        DemoInput(color_path=color_path, depth_path=depth_path),
        camera,
        mode=args.mode,
        anygrasp_config=anygrasp_config,
        graspnet_config=graspnet_config,
        z_min_m=args.z_min_m,
        z_max_m=args.z_max_m,
        stride=args.stride,
        sample_count=args.sample_count,
        gripper_width_m=args.gripper_width_m,
        frame_size_m=args.frame_size_m,
        finger_length_m=args.finger_length_m,
        show_open3d=not args.no_show,
    )
    return 0


# ========================= 用户配置区：换图片主要改这里 =========================
# RGB 图路径。你可以把这里改成 /home/xzy/zygrasp/input/rsr/images/s02/3.jpg
DEFAULT_COLOR_PATH = Path("/home/xzy/zygrasp/input/rsr/images/s04/22.jpg")

# 深度图路径。编号要和 RGB 对应，例如上面 2.jpg 对应 depth_2.png
DEFAULT_DEPTH_PATH = Path("/home/xzy/zygrasp/input/rsr/depths/d04/depth_22.png")

# RealSense 内参。这里先用 640x480 常见近似值；如果你有真实 intrinsics.json，
# 请把 fx/fy/cx/cy/depth_scale 改成那一帧 RealSense 保存的值。
DEFAULT_CAMERA = CameraConfig(
    width=640,
    height=480,
    fx=615.0,
    fy=615.0,
    cx=320.0,
    cy=240.0,
    depth_scale=0.001,
)

# GraspNet Baseline 配置。默认不用 AnyGrasp license，直接用 checkpoints 里的 GraspNet 权重。
DEFAULT_GRASPNET_CONFIG = GraspNetRunConfig(
    max_grasps=5,
    checkpoint_path=Path("checkpoints/graspnet-baseline/checkpoint-rs.tar"),
    baseline_root=Path("third_party/graspnet-baseline"),
    num_point=20000,
    num_view=300,
    collision_thresh=0.01,
    voxel_size=0.01,
    foreground_luma_min=0.24,
    workspace_outlier_m=0.02,
)

# AnyGrasp 推理配置。默认显示模型 score 排序后的前 5 个抓取位姿。
DEFAULT_ANYGRASP_CONFIG = AnyGraspRunConfig(
    max_grasps=5,
    sdk_root=Path("third_party/anygrasp_sdk"),
    checkpoint_path=Path("third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar"),
    max_gripper_width=0.10,
    gripper_height=0.03,
    top_down_grasp=False,
    apply_object_mask=True,
    dense_grasp=False,
    collision_detection=True,
    # 空字符串表示使用 AnyGraspProvider 默认 workspace。
    workspace_limits="",
)
# ======================= 用户配置区结束：下面不用改 =======================


if __name__ == "__main__":
    raise SystemExit(main())
