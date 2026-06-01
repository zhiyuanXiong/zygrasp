"""GraspNet Baseline provider for project closed-loop grasp candidates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable

import numpy as np

from grasp_types import GraspCandidate, sort_candidates
from providers.base import GraspProvider
from rgbd_utils import CameraIntrinsics, rgbd_to_points

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GraspNetScene:
    points: np.ndarray
    colors: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class GraspNetProviderConfig:
    checkpoint_path: Path = Path("checkpoints/graspnet-baseline/checkpoint-rs.tar")
    baseline_root: Path = Path("third_party/graspnet-baseline")
    num_point: int = 20000
    num_view: int = 300
    collision_thresh: float = 0.01
    voxel_size: float = 0.01
    z_min_m: float = 0.05
    z_max_m: float = 1.2
    foreground_luma_min: float = 0.24
    workspace_outlier_m: float = 0.02


def _project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _make_graspnet_workspace_mask(points: np.ndarray, colors: np.ndarray, config: GraspNetProviderConfig) -> np.ndarray:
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
    return valid & np.all((points >= mins) & (points <= maxs), axis=1)


def run_graspnet_baseline(scene: GraspNetScene, _intrinsics: CameraIntrinsics, config: GraspNetProviderConfig):
    baseline_root = _project_path(config.baseline_root)
    checkpoint_path = _project_path(config.checkpoint_path)
    if int(config.num_point) < 20000:
        raise ValueError("GraspNet Baseline requires num_point >= 20000 for its PointNet++ sampling layers")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"GraspNet checkpoint not found: {checkpoint_path}")
    for subdir in ["models", "dataset", "utils"]:
        path = baseline_root / subdir
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    api_root = PROJECT_ROOT / "third_party" / "graspnetAPI"
    if str(api_root) not in sys.path:
        sys.path.insert(0, str(api_root))

    import open3d as o3d
    import torch
    from collision_detector import ModelFreeCollisionDetector
    from graspnet import GraspNet, pred_decode
    from graspnetAPI import GraspGroup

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


class GraspNetProvider(GraspProvider):
    name = "graspnet"

    def __init__(
        self,
        checkpoint_path: str | Path = GraspNetProviderConfig.checkpoint_path,
        baseline_root: str | Path = GraspNetProviderConfig.baseline_root,
        num_point: int = GraspNetProviderConfig.num_point,
        num_view: int = GraspNetProviderConfig.num_view,
        collision_thresh: float = GraspNetProviderConfig.collision_thresh,
        voxel_size: float = GraspNetProviderConfig.voxel_size,
        z_min_m: float = GraspNetProviderConfig.z_min_m,
        z_max_m: float = GraspNetProviderConfig.z_max_m,
        foreground_luma_min: float = GraspNetProviderConfig.foreground_luma_min,
        workspace_outlier_m: float = GraspNetProviderConfig.workspace_outlier_m,
        runner: Callable[[GraspNetScene, CameraIntrinsics, GraspNetProviderConfig], object] | None = None,
    ):
        self.config = GraspNetProviderConfig(
            checkpoint_path=Path(checkpoint_path),
            baseline_root=Path(baseline_root),
            num_point=int(num_point),
            num_view=int(num_view),
            collision_thresh=float(collision_thresh),
            voxel_size=float(voxel_size),
            z_min_m=float(z_min_m),
            z_max_m=float(z_max_m),
            foreground_luma_min=float(foreground_luma_min),
            workspace_outlier_m=float(workspace_outlier_m),
        )
        self.runner = runner or run_graspnet_baseline

    def _convert_grasps(self, gg, max_grasps: int | None, input_metadata: dict) -> list[GraspCandidate]:
        count = len(gg) if max_grasps is None else min(len(gg), int(max_grasps))
        candidates: list[GraspCandidate] = []
        for idx in range(count):
            grasp = gg[idx]
            T = np.eye(4, dtype=float)
            T[:3, :3] = np.asarray(grasp.rotation_matrix, dtype=float)
            T[:3, 3] = np.asarray(grasp.translation, dtype=float).reshape(3)
            candidates.append(
                GraspCandidate.from_pose(
                    T,
                    width=float(getattr(grasp, "width", 0.0)),
                    score=float(getattr(grasp, "score", 0.0)),
                    source=self.name,
                    rank=idx,
                    collision_free=True if self.config.collision_thresh > 0 else None,
                    metadata={
                        "rgbd_input": input_metadata,
                        "graspnet_depth": float(getattr(grasp, "depth", 0.02)),
                    },
                )
            )
        return sort_candidates(candidates)

    def predict(
        self,
        *,
        color_path: str | Path | None = None,
        depth_path: str | Path | None = None,
        points_path: str | Path | None = None,
        intrinsics_path: str | Path | None = None,
        max_grasps: int | None = None,
    ) -> list[GraspCandidate]:
        if color_path is None or depth_path is None:
            raise ValueError("graspnet provider requires --color and --depth input files")
        for path in [color_path, depth_path]:
            if not Path(path).exists():
                raise FileNotFoundError(path)

        points, colors, intrinsics, input_metadata = rgbd_to_points(
            color_path,
            depth_path,
            intrinsics_path,
            z_min_m=self.config.z_min_m,
            z_max_m=self.config.z_max_m,
        )
        scene = GraspNetScene(points=points, colors=colors, metadata=input_metadata)
        gg = self.runner(scene, intrinsics, self.config)
        if len(gg) == 0:
            raise RuntimeError("GraspNet returned zero candidates after filtering")
        return self._convert_grasps(gg, max_grasps, input_metadata)
