"""Offline grasp inference entry point.

The script can run mock/replay without hardware or AnyGrasp SDK. The anygrasp
mode uses the official SDK import path and reports clear blockers if it cannot
run in the current environment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import save_candidates
from providers.anygrasp_provider import AnyGraspProvider, parse_workspace_limits
from providers.mock_provider import MockProvider
from providers.replay_provider import ReplayProvider
from rgbd_utils import rgbd_to_points


def apply_official_example_inputs(args: argparse.Namespace) -> None:
    if not args.official_example:
        return
    sdk_root = Path(args.sdk_root)
    if not sdk_root.is_absolute():
        sdk_root = PROJECT_ROOT / sdk_root
    example_dir = sdk_root.resolve() / "grasp_detection" / "example_data"
    color = example_dir / "color.png"
    depth = example_dir / "depth.png"
    if not color.exists() or not depth.exists():
        raise FileNotFoundError(f"official example RGB-D files are missing under {example_dir}")
    if args.color and Path(args.color) != color:
        raise ValueError("--official-example cannot be combined with a different --color")
    if args.depth and Path(args.depth) != depth:
        raise ValueError("--official-example cannot be combined with a different --depth")
    args.color = str(color)
    args.depth = str(depth)


def ensure_input(path: str | None, label: str, required: bool) -> None:
    if not path:
        if required:
            raise ValueError(f"--{label} is required")
        return
    if not Path(path).exists():
        raise FileNotFoundError(f"--{label} does not exist: {path}")


def build_provider(args: argparse.Namespace):
    if args.provider == "mock":
        return MockProvider(count=args.max_grasps)
    if args.provider == "replay":
        return ReplayProvider(candidate_file=args.candidate_file, metadata_file=args.metadata_file, output_dir=args.output_dir)
    if args.provider == "anygrasp":
        return AnyGraspProvider(
            sdk_root=args.sdk_root,
            checkpoint_path=args.checkpoint_path,
            max_gripper_width=args.max_gripper_width,
            gripper_height=args.gripper_height,
            top_down_grasp=args.top_down_grasp,
            apply_object_mask=not args.no_object_mask,
            dense_grasp=args.dense_grasp,
            collision_detection=not args.no_collision_detection,
            workspace_limits=parse_workspace_limits(args.anygrasp_workspace_limits),
        )
    raise ValueError(f"unsupported provider: {args.provider}")


def maybe_visualize(candidates) -> None:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for --visualize") from exc

    frames = []
    for candidate in candidates:
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.04)
        frame.transform(candidate.T_camera_grasp)
        frames.append(frame)
    o3d.visualization.draw_geometries(frames)


def inspect_rgbd(args: argparse.Namespace) -> dict:
    if not args.color and not args.depth:
        return {}
    if not args.color or not args.depth:
        raise ValueError("--color and --depth must be provided together for RGB-D inspection")
    points, _colors, _intr, metadata = rgbd_to_points(
        args.color,
        args.depth,
        args.intrinsics or None,
        z_min_m=args.z_min_m,
        z_max_m=args.z_max_m,
    )
    if args.points_output:
        points_path = Path(args.points_output)
        points_path.parent.mkdir(parents=True, exist_ok=True)
        import numpy as np

        np.save(points_path, points)
        metadata["points_output"] = str(points_path)
    print(f"rgbd_valid_point_count: {metadata['valid_point_count']}")
    print(f"rgbd_intrinsics_source: {metadata['intrinsics']['source']}")
    return {"rgbd": metadata}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline grasp inference or replay.")
    parser.add_argument("--provider", choices=["anygrasp", "replay", "mock"], default="mock")
    parser.add_argument("--color", default="", help="RGB image path for anygrasp.")
    parser.add_argument("--depth", default="", help="Depth image path for anygrasp.")
    parser.add_argument("--points", default="", help="Optional points path for future providers.")
    parser.add_argument("--intrinsics", default="", help="Camera intrinsics json path.")
    parser.add_argument("--official-example", action="store_true", help="Use official AnyGrasp grasp_detection/example_data RGB-D input.")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--max-grasps", type=int, default=20)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--candidate-file", default="", help="Replay top_grasp.npy/top_grasps.npy.")
    parser.add_argument("--metadata-file", default="", help="Replay metadata json.")
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--top-down-grasp", action="store_true")
    parser.add_argument("--max-gripper-width", type=float, default=0.10)
    parser.add_argument("--gripper-height", type=float, default=0.03)
    parser.add_argument("--anygrasp-workspace-limits", default="", help="AnyGrasp lims: xmin,xmax,ymin,ymax,zmin,zmax in camera frame meters.")
    parser.add_argument("--no-object-mask", action="store_true", help="Pass apply_object_mask=False to official AnyGrasp.")
    parser.add_argument("--dense-grasp", action="store_true", help="Pass dense_grasp=True to official AnyGrasp.")
    parser.add_argument("--no-collision-detection", action="store_true", help="Pass collision_detection=False to official AnyGrasp.")
    parser.add_argument("--inspect-rgbd", action="store_true", help="Validate RGB-D input and store point-cloud metadata even for mock/replay.")
    parser.add_argument("--points-output", default="", help="Optional .npy output for inspected RGB-D points.")
    parser.add_argument("--z-min-m", type=float, default=0.0)
    parser.add_argument("--z-max-m", type=float, default=1.0)
    args = parser.parse_args()
    apply_official_example_inputs(args)

    provider_requires_rgbd = args.provider == "anygrasp"
    should_inspect_rgbd = args.inspect_rgbd or provider_requires_rgbd
    ensure_input(args.color, "color", should_inspect_rgbd)
    ensure_input(args.depth, "depth", should_inspect_rgbd)
    ensure_input(args.points, "points", False)
    ensure_input(args.intrinsics, "intrinsics", False)

    run_metadata = inspect_rgbd(args) if should_inspect_rgbd else {}
    provider = build_provider(args)
    candidates = provider.predict(
        color_path=args.color or None,
        depth_path=args.depth or None,
        points_path=args.points or None,
        intrinsics_path=args.intrinsics or None,
        max_grasps=args.max_grasps,
    )
    if not candidates:
        raise RuntimeError(f"provider {args.provider} returned no candidates")

    top_grasp, top_grasps, metadata = save_candidates(
        candidates,
        args.output_dir,
        input_frame_paths={
            "color": args.color,
            "depth": args.depth,
            "points": args.points,
        },
        intrinsics_path=args.intrinsics or None,
        run_metadata=run_metadata,
        max_grasps=args.max_grasps,
    )

    top = candidates[0]
    print(f"provider: {args.provider}")
    print(f"candidate_count: {len(candidates)}")
    print(f"top_score: {top.score:.6f}")
    print(f"top_width_m: {top.width:.6f}")
    print("top T_camera_grasp:")
    with __import__("numpy").printoptions(precision=6, suppress=True):
        print(top.T_camera_grasp)
    print(f"saved: {top_grasp}")
    print(f"saved: {top_grasps}")
    print(f"saved: {metadata}")
    print(
        "validate package before replay: "
        f"python grasp/validate_candidate_package.py --candidate-file {top_grasps} "
        f"--top-grasp-file {top_grasp} --metadata-file {metadata}"
    )

    if args.visualize:
        maybe_visualize(candidates[: args.max_grasps])


if __name__ == "__main__":
    main()
