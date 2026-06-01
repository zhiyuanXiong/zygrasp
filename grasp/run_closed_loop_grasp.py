"""Closed-loop grasp dry-run state machine.

中文导览：
    这是抓取闭环的主代码，也是你最应该先看的文件。

    完整流程：
        1. 获取观测：从文件、RealSense 或官方 example 读取 RGB-D。
        2. 生成候选：调用 AnyGrasp、replay 或 mock provider 得到 T_camera_grasp。
        3. 坐标变换：T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp。
        4. 安全检查：工作空间、高度、速度、pre-grasp/grasp/lift/retreat 路径。
        5. 执行动作：AUBO 到预抓取位姿、抓取位姿，夹爪闭合，抬升。
        6. 成功判断：manual、gripper_state、vision 或 composite verifier。
        7. 失败重试：当前候选失败后换下一个候选，必要时重新推理。

    最常调的参数：
        --provider:
            mock      只测试流程，不用 AnyGrasp/GraspNet。
            anygrasp  使用官方 AnyGrasp SDK 选抓取位姿。
            graspnet  使用 checkpoints/graspnet-baseline 的 GraspNet 权重。
            replay    复用保存过的 top_grasps.npy 候选。
        --observation-source:
            files     使用 --color/--depth/--intrinsics 指定的文件。
            realsense 实时采集 RealSense。
            example   使用 AnyGrasp 官方 example 数据。
        --T-base-camera:
            手眼标定矩阵，相机坐标到 AUBO base 坐标。
        --T-grasp-tcp:
            抓取坐标系到真实夹爪 TCP 的修正，真实执行必须提供。
        --execution-stage:
            plan-only  只算候选和路径，不构造机械臂/夹爪。
            pre-grasp  只运动到预抓取点。
            approach   到抓取点后退回，不闭合夹爪。
            empty-path 走完整路径但不闭合夹爪。
            full       真正闭合夹爪并验证。
        --speed-scale:
            速度比例，受 config/grasp_safety.yaml 的 maximum_speed_scale 限制。
        --verifier:
            mock/manual/gripper_state/vision/composite，真实 full execute 不能用 mock。

    安全策略：
        默认 dry-run，不连接真实硬件。真实运动必须显式传入：
        --execute --confirm-real-hardware --confirm-calibration --confirm-tcp

Real hardware execution is disabled by default. To execute motion, callers must
pass both --execute and --confirm-real-hardware, and provide a real T_grasp_tcp.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from aubo_driver import AuboConfig, AuboDriver
from grasp_types import GraspCandidate, load_candidates, save_candidates, sort_candidates, validate_transform
from hardware_config import apply_cli_overrides, load_gripper_config, load_robot_config
from inspire_gripper_driver import InspireSerialGripper
from providers.anygrasp_provider import DEFAULT_WORKSPACE_LIMITS, AnyGraspProvider, parse_workspace_limits
from providers.graspnet_provider import GraspNetProvider
from providers.mock_provider import MockProvider
from providers.replay_provider import ReplayProvider
from robot_driver_stub import RobotDriverStub
from rgbd_utils import rgbd_to_points
from safety_guard import check_path_safety, check_speed_scale, load_safety_config, plan_path
from success_detection import build_verifier
from validate_candidate_package import validate_package

try:
    from realsense_capture import RealSenseCamera, save_capture, save_capture_run_folder
except Exception:
    RealSenseCamera = None
    save_capture = None
    save_capture_run_folder = None


class State(str, Enum):
    INIT = "INIT"
    LOAD_OBSERVATION = "LOAD_OBSERVATION"
    INFER_OR_LOAD_CANDIDATES = "INFER_OR_LOAD_CANDIDATES"
    FILTER_AND_SELECT_GRASP = "FILTER_AND_SELECT_GRASP"
    TRANSFORM_TO_BASE_TCP = "TRANSFORM_TO_BASE_TCP"
    SAFETY_CHECK = "SAFETY_CHECK"
    PLAN_PRE_GRASP = "PLAN_PRE_GRASP"
    MOVE_PRE_GRASP = "MOVE_PRE_GRASP"
    MOVE_GRASP = "MOVE_GRASP"
    CLOSE_GRIPPER = "CLOSE_GRIPPER"
    LIFT = "LIFT"
    VERIFY_SUCCESS = "VERIFY_SUCCESS"
    RETRY = "RETRY"
    SAFE_RETREAT = "SAFE_RETREAT"
    SUCCESS = "SUCCESS"
    FINISH = "FINISH"


def print_state(state: State) -> None:
    print(f"\n[{state.value}]")


def print_pose(label: str, T: np.ndarray) -> None:
    print(f"{label}: translation_m={T[:3, 3]}")
    with np.printoptions(precision=6, suppress=True):
        print(T)


def pose_metadata(T: np.ndarray) -> dict:
    return {
        "matrix": np.asarray(T, dtype=float).tolist(),
        "translation_m": np.asarray(T[:3, 3], dtype=float).tolist(),
    }


def write_execution_log(log: dict, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)


def load_transform_or_identity(path: str, name: str, *, allow_identity: bool) -> tuple[np.ndarray, str]:
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"{name} not found: {p}")
        mat = np.load(p) if p.suffix.lower() == ".npy" else np.loadtxt(p)
        return validate_transform(mat, name), str(p)
    if allow_identity:
        return np.eye(4, dtype=float), "identity_for_dry_run_only"
    raise ValueError(f"{name} is required")


def build_provider(args: argparse.Namespace):
    """根据 --provider 选择抓取位姿来源。

    anygrasp 是真实 RGB-D 推理；replay 用已保存的候选；mock 只用于流程测试。
    """
    if args.provider == "mock":
        return MockProvider(count=max(args.max_attempts, 3))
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
    if args.provider == "graspnet":
        return GraspNetProvider(
            checkpoint_path=args.graspnet_checkpoint,
            baseline_root=args.graspnet_root,
            num_point=args.num_point,
            num_view=args.num_view,
            collision_thresh=args.collision_thresh,
            voxel_size=args.voxel_size,
            z_min_m=args.graspnet_z_min_m,
            z_max_m=args.graspnet_z_max_m,
            foreground_luma_min=args.foreground_luma_min,
            workspace_outlier_m=args.workspace_outlier_m,
        )
    raise ValueError(args.provider)


def capture_observation_if_needed(args: argparse.Namespace, round_number: int, execution_log: dict) -> None:
    """当 --observation-source realsense 时，现场采一帧 RGB-D。

    采到的 color/depth/intrinsics 会写入 --capture-dir，并把路径回填到 args，
    后续 AnyGraspProvider 会读取这些文件生成点云和抓取候选。
    """
    if args.observation_source != "realsense":
        return
    if args.provider == "replay":
        return
    if RealSenseCamera is None or save_capture_run_folder is None:
        raise ImportError("RealSense capture module could not be imported")

    capture_root = Path(args.capture_dir)
    capture_root.mkdir(parents=True, exist_ok=True)
    index = int(args.capture_index) + round_number - 1
    camera = RealSenseCamera(
        color_width=args.color_width,
        color_height=args.color_height,
        depth_width=args.depth_width,
        depth_height=args.depth_height,
        fps=args.fps,
        align_to_color=not args.no_align,
    )
    camera.start()
    try:
        color_bgr, depth_u16 = camera.get_frames()
        intrinsics = camera.intrinsics()
        run_dir = save_capture_run_folder(capture_root, index, color_bgr, depth_u16, intrinsics, save_point_cloud=False)
    finally:
        camera.stop()

    run_id = run_dir.name
    args.color = str(run_dir / "color.png")
    args.depth = str(run_dir / "depth.png")
    args.intrinsics = str(run_dir / "intrinsics.json")
    output_root = Path(args.output_dir)
    if output_root.name != run_id:
        args.output_dir = str(output_root / run_id)
    execution_log["output_dir"] = args.output_dir
    record = {
        "round": round_number,
        "source": "realsense",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "color": args.color,
        "depth": args.depth,
        "intrinsics": args.intrinsics,
        "output_dir": args.output_dir,
    }
    execution_log.setdefault("observations", []).append(record)
    print(f"captured_realsense_color: {args.color}")
    print(f"captured_realsense_depth: {args.depth}")


def capture_verification_frame_if_needed(args: argparse.Namespace, attempt_index: int, execution_log: dict) -> dict[str, str] | None:
    if not args.vision_capture_after:
        return None
    if args.observation_source != "realsense":
        raise ValueError("--vision-capture-after requires --observation-source realsense")
    if RealSenseCamera is None or save_capture is None:
        raise ImportError("RealSense capture module could not be imported")

    out_dir = Path(args.capture_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = int(args.vision_capture_index) + int(attempt_index)
    camera = RealSenseCamera(
        color_width=args.color_width,
        color_height=args.color_height,
        depth_width=args.depth_width,
        depth_height=args.depth_height,
        fps=args.fps,
        align_to_color=not args.no_align,
    )
    camera.start()
    try:
        color_bgr, depth_u16 = camera.get_frames()
        intrinsics = camera.intrinsics()
        save_capture(out_dir, index, color_bgr, depth_u16, intrinsics, save_point_cloud=False)
    finally:
        camera.stop()

    record = {
        "attempt_index": attempt_index,
        "source": "realsense_verification",
        "color": str(out_dir / f"color_{index:06d}.png"),
        "depth": str(out_dir / f"depth_{index:06d}.png"),
        "intrinsics": str(out_dir / f"intrinsics_{index:06d}.json"),
    }
    execution_log.setdefault("verification_observations", []).append(record)
    print(f"captured_verification_color: {record['color']}")
    print(f"captured_verification_depth: {record['depth']}")
    return record


def use_example_observation(args: argparse.Namespace, round_number: int, execution_log: dict) -> None:
    if args.observation_source != "example":
        return
    if args.provider == "replay":
        return
    example_dir = Path(args.sdk_root) / "grasp_detection" / "example_data"
    color = example_dir / "color.png"
    depth = example_dir / "depth.png"
    if not color.exists() or not depth.exists():
        raise FileNotFoundError(f"official example RGB-D files are missing under {example_dir}")
    out_dir = Path(args.capture_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = int(args.capture_index) + round_number - 1
    color_out = out_dir / f"color_{index:06d}.png"
    depth_out = out_dir / f"depth_{index:06d}.png"
    shutil.copy2(color, color_out)
    shutil.copy2(depth, depth_out)
    args.color = str(color_out)
    args.depth = str(depth_out)
    args.intrinsics = ""
    record = {
        "round": round_number,
        "source": "official_example",
        "color": args.color,
        "depth": args.depth,
        "intrinsics": "official_anygrasp_demo_default",
    }
    execution_log.setdefault("observations", []).append(record)
    print(f"using_example_color: {args.color}")
    print(f"using_example_depth: {args.depth}")


def load_or_predict_candidates(args: argparse.Namespace) -> list[GraspCandidate]:
    if args.candidate_file and args.provider == "replay":
        metadata = args.metadata_file or None
        return load_candidates(args.candidate_file, metadata, source="replay")
    provider = build_provider(args)
    return provider.predict(
        color_path=args.color or None,
        depth_path=args.depth or None,
        points_path=args.points or None,
        intrinsics_path=args.intrinsics or None,
        max_grasps=max(args.max_attempts, 1) if args.candidate_index < 0 else args.candidate_index + 1,
    )


def _candidate_input_frame_paths(args: argparse.Namespace) -> dict[str, str]:
    paths: dict[str, str] = {}
    for key in ["color", "depth", "points"]:
        value = getattr(args, key, "")
        if value:
            paths[key] = value
    if args.intrinsics:
        paths["intrinsics"] = args.intrinsics
    return paths


def _current_input_run_dir(args: argparse.Namespace) -> str:
    if args.observation_source == "realsense" and args.color:
        return str(Path(args.color).parent)
    return ""


def grasp_palette_color(rank: int) -> np.ndarray:
    palette = [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 0.55, 0.05]),
        np.array([1.0, 0.9, 0.05]),
        np.array([0.1, 0.7, 1.0]),
        np.array([0.55, 0.2, 1.0]),
    ]
    return palette[int(rank) % len(palette)].copy()


def show_candidates_open3d(args: argparse.Namespace, candidates: list[GraspCandidate]) -> None:
    if not candidates:
        return
    if not args.color or not args.depth:
        print("visual_select: no color/depth scene available; showing candidate frames only")

    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Open3D is required for --visual-select-candidate") from exc

    geometries = []
    if args.color and args.depth:
        points, colors, _intrinsics, _metadata = rgbd_to_points(
            args.color,
            args.depth,
            args.intrinsics or None,
            z_min_m=args.visual_z_min_m,
            z_max_m=args.visual_z_max_m,
        )
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        geometries.append(pcd)

    for idx, candidate in enumerate(candidates):
        color = tuple(float(v) for v in grasp_palette_color(idx))
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=args.visual_frame_size_m * (1.0 if idx == 0 else 0.75))
        frame.transform(candidate.T_camera_grasp)
        if candidate.source == "graspnet":
            try:
                from graspnetAPI import Grasp

                native = Grasp(
                    float(candidate.score),
                    float(candidate.width),
                    0.02,
                    float(candidate.metadata.get("graspnet_depth", 0.02)),
                    candidate.rotation_matrix,
                    candidate.translation,
                    -1,
                )
                geometries.append(native.to_open3d_geometry(color=color))
                continue
            except Exception:
                pass
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=args.visual_marker_radius_m)
        sphere.paint_uniform_color(color)
        sphere.translate(candidate.translation)
        geometries.extend([frame, sphere])

    o3d.visualization.draw_geometries(
        geometries,
        window_name="zygrasp candidate selection: top1 red, close window then enter rank",
        width=1280,
        height=720,
    )


def visual_select_candidates_if_needed(
    args: argparse.Namespace,
    candidates: list[GraspCandidate],
    round_number: int,
    execution_log: dict,
) -> list[GraspCandidate]:
    if not args.visual_select_candidate:
        return candidates
    if not candidates:
        return candidates

    visible = candidates[: max(1, int(args.visual_select_max_candidates))]
    print("visual_select: Open3D will show candidates; top1/rank 0 is red.")
    for candidate in visible:
        print(
            f"visual_select option rank={candidate.rank} score={candidate.score:.6f} "
            f"width_m={candidate.width:.6f} source={candidate.source}"
        )
    show_candidates_open3d(args, visible)
    choice = input("Enter candidate rank to execute, or press Enter to cancel: ").strip()
    event = {
        "round": round_number,
        "candidate_count": len(candidates),
        "visible_candidate_count": len(visible),
        "choice": choice,
        "selected_rank": None,
        "cancelled": False,
    }
    if choice == "":
        event["cancelled"] = True
        execution_log.setdefault("visual_selection_events", []).append(event)
        print("visual_select: cancelled; no candidate will be executed")
        return []
    try:
        selected_rank = int(choice)
    except ValueError:
        event["cancelled"] = True
        event["error"] = "choice is not an integer rank"
        execution_log.setdefault("visual_selection_events", []).append(event)
        print(f"visual_select: invalid rank {choice!r}; no candidate will be executed")
        return []

    for candidate in candidates:
        if int(candidate.rank) == selected_rank:
            event["selected_rank"] = selected_rank
            execution_log.setdefault("visual_selection_events", []).append(event)
            print(f"visual_select: selected rank={selected_rank}")
            return [candidate]

    event["cancelled"] = True
    event["error"] = "rank not found"
    execution_log.setdefault("visual_selection_events", []).append(event)
    print(f"visual_select: rank {selected_rank} not found; no candidate will be executed")
    return []


def anygrasp_run_metadata(args: argparse.Namespace) -> dict:
    limits = parse_workspace_limits(args.anygrasp_workspace_limits) or list(DEFAULT_WORKSPACE_LIMITS)
    return {
        "sdk_root": args.sdk_root,
        "checkpoint_path": args.checkpoint_path,
        "max_gripper_width": args.max_gripper_width,
        "gripper_height": args.gripper_height,
        "top_down_grasp": args.top_down_grasp,
        "apply_object_mask": not args.no_object_mask,
        "dense_grasp": args.dense_grasp,
        "collision_detection": not args.no_collision_detection,
        "workspace_limits": limits,
    }


def graspnet_run_metadata(args: argparse.Namespace) -> dict:
    return {
        "checkpoint_path": args.graspnet_checkpoint,
        "baseline_root": args.graspnet_root,
        "num_point": args.num_point,
        "num_view": args.num_view,
        "collision_thresh": args.collision_thresh,
        "voxel_size": args.voxel_size,
        "z_min_m": args.graspnet_z_min_m,
        "z_max_m": args.graspnet_z_max_m,
        "foreground_luma_min": args.foreground_luma_min,
        "workspace_outlier_m": args.workspace_outlier_m,
    }


def should_save_generated_candidates(args: argparse.Namespace) -> bool:
    if args.provider == "replay" or args.no_save_candidates:
        return False
    return bool(args.save_candidates or args.provider in {"anygrasp", "graspnet"})


def save_generated_candidates_for_round(
    args: argparse.Namespace,
    candidates: list[GraspCandidate],
    *,
    round_number: int,
    round_log: dict,
    execution_log: dict,
) -> None:
    if not should_save_generated_candidates(args) or not candidates:
        return

    output_dir = Path(args.output_dir)
    round_dir = output_dir / f"closed_loop_round_{round_number:03d}"
    input_paths = _candidate_input_frame_paths(args)
    run_metadata = {
        "mode": "closed_loop",
        "provider": args.provider,
        "round": round_number,
        "observation_source": args.observation_source,
        "execution_log": args.execution_log,
        "anygrasp": anygrasp_run_metadata(args),
        "graspnet": graspnet_run_metadata(args),
    }
    latest_paths = save_candidates(
        candidates,
        output_dir,
        input_frame_paths=input_paths,
        intrinsics_path=args.intrinsics or None,
        run_metadata=run_metadata,
    )
    round_paths = save_candidates(
        candidates,
        round_dir,
        input_frame_paths=input_paths,
        intrinsics_path=args.intrinsics or None,
        run_metadata=run_metadata,
    )
    package = {
        "round": round_number,
        "latest": {
            "top_grasp": str(latest_paths[0]),
            "top_grasps": str(latest_paths[1]),
            "metadata": str(latest_paths[2]),
        },
        "round_dir": {
            "top_grasp": str(round_paths[0]),
            "top_grasps": str(round_paths[1]),
            "metadata": str(round_paths[2]),
        },
    }
    run_id = Path(args.output_dir).name
    output_manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "provider": args.provider,
        "observation_source": args.observation_source,
        "input_run_dir": _current_input_run_dir(args),
        "output_dir": str(output_dir),
        "execution_log": args.execution_log,
        "files": {
            "top_grasp": latest_paths[0].name,
            "top_grasps": latest_paths[1].name,
            "metadata": latest_paths[2].name,
        },
        "round_dir": str(round_dir),
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(output_manifest, f, indent=2)
    package["latest"]["manifest"] = str(output_dir / "manifest.json")
    round_log["generated_candidate_package"] = package
    execution_log.setdefault("generated_candidate_packages", []).append(package)
    execution_log["latest_candidate_package"] = package
    print(f"saved_candidate_package: {package['round_dir']['metadata']}")


def replay_candidate_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    output_dir = Path(args.output_dir)
    candidate = Path(args.candidate_file) if args.candidate_file else output_dir / "top_grasps.npy"
    if not candidate.exists() and not args.candidate_file and (output_dir / "top_grasp.npy").exists():
        candidate = output_dir / "top_grasp.npy"
    metadata = Path(args.metadata_file) if args.metadata_file else output_dir / "top_grasps_metadata.json"
    top_grasp = Path(args.top_grasp_file) if args.top_grasp_file else output_dir / "top_grasp.npy"
    return candidate, metadata, top_grasp


def validate_replay_package_before_execution(
    args: argparse.Namespace,
    *,
    base_source: str,
    tcp_source: str,
    execution_log: dict,
) -> None:
    if args.provider != "replay" or args.skip_replay_validation:
        report = {
            "checked": False,
            "reason": "not replay provider" if args.provider != "replay" else "skipped by --skip-replay-validation",
        }
        execution_log["replay_validation"] = report
        execution_log.setdefault("replay_validations", []).append(report)
        return

    candidate_file, metadata_file, top_grasp_file = replay_candidate_paths(args)
    if tcp_source == "identity_for_dry_run_only":
        T_grasp_tcp_path = None
        allow_identity_tcp_dry_run = True
    else:
        T_grasp_tcp_path = args.T_grasp_tcp or None
        allow_identity_tcp_dry_run = False

    try:
        report = validate_package(
            candidate_file,
            metadata_file,
            top_grasp_file=top_grasp_file,
            package_root=args.package_root,
            check_input_files=args.check_replay_input_files,
            T_base_camera_path=(args.T_base_camera or None) if base_source != "identity_for_dry_run_only" else None,
            T_grasp_tcp_path=T_grasp_tcp_path,
            allow_identity_tcp_dry_run=allow_identity_tcp_dry_run,
            workspace_config=args.workspace_config or None,
            speed_scale=args.speed_scale,
            require_safe_candidate=args.require_replay_safe_candidate,
            max_candidates=max(args.max_attempts, 1) if args.candidate_index < 0 else args.candidate_index + 1,
        )
    except Exception as exc:
        report = {
            "checked": True,
            "ok": False,
            "exception": f"{type(exc).__name__}: {exc}",
        }
        execution_log["replay_validation"] = report
        execution_log.setdefault("replay_validations", []).append(report)
        execution_log["result"] = "replay_validation_failed"
        execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_execution_log(execution_log, args.execution_log)
        raise
    execution_log["replay_validation"] = report
    execution_log.setdefault("replay_validations", []).append(report)
    print(f"replay_validation_ok: {report['ok']}")
    if report.get("safety"):
        safety_report = report["safety"]
        print(f"replay_validation_safe_candidates: {safety_report['safe_candidate_count']}/{safety_report['checked_candidate_count']}")
    if not report["ok"]:
        messages = "; ".join(issue["message"] for issue in report["issues"])
        execution_log["result"] = "replay_validation_failed"
        execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_execution_log(execution_log, args.execution_log)
        raise ValueError(f"replay candidate package validation failed: {messages}")


def build_robot_and_gripper(args: argparse.Namespace, dry_run: bool):
    """按配置创建 AUBO 和夹爪对象。

    plan-only 阶段不会调用这里；dry-run=True 时只打印动作，不打开真实硬件。
    """
    if args.robot_config_obj.backend == "aubo":
        robot = AuboDriver(
            config=AuboConfig(
                ip=args.robot_config_obj.ip,
                port=args.robot_config_obj.port,
                sdk_root=Path(args.robot_config_obj.sdk_root),
                linear_speed_m_s=args.robot_config_obj.base_linear_speed_m_s * args.speed_scale,
            ),
            dry_run=dry_run,
        )
    else:
        robot = RobotDriverStub(dry_run=dry_run)
    gripper = InspireSerialGripper(
        port=args.gripper_config_obj.port,
        baudrate=args.gripper_config_obj.baudrate,
        gripper_id=args.gripper_config_obj.gripper_id,
        dry_run=dry_run,
    )
    return robot, gripper


def execute_attempt(
    robot,
    gripper,
    path,
    candidate: GraspCandidate,
    args: argparse.Namespace,
    attempt_log: dict,
    execution_log: dict,
) -> None:
    """执行单个候选抓取路径。

    根据 --execution-stage 决定停在哪一步：
    pre-grasp/approach/empty-path 用于现场逐步确认安全；full 才会闭合夹爪。
    """
    print_state(State.PLAN_PRE_GRASP)
    execution_log["states"].append(State.PLAN_PRE_GRASP.value)
    attempt_log.setdefault("actions", [])
    attempt_log["execution_stage"] = args.execution_stage
    for label, pose in path.as_labeled_steps():
        print_pose(label, pose)

    print_state(State.MOVE_PRE_GRASP)
    execution_log["states"].append(State.MOVE_PRE_GRASP.value)
    attempt_log["actions"].append({"state": State.MOVE_PRE_GRASP.value, "target": "pre-grasp"})
    robot.move_linear(path.pre_grasp, "pre-grasp")
    if args.execution_stage == "pre-grasp":
        attempt_log["stage_stop"] = "pre-grasp"
        return False

    if args.execution_stage == "full":
        attempt_log["actions"].append({"state": State.MOVE_PRE_GRASP.value, "gripper": "open", "speed": args.gripper_config_obj.speed})
        gripper.open(speed=args.gripper_config_obj.speed)

    print_state(State.MOVE_GRASP)
    execution_log["states"].append(State.MOVE_GRASP.value)
    attempt_log["actions"].append({"state": State.MOVE_GRASP.value, "target": "grasp"})
    robot.move_linear(path.grasp, "grasp")
    if args.execution_stage == "approach":
        print_state(State.SAFE_RETREAT)
        execution_log["states"].append(State.SAFE_RETREAT.value)
        attempt_log["actions"].append({"state": State.SAFE_RETREAT.value, "target": "retreat"})
        robot.move_linear(path.retreat, "retreat")
        attempt_log["stage_stop"] = "approach"
        return False

    if args.execution_stage == "empty-path":
        print_state(State.LIFT)
        execution_log["states"].append(State.LIFT.value)
        attempt_log["actions"].append({"state": State.LIFT.value, "target": "lift"})
        robot.move_linear(path.lift, "lift")
        print_state(State.SAFE_RETREAT)
        execution_log["states"].append(State.SAFE_RETREAT.value)
        attempt_log["actions"].append({"state": State.SAFE_RETREAT.value, "target": "retreat"})
        robot.move_linear(path.retreat, "retreat")
        attempt_log["stage_stop"] = "empty-path"
        return False

    print_state(State.CLOSE_GRIPPER)
    execution_log["states"].append(State.CLOSE_GRIPPER.value)
    target = width_to_gripper_position(candidate.width, args.gripper_config_obj.max_width_m)
    print(f"candidate_width_m={candidate.width:.6f} -> gripper_target={target}")
    close_action = {
        "state": State.CLOSE_GRIPPER.value,
        "close_mode": args.gripper_close_mode,
        "gripper_target": target,
        "speed": args.gripper_config_obj.speed,
        "power": args.gripper_power,
        "settle_s": args.gripper_settle_s,
    }
    attempt_log["actions"].append(close_action)
    if args.gripper_close_mode == "target":
        gripper.move_to(target)
    elif args.gripper_close_mode == "min":
        gripper.close(speed=args.gripper_config_obj.speed, power=args.gripper_power, hold=False)
    elif args.gripper_close_mode == "hold":
        gripper.close(speed=args.gripper_config_obj.speed, power=args.gripper_power, hold=True)
    else:
        raise ValueError(f"unsupported gripper close mode: {args.gripper_close_mode}")
    if args.gripper_settle_s > 0:
        time.sleep(args.gripper_settle_s)

    print_state(State.LIFT)
    execution_log["states"].append(State.LIFT.value)
    attempt_log["actions"].append({"state": State.LIFT.value, "target": "lift"})
    robot.move_linear(path.lift, "lift")
    return True


def width_to_gripper_position(width_m: float, max_width_m: float) -> int:
    max_width = max(float(max_width_m), 1e-6)
    alpha = max(0.0, min(1.0, float(width_m) / max_width))
    return int(round(alpha * 1000))


def run(args: argparse.Namespace) -> int:
    """闭环主循环。

    这里串起观测、推理、候选排序、坐标变换、安全检查、执行和验证。
    返回 0 表示成功或阶段完成，返回 2 表示候选用完仍失败。
    """
    print_state(State.INIT)
    dry_run = not args.execute
    execution_log = {
        "schema_version": 1,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "provider": args.provider,
        "observation_source": args.observation_source,
        "output_dir": args.output_dir,
        "capture_dir": args.capture_dir,
        "states": [State.INIT.value],
        "attempts": [],
        "failures": [],
        "result": "running",
    }
    if args.execute and not args.confirm_real_hardware:
        raise ValueError("--execute requires --confirm-real-hardware")
    if args.execute and not args.confirm_calibration:
        raise ValueError("--execute requires --confirm-calibration after onsite T_base_camera validation")
    if args.execute and not args.confirm_tcp:
        raise ValueError("--execute requires --confirm-tcp after real T_grasp_tcp calibration")
    if args.dry_run and args.execute:
        raise ValueError("choose either --dry-run or --execute, not both")
    if args.max_inference_rounds < 1:
        raise ValueError("--max-inference-rounds must be >= 1")
    if args.execute and args.provider == "mock":
        raise ValueError("--execute requires real candidates; use --provider anygrasp, graspnet, or replay")
    if args.execute and args.execution_stage == "full" and args.verifier == "mock":
        raise ValueError("--execute requires a real verifier; use --verifier manual or another non-mock verifier")
    if args.execution_stage != "full" and args.verifier != "mock":
        raise ValueError("--execution-stage before full must use --verifier mock because no grasp success is attempted")

    robot_config = load_robot_config(args.robot_config)
    gripper_config = load_gripper_config(args.gripper_config)
    args.robot_config_obj, args.gripper_config_obj = apply_cli_overrides(args, robot_config, gripper_config)

    safety = load_safety_config(args.workspace_config or None)
    check_speed_scale(args.speed_scale, safety).require_ok()

    T_base_camera, base_source = load_transform_or_identity(
        args.T_base_camera,
        "T_base_camera",
        allow_identity=not args.execute,
    )
    T_grasp_tcp, tcp_source = load_transform_or_identity(
        args.T_grasp_tcp,
        "T_grasp_tcp",
        allow_identity=not args.execute,
    )
    if args.execute and "identity_for_dry_run_only" in {base_source, tcp_source}:
        raise ValueError("identity dry-run transforms are forbidden with --execute")
    if args.execute and args.skip_replay_validation and args.provider == "replay":
        raise ValueError("--skip-replay-validation is forbidden with --execute")

    print(f"dry_run: {dry_run}")
    print(f"T_base_camera source: {base_source}")
    print(f"T_grasp_tcp source: {tcp_source}")
    print(f"workspace_bounds: {safety.workspace_bounds}")
    print(f"minimum_tcp_height_m: {safety.minimum_tcp_height_m}")
    print(f"execution_log_path: {args.execution_log}")
    execution_log.update(
        {
            "T_base_camera_source": base_source,
            "T_grasp_tcp_source": tcp_source,
            "workspace_bounds": list(safety.workspace_bounds),
            "minimum_tcp_height_m": safety.minimum_tcp_height_m,
            "tcp_z_axis_min_dot_base_z": safety.tcp_z_axis_min_dot_base_z,
            "tcp_z_axis_max_dot_base_z": safety.tcp_z_axis_max_dot_base_z,
            "speed_scale": args.speed_scale,
            "max_attempts": args.max_attempts,
            "max_inference_rounds": args.max_inference_rounds,
            "execution_stage": args.execution_stage,
            "candidate_io": {
                "candidate_file": args.candidate_file,
                "top_grasp_file": args.top_grasp_file,
                "metadata_file": args.metadata_file,
                "save_candidates": should_save_generated_candidates(args),
            },
            "anygrasp": anygrasp_run_metadata(args),
            "graspnet": graspnet_run_metadata(args),
            "robot_config": {
                "backend": args.robot_config_obj.backend,
                "ip": args.robot_config_obj.ip,
                "port": args.robot_config_obj.port,
                "sdk_root": args.robot_config_obj.sdk_root,
                "base_linear_speed_m_s": args.robot_config_obj.base_linear_speed_m_s,
                "source": args.robot_config,
            },
            "gripper_config": {
                "port": args.gripper_config_obj.port,
                "baudrate": args.gripper_config_obj.baudrate,
                "gripper_id": args.gripper_config_obj.gripper_id,
                "speed": args.gripper_config_obj.speed,
                "power": args.gripper_power,
                "close_mode": args.gripper_close_mode,
                "settle_s": args.gripper_settle_s,
                "max_width_m": args.gripper_config_obj.max_width_m,
                "source": args.gripper_config,
            },
            "verifier_config": {
                "name": args.verifier,
                "composite_verifiers": args.composite_verifiers,
                "gripper_min_opening_raw": args.gripper_state_min_opening_raw,
                "gripper_min_power_raw": args.gripper_state_min_power_raw,
                "gripper_success_statuses": args.gripper_state_success_statuses,
                "vision_roi": args.vision_roi,
                "vision_depth_delta_raw": args.vision_depth_delta_raw,
                "vision_color_delta_raw": args.vision_color_delta_raw,
                "vision_min_changed_pixels": args.vision_min_changed_pixels,
                "vision_min_changed_ratio": args.vision_min_changed_ratio,
                "vision_capture_after": args.vision_capture_after,
            },
        }
    )

    robot = None
    gripper = None
    verifier = build_verifier(
        args.verifier,
        args.mock_verifier_outcomes,
        args.composite_verifiers,
        gripper_min_opening_raw=args.gripper_state_min_opening_raw,
        gripper_min_power_raw=args.gripper_state_min_power_raw,
        gripper_success_statuses=args.gripper_state_success_statuses,
        vision_before_color_path=args.vision_before_color or args.color,
        vision_before_depth_path=args.vision_before_depth or args.depth,
        vision_after_color_path=args.vision_after_color,
        vision_after_depth_path=args.vision_after_depth,
        vision_roi=args.vision_roi,
        vision_depth_delta_raw=args.vision_depth_delta_raw,
        vision_color_delta_raw=args.vision_color_delta_raw,
        vision_min_changed_pixels=args.vision_min_changed_pixels,
        vision_min_changed_ratio=args.vision_min_changed_ratio,
    )

    failures: list[str] = []
    attempts = 0
    try:
        for round_index in range(args.max_inference_rounds):
            if attempts >= args.max_attempts:
                break
            round_number = round_index + 1
            round_log = {
                "round": round_number,
                "provider": args.provider,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "attempts_before_round": attempts,
                "result": "running",
            }
            execution_log.setdefault("inference_rounds", []).append(round_log)

            print_state(State.LOAD_OBSERVATION)
            execution_log["states"].append(State.LOAD_OBSERVATION.value)
            print(f"inference_round: {round_number}/{args.max_inference_rounds}")
            print(f"provider: {args.provider}")
            use_example_observation(args, round_number, execution_log)
            capture_observation_if_needed(args, round_number, execution_log)
            print(f"color: {args.color or '(none)'}")
            print(f"depth: {args.depth or '(none)'}")
            verifier.prepare_attempt(
                before_color_path=args.vision_before_color or args.color,
                before_depth_path=args.vision_before_depth or args.depth,
                after_color_path=args.vision_after_color,
                after_depth_path=args.vision_after_depth,
            )

            print_state(State.INFER_OR_LOAD_CANDIDATES)
            execution_log["states"].append(State.INFER_OR_LOAD_CANDIDATES.value)
            validate_replay_package_before_execution(
                args,
                base_source=base_source,
                tcp_source=tcp_source,
                execution_log=execution_log,
            )
            candidates = sort_candidates(load_or_predict_candidates(args))
            round_log["raw_candidate_count"] = len(candidates)
            save_generated_candidates_for_round(
                args,
                candidates,
                round_number=round_number,
                round_log=round_log,
                execution_log=execution_log,
            )
            if args.candidate_index >= 0:
                if args.candidate_index >= len(candidates):
                    raise IndexError(f"--candidate-index {args.candidate_index} out of range for {len(candidates)} candidates")
                candidates = [candidates[args.candidate_index]]
            print(f"candidate_count: {len(candidates)}")
            round_log["candidate_count"] = len(candidates)
            candidates = visual_select_candidates_if_needed(args, candidates, round_number, execution_log)
            round_log["selected_candidate_count"] = len(candidates)
            if not candidates:
                round_log["result"] = "visual_selection_cancelled"
                round_log["attempts_after_round"] = attempts
                round_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                execution_log["result"] = "visual_selection_cancelled"
                execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                write_execution_log(execution_log, args.execution_log)
                return 2

            for candidate in candidates:
                if attempts >= args.max_attempts:
                    round_log["result"] = "max_attempts_reached"
                    break
                print_state(State.FILTER_AND_SELECT_GRASP)
                execution_log["states"].append(State.FILTER_AND_SELECT_GRASP.value)
                print(f"candidate rank={candidate.rank} score={candidate.score:.6f} width_m={candidate.width:.6f}")
                attempt_log = {
                    "inference_round": round_number,
                    "candidate_rank": candidate.rank,
                    "candidate_score": candidate.score,
                    "candidate_width_m": candidate.width,
                    "candidate_source": candidate.source,
                    "collision_free": candidate.collision_free,
                }
                if candidate.collision_free is False:
                    reason = f"round {round_number} rank {candidate.rank}: collision_free is False"
                    print(f"skip: {reason}")
                    failures.append(reason)
                    execution_log["failures"].append(reason)
                    attempt_log["result"] = "skipped"
                    attempt_log["reason"] = reason
                    execution_log["attempts"].append(attempt_log)
                    continue

                print_state(State.TRANSFORM_TO_BASE_TCP)
                execution_log["states"].append(State.TRANSFORM_TO_BASE_TCP.value)
                T_base_tcp = T_base_camera @ candidate.T_camera_grasp @ T_grasp_tcp
                print_pose("T_base_tcp", T_base_tcp)
                attempt_log["T_camera_grasp"] = pose_metadata(candidate.T_camera_grasp)
                attempt_log["T_base_tcp"] = pose_metadata(T_base_tcp)

                print_state(State.SAFETY_CHECK)
                execution_log["states"].append(State.SAFETY_CHECK.value)
                path = plan_path(T_base_tcp, safety)
                safety_result = check_path_safety(path, safety)
                attempt_log["planned_path"] = {label: pose_metadata(pose) for label, pose in path.as_labeled_steps()}
                attempt_log["safety"] = {"ok": safety_result.ok, "reasons": list(safety_result.reasons)}
                if not safety_result.ok:
                    reason = f"round {round_number} rank {candidate.rank}: safety failed: {'; '.join(safety_result.reasons)}"
                    print(reason)
                    failures.append(reason)
                    execution_log["failures"].append(reason)
                    attempt_log["result"] = "rejected_by_safety"
                    attempt_log["reason"] = reason
                    execution_log["attempts"].append(attempt_log)
                    continue
                print("safety: ok")

                attempts += 1
                if args.execution_stage == "plan-only":
                    print("execution_stage=plan-only; robot/gripper construction and motion skipped")
                    attempt_log["execution_stage"] = args.execution_stage
                    attempt_log["result"] = "stage_complete"
                    attempt_log["stage_stop"] = "plan-only"
                    execution_log["attempts"].append(attempt_log)
                    round_log["result"] = "stage_complete"
                    round_log["attempts_after_round"] = attempts
                    round_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                    execution_log["result"] = "stage_complete"
                    execution_log["stage_completion"] = {
                        "stage": args.execution_stage,
                        "inference_round": round_number,
                        "candidate_rank": candidate.rank,
                        "attempt_index": attempts,
                        "robot_gripper_constructed": False,
                    }
                    execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                    write_execution_log(execution_log, args.execution_log)
                    return 0
                if robot is None or gripper is None:
                    robot, gripper = build_robot_and_gripper(args, dry_run=dry_run)
                    robot.connect()
                    verifier.attach_gripper(gripper)
                should_verify = execute_attempt(robot, gripper, path, candidate, args, attempt_log, execution_log)
                if not should_verify:
                    attempt_log["result"] = "stage_complete"
                    execution_log["attempts"].append(attempt_log)
                    round_log["result"] = "stage_complete"
                    round_log["attempts_after_round"] = attempts
                    round_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                    execution_log["result"] = "stage_complete"
                    execution_log["stage_completion"] = {
                        "stage": args.execution_stage,
                        "inference_round": round_number,
                        "candidate_rank": candidate.rank,
                        "attempt_index": attempts,
                        "robot_gripper_constructed": True,
                    }
                    execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                    write_execution_log(execution_log, args.execution_log)
                    return 0

                print_state(State.VERIFY_SUCCESS)
                execution_log["states"].append(State.VERIFY_SUCCESS.value)
                verifier.prepare_attempt(
                    capture_after=lambda attempt_index=attempts: capture_verification_frame_if_needed(args, attempt_index, execution_log)
                )
                result = verifier.verify()
                print(f"verification: success={result.success} reason={result.reason}")
                attempt_log["verification"] = {"success": result.success, "reason": result.reason}
                if result.details is not None:
                    attempt_log["verification"]["details"] = result.details
                if result.success:
                    print_state(State.SUCCESS)
                    print(f"succeeded with candidate rank={candidate.rank} after attempts={attempts}")
                    print_state(State.FINISH)
                    execution_log["states"].extend([State.SUCCESS.value, State.FINISH.value])
                    attempt_log["result"] = "success"
                    execution_log["attempts"].append(attempt_log)
                    round_log["result"] = "success"
                    round_log["attempts_after_round"] = attempts
                    round_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                    execution_log["result"] = "success"
                    execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
                    write_execution_log(execution_log, args.execution_log)
                    return 0

                failure = f"round {round_number} rank {candidate.rank}: verifier failed: {result.reason}"
                failures.append(failure)
                execution_log["failures"].append(failure)
                attempt_log["result"] = "verification_failed"
                attempt_log["reason"] = failure
                execution_log["attempts"].append(attempt_log)
                print_state(State.SAFE_RETREAT)
                execution_log["states"].append(State.SAFE_RETREAT.value)
                robot.move_linear(path.retreat, "retreat")
                print_state(State.RETRY)
                execution_log["states"].append(State.RETRY.value)

            if round_log["result"] == "running":
                round_log["result"] = "exhausted_without_success"
            round_log["attempts_after_round"] = attempts
            round_log["finished_at"] = datetime.now(timezone.utc).isoformat()
            if attempts >= args.max_attempts:
                break
            if round_number < args.max_inference_rounds:
                print_state(State.RETRY)
                execution_log["states"].append(State.RETRY.value)
                transition = f"inference round {round_number} exhausted; starting inference round {round_number + 1}"
                print(transition)
                execution_log.setdefault("round_transitions", []).append(transition)
    except Exception as exc:
        failure = f"exception: {type(exc).__name__}: {exc}"
        failures.append(failure)
        execution_log["failures"].append(failure)
        if execution_log.get("result") == "running":
            execution_log["result"] = "exception"
        if robot is not None:
            try:
                robot.stop()
                execution_log["robot_stop_called"] = True
            except Exception as stop_exc:
                execution_log["robot_stop_error"] = f"{type(stop_exc).__name__}: {stop_exc}"
        execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_execution_log(execution_log, args.execution_log)
        raise

    print_state(State.FINISH)
    print(f"closed-loop ended without success after attempts={attempts}")
    for failure in failures:
        print(f"failure: {failure}")
    execution_log["states"].append(State.FINISH.value)
    execution_log["result"] = "failed"
    execution_log["finished_at"] = datetime.now(timezone.utc).isoformat()
    write_execution_log(execution_log, args.execution_log)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Closed-loop grasp state machine. Default is dry-run.")
    # 参数分组提示：
    # 1. 输入/候选：--provider, --observation-source, --color, --depth, --candidate-file
    # 2. 标定：--T-base-camera, --T-grasp-tcp
    # 3. 执行安全：--dry-run, --execute, --confirm-*
    # 4. 现场分阶段：--execution-stage
    # 5. 硬件配置：--robot-config, --gripper-config, --aubo-*, --gripper-*
    # 6. AnyGrasp：--sdk-root, --checkpoint-path, --anygrasp-workspace-limits
    parser.add_argument("--provider", choices=["anygrasp", "graspnet", "replay", "mock"], default="mock")
    parser.add_argument("--candidate-file", default="", help="Replay top_grasp.npy/top_grasps.npy.")
    parser.add_argument("--top-grasp-file", default="", help="Replay top_grasp.npy for package validation.")
    parser.add_argument("--metadata-file", default="")
    parser.add_argument("--package-root", default=".", help="Base path used to validate relative input-frame paths in replay metadata.")
    parser.add_argument("--skip-replay-validation", action="store_true", help="Skip replay candidate package validation. Forbidden with --execute.")
    parser.add_argument("--check-replay-input-files", action="store_true", help="Require input_frame_paths in replay metadata to exist.")
    parser.add_argument(
        "--require-replay-safe-candidate",
        action="store_true",
        default=True,
        help="Require at least one replay candidate to pass transform and path safety before execution planning.",
    )
    parser.add_argument(
        "--no-require-replay-safe-candidate",
        action="store_false",
        dest="require_replay_safe_candidate",
        help="Validate replay package format only; do not require a currently safe candidate.",
    )
    parser.add_argument("--output-dir", default="output/grasp_runs")
    parser.add_argument("--color", default="")
    parser.add_argument("--depth", default="")
    parser.add_argument("--points", default="")
    parser.add_argument("--intrinsics", default="")
    parser.add_argument("--observation-source", choices=["files", "realsense", "example"], default="files")
    parser.add_argument("--capture-dir", default="input/realsense_runs")
    parser.add_argument("--capture-index", type=int, default=0)
    parser.add_argument("--color-width", type=int, default=1280)
    parser.add_argument("--color-height", type=int, default=720)
    parser.add_argument("--depth-width", type=int, default=640)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--no-align", action="store_true", help="Disable RealSense depth-to-color alignment.")
    parser.add_argument("--T-base-camera", default="calibration/T_base_camera.npy")
    parser.add_argument("--T-grasp-tcp", default="")
    parser.add_argument("--dry-run", action="store_true", default=False, help="Explicitly keep dry-run mode. This is also the default unless --execute is used.")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-real-hardware", action="store_true")
    parser.add_argument("--confirm-calibration", action="store_true", help="Required with --execute after onsite T_base_camera validation.")
    parser.add_argument("--confirm-tcp", action="store_true", help="Required with --execute after real T_grasp_tcp calibration.")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--max-inference-rounds",
        type=int,
        default=1,
        help="Maximum observation/inference rounds. Values above 1 re-run the provider after candidates are exhausted.",
    )
    parser.add_argument("--candidate-index", type=int, default=-1)
    parser.add_argument("--save-candidates", action="store_true", help="Save generated non-replay candidates to --output-dir and per-round subdirectories.")
    parser.add_argument("--no-save-candidates", action="store_true", help="Disable automatic candidate saving for generated AnyGrasp candidates.")
    parser.add_argument(
        "--execution-stage",
        choices=["plan-only", "pre-grasp", "approach", "empty-path", "full"],
        default="full",
        help="Limit execution for onsite bringup. Only full closes the gripper and verifies grasp success.",
    )
    parser.add_argument("--speed-scale", type=float, default=0.20)
    parser.add_argument("--workspace-config", default="config/grasp_safety.yaml")
    parser.add_argument("--execution-log", default="output/closed_loop_execution_log.json")
    parser.add_argument("--verifier", choices=["mock", "manual", "gripper_state", "vision", "composite"], default="mock")
    parser.add_argument("--mock-verifier-outcomes", default="success")
    parser.add_argument("--composite-verifiers", default="", help="Comma separated child verifiers for --verifier composite. Default: manual,gripper_state.")
    parser.add_argument("--robot-config", default="config/robot.yaml")
    parser.add_argument("--gripper-config", default="config/gripper.yaml")
    parser.add_argument("--robot", choices=["aubo", "stub"], default=None)
    parser.add_argument("--aubo-ip", default="")
    parser.add_argument("--aubo-port", type=int, default=None)
    parser.add_argument("--aubo-sdk-root", default="")
    parser.add_argument("--gripper-port", default="")
    parser.add_argument("--gripper-baudrate", type=int, default=None)
    parser.add_argument("--gripper-id", type=int, default=None)
    parser.add_argument("--gripper-speed", type=int, default=None)
    parser.add_argument("--gripper-power", type=int, default=400, help="EG2-4C close/hold force command, 50-1000.")
    parser.add_argument("--gripper-close-mode", choices=["target", "min", "hold"], default="target")
    parser.add_argument("--gripper-settle-s", type=float, default=0.0, help="Seconds to wait after closing before lift.")
    parser.add_argument("--gripper-max-width-m", type=float, default=None)
    parser.add_argument("--gripper-state-min-opening-raw", type=int, default=20)
    parser.add_argument("--gripper-state-min-power-raw", type=int, default=0)
    parser.add_argument(
        "--gripper-state-success-statuses",
        default="6,force_control_stop",
        help="Comma separated motion status numbers/names considered contact success.",
    )
    parser.add_argument("--vision-before-color", default="", help="Optional pre-grasp color frame for vision verifier.")
    parser.add_argument("--vision-before-depth", default="", help="Optional pre-grasp depth frame for vision verifier.")
    parser.add_argument("--vision-after-color", default="", help="Optional post-grasp color frame for vision verifier.")
    parser.add_argument("--vision-after-depth", default="", help="Optional post-grasp depth frame for vision verifier.")
    parser.add_argument("--vision-capture-after", action="store_true", help="Capture a post-grasp RealSense frame for vision verification.")
    parser.add_argument("--vision-capture-index", type=int, default=100000, help="Start index for post-grasp verification captures.")
    parser.add_argument("--vision-roi", default="", help="Optional x,y,w,h ROI for vision verifier.")
    parser.add_argument("--vision-depth-delta-raw", type=float, default=30.0, help="Depth raw-unit change threshold for vision verifier.")
    parser.add_argument("--vision-color-delta-raw", type=float, default=35.0, help="Mean RGB raw-unit change threshold for vision verifier.")
    parser.add_argument("--vision-min-changed-pixels", type=int, default=500)
    parser.add_argument("--vision-min-changed-ratio", type=float, default=0.002)
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--top-down-grasp", action="store_true")
    parser.add_argument("--max-gripper-width", type=float, default=0.10)
    parser.add_argument("--gripper-height", type=float, default=0.03)
    parser.add_argument("--anygrasp-workspace-limits", default="", help="AnyGrasp lims: xmin,xmax,ymin,ymax,zmin,zmax in camera frame meters.")
    parser.add_argument("--no-object-mask", action="store_true", help="Pass apply_object_mask=False to official AnyGrasp.")
    parser.add_argument("--dense-grasp", action="store_true", help="Pass dense_grasp=True to official AnyGrasp.")
    parser.add_argument("--no-collision-detection", action="store_true", help="Pass collision_detection=False to official AnyGrasp.")
    parser.add_argument("--graspnet-checkpoint", default="checkpoints/graspnet-baseline/checkpoint-rs.tar")
    parser.add_argument("--graspnet-root", default="third_party/graspnet-baseline")
    parser.add_argument("--num-point", type=int, default=20000)
    parser.add_argument("--num-view", type=int, default=300)
    parser.add_argument("--collision-thresh", type=float, default=0.01)
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--graspnet-z-min-m", type=float, default=0.05)
    parser.add_argument("--graspnet-z-max-m", type=float, default=1.2)
    parser.add_argument("--foreground-luma-min", type=float, default=0.24)
    parser.add_argument("--workspace-outlier-m", type=float, default=0.02)
    parser.add_argument("--visual-select-candidate", action="store_true", help="Show top candidates in Open3D and ask for a rank before execution.")
    parser.add_argument("--visual-select-max-candidates", type=int, default=5)
    parser.add_argument("--visual-z-min-m", type=float, default=0.05)
    parser.add_argument("--visual-z-max-m", type=float, default=1.2)
    parser.add_argument("--visual-frame-size-m", type=float, default=0.05)
    parser.add_argument("--visual-marker-radius-m", type=float, default=0.01)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
