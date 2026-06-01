"""AnyGrasp SDK provider wrapper.

中文导览：
    这个文件负责“选取抓取位姿”。

    输入：
        color 图像、depth 图像、相机内参 intrinsics。

    处理：
        1. 用 rgbd_utils.rgbd_to_points 把 RGB-D 转成 AnyGrasp 需要的 points/colors。
        2. 加载官方 AnyGrasp SDK 的 gsnet.so、lib_cxx.so、checkpoint、license。
        3. 调 anygrasp.get_grasp(...) 得到一组 6D 抓取候选。
        4. 对候选做 nms/sort_by_score，转换成项目内的 GraspCandidate。

    输出：
        list[GraspCandidate]，里面最重要的是：
            T_camera_grasp: 抓取位姿，坐标系在相机下。
            width:          AnyGrasp 预测的夹爪开口宽度，单位 m。
            score:          抓取分数，越大越优先。

    最常调的参数：
        --sdk-root:
            AnyGrasp SDK 根目录，默认 third_party/anygrasp_sdk。
        --checkpoint-path:
            detection checkpoint，默认 grasp_detection/log/checkpoint_detection.tar。
        --max-gripper-width:
            夹爪最大宽度，默认 0.10 m，会传给 AnyGrasp。
        --gripper-height:
            夹爪高度模型参数，默认 0.03 m。
        --top-down-grasp:
            优先/限制顶抓模式，适合桌面抓取调试。
        --anygrasp-workspace-limits:
            相机坐标系裁剪范围 xmin,xmax,ymin,ymax,zmin,zmax，单位 m。
            现场候选太少或抓偏时，通常先调这个。
        --no-object-mask / --dense-grasp / --no-collision-detection:
            AnyGrasp 调试开关，建议先保持默认。

This module intentionally refuses to fake AnyGrasp output. It only attempts
to use the official SDK entry point once the binary module can be imported.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from pathlib import Path
import importlib.machinery
import os
import sys
from types import SimpleNamespace

import numpy as np

from grasp_types import GraspCandidate, sort_candidates
from providers.base import GraspProvider
from rgbd_utils import rgbd_to_points

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SDK_ROOT = PROJECT_ROOT / "third_party" / "anygrasp_sdk"
DEFAULT_CHECKPOINT_PATH = DEFAULT_SDK_ROOT / "grasp_detection" / "log" / "checkpoint_detection.tar"
DEFAULT_WORKSPACE_LIMITS = [-0.19, 0.12, 0.02, 0.15, 0.0, 1.0]


class AnyGraspUnavailableError(RuntimeError):
    """Raised when the official SDK cannot run in the current environment."""


def select_python_extension_binary(
    current_binary: Path,
    versions_dir: Path,
    extension_suffixes: list[str] | tuple[str, ...] | None = None,
) -> Path:
    """Pick the SDK binary matching the current Python ABI when available."""

    suffixes = list(extension_suffixes or importlib.machinery.EXTENSION_SUFFIXES)
    module_name = current_binary.stem
    for suffix in suffixes:
        if suffix == ".so":
            continue
        candidate = versions_dir / f"{module_name}{suffix}"
        if candidate.exists():
            return candidate
    return current_binary


def _clear_loaded_gsnet_modules() -> None:
    for name in list(sys.modules):
        if name == "gsnet" or name.startswith("gsnet."):
            sys.modules.pop(name, None)


def parse_workspace_limits(value: str | list[float] | tuple[float, ...] | None) -> list[float] | None:
    """Parse AnyGrasp lims as xmin,xmax,ymin,ymax,zmin,zmax.

    这 6 个数是相机坐标系下的裁剪盒，单位 m。范围太窄会漏掉物体，
    范围太宽会把背景也送进 AnyGrasp，候选可能更杂。
    """
    if value is None or value == "":
        return None
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").split(",") if part.strip()]
        limits = [float(part) for part in parts]
    else:
        limits = [float(part) for part in value]
    if len(limits) != 6:
        raise ValueError("--anygrasp-workspace-limits must contain 6 comma-separated numbers")
    xmin, xmax, ymin, ymax, zmin, zmax = limits
    if not (xmin < xmax and ymin < ymax and zmin < zmax):
        raise ValueError("--anygrasp-workspace-limits must satisfy min < max for x/y/z")
    return limits


def classify_import_blocker(sdk_root: Path, detection_dir: Path) -> str:
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    gsnet_binary = select_python_extension_binary(detection_dir / "gsnet.so", detection_dir / "gsnet_versions", suffixes)
    if gsnet_binary.exists() and all(not gsnet_binary.name.endswith(suffix) for suffix in suffixes):
        return (
            "D/H: gsnet.so exists but this Python cannot import its extension suffix. "
            f"Current suffixes are {suffixes}; official SDK binary is Linux .so."
        )
    if not gsnet_binary.exists():
        return f"D: gsnet SDK binary is missing: {gsnet_binary}"
    lib_cxx = select_python_extension_binary(
        detection_dir / "lib_cxx.so",
        sdk_root / "license_registration" / "lib_cxx_versions",
        suffixes,
    )
    if not lib_cxx.exists():
        return f"D: lib_cxx SDK binary is missing: {lib_cxx}"
    if not (detection_dir / "license" / "licenseCfg.json").exists():
        return "B: license/licenseCfg.json is missing under grasp_detection."
    if not (sdk_root / "pointnet2").exists():
        return "F: pointnet2 source directory is missing."
    return "I: AnyGrasp SDK import failed for an unclassified reason."


class AnyGraspProvider(GraspProvider):
    name = "anygrasp"

    def __init__(
        self,
        sdk_root: str | Path = DEFAULT_SDK_ROOT,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
        max_gripper_width: float = 0.10,
        gripper_height: float = 0.03,
        top_down_grasp: bool = False,
        apply_object_mask: bool = True,
        dense_grasp: bool = False,
        collision_detection: bool = True,
        workspace_limits: list[float] | None = None,
    ):
        # 这些参数基本都从 run_closed_loop_grasp.py 的 CLI 传进来。
        # 真正影响候选质量的，通常是 workspace_limits、top_down_grasp、
        # max_gripper_width 和 collision_detection。
        self.sdk_root = Path(sdk_root).resolve()
        self.detection_dir = self.sdk_root / "grasp_detection"
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.max_gripper_width = max(0.0, min(0.10, float(max_gripper_width)))
        self.gripper_height = float(gripper_height)
        self.top_down_grasp = bool(top_down_grasp)
        self.apply_object_mask = bool(apply_object_mask)
        self.dense_grasp = bool(dense_grasp)
        self.collision_detection = bool(collision_detection)
        self.workspace_limits = parse_workspace_limits(workspace_limits) or list(DEFAULT_WORKSPACE_LIMITS)

    def _build_cfgs(self) -> SimpleNamespace:
        return SimpleNamespace(
            checkpoint_path=str(self.checkpoint_path),
            max_gripper_width=self.max_gripper_width,
            gripper_height=self.gripper_height,
            top_down_grasp=self.top_down_grasp,
            debug=False,
        )

    def _sdk_paths(self) -> list[Path]:
        return [
            self.detection_dir,
            self.sdk_root / "pointnet2",
            PROJECT_ROOT / "third_party" / "graspnetAPI",
        ]

    def _gsnet_binary_path(self) -> Path:
        return self.detection_dir / "gsnet.so"

    def _lib_cxx_binary_path(self) -> Path:
        return self.detection_dir / "lib_cxx.so"

    def _ensure_sdk_inputs(self) -> None:
        if not self.sdk_root.exists():
            raise AnyGraspUnavailableError(f"A: official SDK not found: {self.sdk_root}")
        if not self.checkpoint_path.exists():
            raise AnyGraspUnavailableError(f"C: detection checkpoint not found: {self.checkpoint_path}")

    @contextmanager
    def _sdk_runtime_context(self):
        """临时切到官方 SDK 的运行环境。

        官方 AnyGrasp 的二进制模块依赖工作目录、sys.path 和 lib_cxx.so。
        这里进入时设置环境，退出时恢复，避免污染项目其他代码。
        """
        self._ensure_sdk_inputs()
        old_path = list(sys.path)
        old_cwd = Path.cwd()
        try:
            for path in self._sdk_paths():
                if path.exists():
                    path_str = str(path.resolve())
                    if path_str not in sys.path:
                        sys.path.insert(0, path_str)
            lib_cxx = self._lib_cxx_binary_path()
            if lib_cxx.exists():
                ctypes.CDLL(str(lib_cxx), mode=getattr(ctypes, "RTLD_GLOBAL", 0))
            os.chdir(self.detection_dir)
        except Exception as exc:
            blocker = classify_import_blocker(self.sdk_root, self.detection_dir)
            raise AnyGraspUnavailableError(f"{blocker}; original error: {type(exc).__name__}: {exc}") from exc
        try:
            yield
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_path

    def _import_anygrasp_class(self):
        gsnet_py = self.detection_dir / "gsnet.py"
        if gsnet_py.exists():
            _clear_loaded_gsnet_modules()
            import importlib.util

            try:
                spec = importlib.util.spec_from_file_location("gsnet", gsnet_py)
                if spec is None or spec.loader is None:
                    raise ImportError(f"cannot build import spec for {gsnet_py}")
                module = importlib.util.module_from_spec(spec)
                sys.modules["gsnet"] = module
                spec.loader.exec_module(module)
                return module.AnyGrasp
            except Exception as exc:
                _clear_loaded_gsnet_modules()
                blocker = classify_import_blocker(self.sdk_root, self.detection_dir)
                raise AnyGraspUnavailableError(f"{blocker}; original error: {type(exc).__name__}: {exc}") from exc

        gsnet_binary = self._gsnet_binary_path()
        loaded = sys.modules.get("gsnet")
        loaded_file = Path(getattr(loaded, "__file__", "")) if loaded is not None else None
        if loaded is not None and (loaded_file is None or loaded_file.resolve() != gsnet_binary.resolve()):
            _clear_loaded_gsnet_modules()
        try:
            from gsnet import AnyGrasp  # type: ignore

            return AnyGrasp
        except Exception as exc:
            blocker = classify_import_blocker(self.sdk_root, self.detection_dir)
            raise AnyGraspUnavailableError(f"{blocker}; original error: {type(exc).__name__}: {exc}") from exc

    def _import_anygrasp(self):
        with self._sdk_runtime_context():
            return self._import_anygrasp_class()

    def _load_rgbd_points(
        self,
        color_path: str | Path,
        depth_path: str | Path,
        intrinsics_path: str | Path | None,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        points, colors, _intr, metadata = rgbd_to_points(
            color_path,
            depth_path,
            intrinsics_path,
            z_min_m=0.0,
            z_max_m=max(self.workspace_limits[5], 1.0),
        )
        return points, colors, metadata

    def _convert_gg(self, gg, max_grasps: int | None) -> list[GraspCandidate]:
        """把官方 GraspGroup 转成项目内部统一的 GraspCandidate。"""
        gg = gg.nms().sort_by_score()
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
                    collision_free=True if self.collision_detection else None,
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
        """从一帧 RGB-D 预测抓取候选。

        run_closed_loop_grasp.py 最终会调用这个函数，然后选分数最高且安全的候选。
        """
        if color_path is None or depth_path is None:
            raise ValueError("anygrasp provider requires --color and --depth input files")
        for path in [color_path, depth_path]:
            if not Path(path).exists():
                raise FileNotFoundError(path)

        points, colors, input_metadata = self._load_rgbd_points(color_path, depth_path, intrinsics_path)
        if points.size == 0:
            raise ValueError("input depth produced an empty point cloud")

        with self._sdk_runtime_context():
            AnyGrasp = self._import_anygrasp_class()
            cfgs = self._build_cfgs()
            anygrasp = AnyGrasp(cfgs)
            anygrasp.load_net()
            gg, _cloud = anygrasp.get_grasp(
                points,
                colors,
                lims=self.workspace_limits,
                apply_object_mask=self.apply_object_mask,
                dense_grasp=self.dense_grasp,
                collision_detection=self.collision_detection,
            )
            if len(gg) == 0:
                raise RuntimeError("AnyGrasp returned zero candidates after filtering")
            candidates = self._convert_gg(gg, max_grasps)
        for candidate in candidates:
            candidate.metadata.setdefault("rgbd_input", input_metadata)
            candidate.metadata.setdefault("workspace_limits", self.workspace_limits)
        return candidates
