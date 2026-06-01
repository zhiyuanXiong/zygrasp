from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from demo_rsr_grasp_open3d import (
    AnyGraspRunConfig,
    CameraConfig,
    DemoInput,
    GraspNetRunConfig,
    grasp_palette_color,
    _grasp_geometry_mode,
    _graspnet_grasp_to_demo,
    estimate_best_grasp,
    predict_anygrasp_grasps,
    predict_graspnet_grasps,
    should_reexec_for_mode,
    should_reexec_into_venv,
    load_rgbd_as_points,
)


def _save_rgbd(tmp_path: Path) -> DemoInput:
    color = tmp_path / "2.jpg"
    depth = tmp_path / "depth_2.png"
    rgb = np.zeros((6, 6, 3), dtype=np.uint8)
    rgb[:, :, 0] = 120
    rgb[:, :, 1] = 160
    rgb[:, :, 2] = 200
    depth_mm = np.full((6, 6), 0, dtype=np.uint16)
    depth_mm[2:5, 1:5] = 500
    Image.fromarray(rgb).save(color)
    Image.fromarray(depth_mm).save(depth)
    return DemoInput(color_path=color, depth_path=depth)


def test_load_rgbd_as_points_uses_configured_paths(tmp_path):
    demo_input = _save_rgbd(tmp_path)
    camera = CameraConfig(width=6, height=6, fx=100.0, fy=100.0, cx=3.0, cy=3.0, depth_scale=0.001)

    scene = load_rgbd_as_points(demo_input, camera, z_min_m=0.1, z_max_m=1.0)

    assert scene.points.shape == (12, 3)
    assert scene.colors.shape == (12, 3)
    assert np.allclose(scene.points[:, 2], 0.5)
    assert scene.color_path == demo_input.color_path
    assert scene.depth_path == demo_input.depth_path


def test_estimate_best_grasp_returns_valid_transform(tmp_path):
    demo_input = _save_rgbd(tmp_path)
    camera = CameraConfig(width=6, height=6, fx=100.0, fy=100.0, cx=3.0, cy=3.0, depth_scale=0.001)
    scene = load_rgbd_as_points(demo_input, camera, z_min_m=0.1, z_max_m=1.0)

    grasp = estimate_best_grasp(scene.points, sample_count=12, gripper_width_m=0.08)

    assert grasp.T_camera_grasp.shape == (4, 4)
    assert np.allclose(grasp.T_camera_grasp[3], [0.0, 0.0, 0.0, 1.0])
    assert np.allclose(grasp.T_camera_grasp[:3, :3].T @ grasp.T_camera_grasp[:3, :3], np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(grasp.T_camera_grasp[:3, :3]), 1.0, atol=1e-6)
    assert grasp.width_m == 0.08


def test_should_reexec_into_venv_when_running_outside_project_venv(tmp_path):
    project_root = tmp_path
    venv_python = project_root / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("# python", encoding="utf-8")

    assert should_reexec_into_venv("/bin/python3", project_root) == venv_python
    assert should_reexec_into_venv(str(venv_python), project_root) is None


def test_should_reexec_for_anygrasp_prefers_conda_env(tmp_path):
    project_root = tmp_path
    venv_python = project_root / ".venv" / "bin" / "python"
    anygrasp_python = tmp_path / "conda" / "envs" / "anygrasp_py39" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    anygrasp_python.parent.mkdir(parents=True)
    venv_python.write_text("# python", encoding="utf-8")
    anygrasp_python.write_text("# python", encoding="utf-8")

    assert should_reexec_for_mode(
        "/bin/python3",
        ["demo_rsr_grasp_open3d.py"],
        project_root=project_root,
        anygrasp_python=anygrasp_python,
    ) == anygrasp_python
    assert should_reexec_for_mode(
        "/bin/python3",
        ["demo_rsr_grasp_open3d.py", "--mode", "simulated"],
        project_root=project_root,
        anygrasp_python=anygrasp_python,
    ) == venv_python
    assert should_reexec_for_mode(
        str(anygrasp_python),
        ["demo_rsr_grasp_open3d.py"],
        project_root=project_root,
        anygrasp_python=anygrasp_python,
    ) is None
    assert should_reexec_for_mode(
        "/bin/python3",
        ["demo_rsr_grasp_open3d.py", "--mode", "graspnet"],
        project_root=project_root,
        anygrasp_python=anygrasp_python,
    ) == anygrasp_python


def test_predict_anygrasp_grasps_uses_provider_top_five(tmp_path):
    demo_input = _save_rgbd(tmp_path)
    camera = CameraConfig(width=6, height=6, fx=100.0, fy=100.0, cx=3.0, cy=3.0, depth_scale=0.001)
    transforms = []
    for idx in range(6):
        T = np.eye(4)
        T[:3, 3] = [idx * 0.01, 0.02, 0.5]
        transforms.append(T)

    class FakeCandidate:
        def __init__(self, idx):
            self.T_camera_grasp = transforms[idx]
            self.width = 0.04 + idx * 0.001
            self.score = 10.0 - idx
            self.rank = idx
            self.source = "fake-anygrasp"
            self.metadata = {}

    class FakeProvider:
        init_kwargs = None
        predict_kwargs = None
        intrinsics_text = None

        def __init__(self, **kwargs):
            FakeProvider.init_kwargs = kwargs

        def predict(self, **kwargs):
            FakeProvider.predict_kwargs = kwargs
            intrinsics_path = Path(kwargs["intrinsics_path"])
            assert intrinsics_path.exists()
            FakeProvider.intrinsics_text = intrinsics_path.read_text(encoding="utf-8")
            return [FakeCandidate(idx) for idx in range(6)]

    grasps = predict_anygrasp_grasps(
        demo_input,
        camera,
        AnyGraspRunConfig(max_grasps=5),
        provider_factory=FakeProvider,
    )

    assert len(grasps) == 5
    assert [grasp.score for grasp in grasps] == [10.0, 9.0, 8.0, 7.0, 6.0]
    assert [grasp.rank for grasp in grasps] == [0, 1, 2, 3, 4]
    assert FakeProvider.predict_kwargs["color_path"] == demo_input.color_path
    assert FakeProvider.predict_kwargs["depth_path"] == demo_input.depth_path
    assert FakeProvider.predict_kwargs["max_grasps"] == 5
    assert '"fx": 100.0' in FakeProvider.intrinsics_text


def test_predict_graspnet_grasps_uses_runner_top_five(tmp_path):
    demo_input = _save_rgbd(tmp_path)
    camera = CameraConfig(width=6, height=6, fx=100.0, fy=100.0, cx=3.0, cy=3.0, depth_scale=0.001)
    transforms = []
    for idx in range(6):
        T = np.eye(4)
        T[:3, 3] = [idx * 0.01, 0.03, 0.5]
        transforms.append(T)

    class FakeGrasp:
        def __init__(self, idx):
            self.rotation_matrix = transforms[idx][:3, :3]
            self.translation = transforms[idx][:3, 3]
            self.width = 0.05 + idx * 0.001
            self.score = 20.0 - idx

    class FakeRunner:
        call = None

        def __call__(self, scene, camera_config, config):
            FakeRunner.call = (scene, camera_config, config)
            return [FakeGrasp(idx) for idx in range(6)]

    grasps = predict_graspnet_grasps(
        demo_input,
        camera,
        GraspNetRunConfig(max_grasps=5),
        runner=FakeRunner(),
    )

    assert len(grasps) == 5
    assert [grasp.source for grasp in grasps] == ["graspnet"] * 5
    assert [grasp.score for grasp in grasps] == [20.0, 19.0, 18.0, 17.0, 16.0]
    assert [grasp.rank for grasp in grasps] == [0, 1, 2, 3, 4]
    assert FakeRunner.call[1] == camera
    assert FakeRunner.call[2].max_grasps == 5


def test_graspnet_demo_grasp_keeps_native_geometry_source():
    class FakeGrasp:
        rotation_matrix = np.eye(3)
        translation = np.array([0.01, 0.02, 0.5])
        width = 0.06
        score = 0.9

    fake = FakeGrasp()

    grasp = _graspnet_grasp_to_demo(fake, rank=3)

    assert grasp.source == "graspnet"
    assert grasp.native_grasp is fake
    assert _grasp_geometry_mode(grasp) == "graspnet_native"


def test_grasp_palette_marks_top1_red():
    assert np.allclose(grasp_palette_color(0), [1.0, 0.0, 0.0])
    assert not np.allclose(grasp_palette_color(1), grasp_palette_color(0))


def test_graspnet_config_rejects_too_few_points(tmp_path):
    from demo_rsr_grasp_open3d import load_rgbd_as_points, run_graspnet_baseline

    demo_input = _save_rgbd(tmp_path)
    camera = CameraConfig(width=6, height=6, fx=100.0, fy=100.0, cx=3.0, cy=3.0, depth_scale=0.001)
    scene = load_rgbd_as_points(demo_input, camera, z_min_m=0.1, z_max_m=1.0)

    with pytest.raises(ValueError, match="--num-point >= 20000"):
        run_graspnet_baseline(scene, camera, GraspNetRunConfig(num_point=512))
