from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from grasp_types import save_candidates
from providers.anygrasp_provider import AnyGraspProvider, AnyGraspUnavailableError
from providers.anygrasp_provider import parse_workspace_limits
from providers.anygrasp_provider import select_python_extension_binary
from providers.graspnet_provider import GraspNetProvider
from providers.mock_provider import MockProvider
from providers.replay_provider import ReplayProvider
from safety_guard import SafetyConfig, check_path_safety, filter_candidates, plan_path


def test_filter_candidates_composes_base_tcp_transform():
    T_camera_grasp = np.eye(4)
    T_camera_grasp[:3, 3] = [0.2, 0.0, 0.1]
    candidate = MockProvider(count=1).predict()[0]
    candidate.T_camera_grasp = T_camera_grasp
    T_base_camera = np.eye(4)
    T_base_camera[:3, 3] = [0.1, 0.2, 0.3]
    T_grasp_tcp = np.eye(4)
    T_grasp_tcp[:3, 3] = [0.01, 0.02, 0.03]

    kept = filter_candidates(
        [candidate],
        T_base_camera=T_base_camera,
        T_grasp_tcp=T_grasp_tcp,
        config=SafetyConfig(workspace_bounds=(-1, 1, -1, 1, -1, 2), minimum_tcp_height_m=-1),
    )

    expected = T_base_camera @ T_camera_grasp @ T_grasp_tcp
    assert len(kept) == 1
    assert np.allclose(kept[0][1], expected)


def test_plan_path_pregrasp_lift_retreat_offsets():
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.0, 0.2]
    config = SafetyConfig(pre_grasp_offset_m=0.1, lift_distance_m=0.08, retreat_distance_m=0.05)

    path = plan_path(T, config)

    assert np.allclose(path.pre_grasp[:3, 3], [0.2, 0.0, 0.1])
    assert np.allclose(path.grasp[:3, 3], [0.2, 0.0, 0.2])
    assert np.allclose(path.lift[:3, 3], [0.2, 0.0, 0.28])
    assert np.allclose(path.retreat[:3, 3], [0.2, 0.0, 0.23])


def test_mock_provider_sorted_and_replay(tmp_path):
    candidates = MockProvider(count=3).predict()
    assert [item.score for item in candidates] == sorted([item.score for item in candidates], reverse=True)

    save_candidates(candidates, tmp_path)
    replayed = ReplayProvider(output_dir=tmp_path).predict()
    assert len(replayed) == 3
    assert np.allclose(replayed[0].T_camera_grasp, candidates[0].T_camera_grasp)


def test_safety_filters_unsafe_height():
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.0, 0.02]
    path = plan_path(T, SafetyConfig(minimum_tcp_height_m=0.08))
    result = check_path_safety(path, SafetyConfig(minimum_tcp_height_m=0.08))
    assert not result.ok
    assert any("below" in reason for reason in result.reasons)


def test_safety_filters_tcp_z_axis_orientation():
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.0, 0.2]
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    config = SafetyConfig(tcp_z_axis_min_dot_base_z=0.0)

    result = check_path_safety(plan_path(T, config), config)

    assert not result.ok
    assert any("tcp_z_axis_dot_base_z" in reason for reason in result.reasons)


def test_filter_candidates_skips_collision_false():
    candidates = MockProvider(count=1).predict()
    candidates[0].collision_free = False
    kept = filter_candidates(
        candidates,
        T_base_camera=np.eye(4),
        T_grasp_tcp=np.eye(4),
        config=SafetyConfig(workspace_bounds=(-1, 1, -1, 1, -1, 2), minimum_tcp_height_m=-1),
    )
    assert kept == []


def test_parse_workspace_limits_validates_shape_and_order():
    assert parse_workspace_limits("-0.4,0.4,-0.3,0.3,0.05,1.2") == [-0.4, 0.4, -0.3, 0.3, 0.05, 1.2]

    with pytest.raises(ValueError, match="6 comma-separated"):
        parse_workspace_limits("0,1,2")
    with pytest.raises(ValueError, match="min < max"):
        parse_workspace_limits("1,0,-1,1,0,1")


def test_select_python_extension_binary_prefers_matching_version(tmp_path):
    current = tmp_path / "gsnet.so"
    versions = tmp_path / "gsnet_versions"
    versions.mkdir()
    current.write_bytes(b"current")
    matching = versions / "gsnet.cpython-39-x86_64-linux-gnu.so"
    matching.write_bytes(b"matching")
    (versions / "gsnet.cpython-310-x86_64-linux-gnu.so").write_bytes(b"other")

    selected = select_python_extension_binary(current, versions, [".cpython-39-x86_64-linux-gnu.so", ".abi3.so", ".so"])

    assert selected == matching


def test_anygrasp_provider_reports_official_sdk_blocker():
    provider = AnyGraspProvider(sdk_root=ROOT / "third_party" / "anygrasp_sdk", checkpoint_path=ROOT / "lisence" / "checkpoint_detection.tar")
    try:
        provider._import_anygrasp()
    except AnyGraspUnavailableError as exc:
        message = str(exc)
        assert "D/H" in message or "D:" in message or "H:" in message or "I:" in message
    else:
        raise AssertionError("AnyGrasp unexpectedly imported in this test environment")


def test_anygrasp_provider_keeps_sdk_context_during_inference(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk"
    detection = sdk / "grasp_detection"
    pointnet2 = sdk / "pointnet2"
    graspnet_api = tmp_path / "graspnetAPI"
    detection.mkdir(parents=True)
    pointnet2.mkdir(parents=True)
    graspnet_api.mkdir(parents=True)
    (detection / "lib_cxx.so").write_bytes(b"stub")
    (detection / "license").mkdir()
    (detection / "license" / "licenseCfg.json").write_text("{}", encoding="utf-8")
    gsnet_versions = detection / "gsnet_versions"
    gsnet_versions.mkdir()
    checkpoint = detection / "log" / "checkpoint_detection.tar"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")
    sentinel = pointnet2 / "context_sentinel.txt"
    sentinel.write_text("ok", encoding="utf-8")
    gsnet_py = detection / "gsnet.py"
    gsnet_versions_py = gsnet_versions / "gsnet.py"
    gsnet_source = """
from pathlib import Path
import numpy as np

class _Grasp:
    score = 0.9
    width = 0.04
    rotation_matrix = np.eye(3)
    translation = np.array([0.1, 0.0, 0.2])

class _Group:
    def __len__(self):
        return 1
    def nms(self):
        if not Path('../pointnet2/context_sentinel.txt').exists():
            raise RuntimeError('sdk cwd was not preserved')
        import context_sentinel
        return self
    def sort_by_score(self):
        return self
    def __getitem__(self, index):
        return _Grasp()

class AnyGrasp:
    def __init__(self, cfgs):
        self.cfgs = cfgs
    def load_net(self):
        import context_sentinel
    def get_grasp(self, *args, **kwargs):
        return _Group(), None
""".strip()
    gsnet_py.write_text(
        gsnet_source,
        encoding="utf-8",
    )
    gsnet_versions_py.write_text(gsnet_source, encoding="utf-8")
    (pointnet2 / "context_sentinel.py").write_text("VALUE = 'ok'\n", encoding="utf-8")

    color = tmp_path / "color.png"
    depth = tmp_path / "depth.png"
    Image.fromarray(np.full((2, 2, 3), 120, dtype=np.uint8)).save(color)
    Image.fromarray(np.full((2, 2), 500, dtype=np.uint16)).save(depth)

    import providers.anygrasp_provider as anygrasp_provider

    monkeypatch.setattr(anygrasp_provider, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(anygrasp_provider.ctypes, "CDLL", lambda *args, **kwargs: object())
    sys.modules.pop("gsnet", None)
    sys.modules.pop("context_sentinel", None)
    provider = AnyGraspProvider(sdk_root=sdk, checkpoint_path=checkpoint)

    candidates = provider.predict(color_path=color, depth_path=depth, max_grasps=1)

    assert len(candidates) == 1
    assert candidates[0].score == 0.9
    assert sys.modules.get("context_sentinel") is not None
    assert str(pointnet2.resolve()) not in sys.path
    assert str(detection.resolve()) not in sys.path


def test_graspnet_provider_converts_runner_output_to_candidates(tmp_path):
    color = tmp_path / "color.png"
    depth = tmp_path / "depth.png"
    intrinsics = tmp_path / "intrinsics.json"
    Image.fromarray(np.full((6, 6, 3), 128, dtype=np.uint8)).save(color)
    Image.fromarray(np.full((6, 6), 500, dtype=np.uint16)).save(depth)
    intrinsics.write_text(
        json.dumps({"width": 6, "height": 6, "fx": 100.0, "fy": 100.0, "cx": 3.0, "cy": 3.0, "depth_scale": 0.001}),
        encoding="utf-8",
    )

    class FakeGrasp:
        def __init__(self, idx):
            self.rotation_matrix = np.eye(3)
            self.translation = np.array([0.20 + idx * 0.01, 0.0, 0.50])
            self.width = 0.04 + idx * 0.001
            self.score = 10.0 - idx
            self.depth = 0.02 + idx * 0.001

    def fake_runner(scene, _intrinsics, _config):
        assert scene.points.shape[0] == 36
        return [FakeGrasp(idx) for idx in range(6)]

    provider = GraspNetProvider(runner=fake_runner)

    candidates = provider.predict(color_path=color, depth_path=depth, intrinsics_path=intrinsics, max_grasps=5)

    assert len(candidates) == 5
    assert [candidate.source for candidate in candidates] == ["graspnet"] * 5
    assert [candidate.rank for candidate in candidates] == [0, 1, 2, 3, 4]
    assert [candidate.score for candidate in candidates] == [10.0, 9.0, 8.0, 7.0, 6.0]
    assert candidates[0].metadata["rgbd_input"]["valid_point_count"] == 36
    assert candidates[1].metadata["graspnet_depth"] == 0.021
