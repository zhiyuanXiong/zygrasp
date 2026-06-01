"""Shared grasp candidate types and serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np


COORDINATE_FRAME = "camera"
UNIT_LENGTH = "m"


def _as_float_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


def validate_transform(T: Any, name: str = "T", atol: float = 1e-5) -> np.ndarray:
    """Validate and return a 4x4 homogeneous transform."""
    mat = _as_float_array(T, (4, 4), name)
    if not np.allclose(mat[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=atol):
        raise ValueError(f"{name} last row must be [0, 0, 0, 1], got {mat[3]}")
    validate_rotation_matrix(mat[:3, :3], f"{name}[:3,:3]", atol=atol)
    return mat


def validate_rotation_matrix(R: Any, name: str = "R", atol: float = 1e-4) -> np.ndarray:
    """Validate and return a 3x3 proper rotation matrix."""
    rot = _as_float_array(R, (3, 3), name)
    ortho_error = np.linalg.norm(rot.T @ rot - np.eye(3))
    det = float(np.linalg.det(rot))
    if ortho_error > atol:
        raise ValueError(f"{name} is not orthogonal enough: error={ortho_error:.6g}")
    if abs(det - 1.0) > atol:
        raise ValueError(f"{name} determinant must be close to 1, got {det:.6g}")
    return rot


@dataclass
class GraspCandidate:
    """A grasp pose expressed in camera frame.

    T_camera_grasp maps points from grasp frame into camera frame.
    Length units are meters.
    """

    T_camera_grasp: np.ndarray
    translation: np.ndarray | None = None
    rotation_matrix: np.ndarray | None = None
    width: float = 0.0
    score: float = 0.0
    source: str = "unknown"
    rank: int = 0
    collision_free: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.T_camera_grasp = validate_transform(self.T_camera_grasp, "T_camera_grasp")
        if self.translation is None:
            self.translation = self.T_camera_grasp[:3, 3].copy()
        else:
            self.translation = _as_float_array(self.translation, (3,), "translation")
            if not np.allclose(self.translation, self.T_camera_grasp[:3, 3], atol=1e-6):
                raise ValueError("translation must match T_camera_grasp[:3, 3]")

        if self.rotation_matrix is None:
            self.rotation_matrix = self.T_camera_grasp[:3, :3].copy()
        else:
            self.rotation_matrix = validate_rotation_matrix(self.rotation_matrix, "rotation_matrix")
            if not np.allclose(self.rotation_matrix, self.T_camera_grasp[:3, :3], atol=1e-6):
                raise ValueError("rotation_matrix must match T_camera_grasp[:3, :3]")

        self.width = float(self.width)
        self.score = float(self.score)
        self.rank = int(self.rank)
        if self.width < 0:
            raise ValueError("width must be non-negative")

    @classmethod
    def from_pose(
        cls,
        T_camera_grasp: Any,
        *,
        width: float = 0.0,
        score: float = 0.0,
        source: str = "unknown",
        rank: int = 0,
        collision_free: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "GraspCandidate":
        return cls(
            T_camera_grasp=np.asarray(T_camera_grasp, dtype=float),
            width=width,
            score=score,
            source=source,
            rank=rank,
            collision_free=collision_free,
            metadata=dict(metadata or {}),
        )

    def to_metadata(self) -> dict[str, Any]:
        data = dict(self.metadata)
        data.update(
            {
                "translation": self.translation.tolist(),
                "rotation_matrix": self.rotation_matrix.tolist(),
                "width": self.width,
                "score": self.score,
                "source": self.source,
                "rank": self.rank,
                "collision_free": self.collision_free,
                "coordinate_frame": COORDINATE_FRAME,
                "pose_key": "T_camera_grasp",
                "unit_length": UNIT_LENGTH,
            }
        )
        return data


def sort_candidates(candidates: list[GraspCandidate]) -> list[GraspCandidate]:
    """Sort candidates by descending score and refresh ranks."""
    ordered = sorted(candidates, key=lambda item: item.score, reverse=True)
    for rank, candidate in enumerate(ordered):
        candidate.rank = rank
    return ordered


def save_candidates(
    candidates: list[GraspCandidate],
    output_dir: str | Path,
    *,
    input_frame_paths: dict[str, str] | None = None,
    intrinsics_path: str | None = None,
    run_metadata: dict[str, Any] | None = None,
    max_grasps: int | None = None,
) -> tuple[Path, Path, Path]:
    """Save candidates to the project standard top_grasp/top_grasps format."""
    if not candidates:
        raise ValueError("cannot save an empty candidate list")

    ordered = sort_candidates(list(candidates))
    if max_grasps is not None:
        ordered = ordered[: int(max_grasps)]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    matrices = np.stack([item.T_camera_grasp for item in ordered], axis=0)
    top_grasp_path = out / "top_grasp.npy"
    top_grasps_path = out / "top_grasps.npy"
    metadata_path = out / "top_grasps_metadata.json"

    np.save(top_grasp_path, matrices[0])
    np.save(top_grasps_path, matrices)

    metadata = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "coordinate_frames": {
            "T_camera_grasp": "grasp frame pose in camera frame",
            "T_base_camera": "camera frame pose in AUBO base frame",
            "T_grasp_tcp": "fixed transform from grasp frame to robot TCP frame",
            "execution_formula": "T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp",
        },
        "unit_length": UNIT_LENGTH,
        "input_frame_paths": input_frame_paths or {},
        "intrinsics_path": intrinsics_path,
        "run_metadata": run_metadata or {},
        "candidates": [item.to_metadata() for item in ordered],
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return top_grasp_path, top_grasps_path, metadata_path


def _load_metadata(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        candidates = data.get("candidates", [])
        if isinstance(candidates, list):
            return candidates
    raise ValueError(f"metadata file has unsupported format: {path}")


def load_candidates(
    top_grasps_path: str | Path,
    metadata_path: str | Path | None = None,
    *,
    source: str = "replay",
) -> list[GraspCandidate]:
    """Load candidates from top_grasp.npy or top_grasps.npy plus optional metadata."""
    pose_path = Path(top_grasps_path)
    arr = np.load(pose_path)
    matrices = arr[None, :, :] if arr.shape == (4, 4) else arr
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(f"{pose_path} must have shape (4, 4) or (N, 4, 4), got {arr.shape}")

    metadata_items = _load_metadata(Path(metadata_path)) if metadata_path else []
    candidates: list[GraspCandidate] = []
    for idx, mat in enumerate(matrices):
        meta = metadata_items[idx] if idx < len(metadata_items) else {}
        candidates.append(
            GraspCandidate.from_pose(
                mat,
                width=float(meta.get("width", 0.0)),
                score=float(meta.get("score", 0.0)),
                source=str(meta.get("source", source)),
                rank=int(meta.get("rank", idx)),
                collision_free=meta.get("collision_free"),
                metadata={k: v for k, v in meta.items() if k not in {"width", "score", "source", "rank", "collision_free"}},
            )
        )
    return sort_candidates(candidates)
