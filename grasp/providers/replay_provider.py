"""Replay provider for previously saved grasp candidates."""

from __future__ import annotations

from pathlib import Path

from grasp_types import GraspCandidate, load_candidates
from providers.base import GraspProvider


class ReplayProvider(GraspProvider):
    name = "replay"

    def __init__(
        self,
        candidate_file: str | Path | None = None,
        metadata_file: str | Path | None = None,
        output_dir: str | Path = "output",
    ):
        self.output_dir = Path(output_dir)
        self.candidate_file = Path(candidate_file) if candidate_file else self.output_dir / "top_grasps.npy"
        self.metadata_file = Path(metadata_file) if metadata_file else self.output_dir / "top_grasps_metadata.json"

    def predict(
        self,
        *,
        color_path: str | Path | None = None,
        depth_path: str | Path | None = None,
        points_path: str | Path | None = None,
        intrinsics_path: str | Path | None = None,
        max_grasps: int | None = None,
    ) -> list[GraspCandidate]:
        if not self.candidate_file.exists():
            fallback = self.output_dir / "top_grasp.npy"
            if fallback.exists():
                self.candidate_file = fallback
            else:
                raise FileNotFoundError(
                    f"replay candidate file not found: {self.candidate_file}. "
                    "Run mock/anygrasp inference first or pass --candidate-file."
                )
        metadata = self.metadata_file if self.metadata_file.exists() else None
        candidates = load_candidates(self.candidate_file, metadata, source=self.name)
        if max_grasps is not None:
            candidates = candidates[: int(max_grasps)]
        return candidates
