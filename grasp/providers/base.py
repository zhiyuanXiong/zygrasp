"""Provider interface for grasp candidate generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from grasp_types import GraspCandidate


class GraspProvider(ABC):
    name = "base"

    @abstractmethod
    def predict(
        self,
        *,
        color_path: str | Path | None = None,
        depth_path: str | Path | None = None,
        points_path: str | Path | None = None,
        intrinsics_path: str | Path | None = None,
        max_grasps: int | None = None,
    ) -> list[GraspCandidate]:
        """Return grasp candidates sorted by score."""
