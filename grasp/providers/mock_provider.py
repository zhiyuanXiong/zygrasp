"""Deterministic safe mock provider for dry-run tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from grasp_types import GraspCandidate, sort_candidates
from providers.base import GraspProvider


class MockProvider(GraspProvider):
    name = "mock"

    def __init__(self, count: int = 3):
        self.count = int(count)

    def predict(
        self,
        *,
        color_path: str | Path | None = None,
        depth_path: str | Path | None = None,
        points_path: str | Path | None = None,
        intrinsics_path: str | Path | None = None,
        max_grasps: int | None = None,
    ) -> list[GraspCandidate]:
        count = max(1, self.count)
        if max_grasps is not None:
            count = min(count, int(max_grasps))

        base_translations = [
            (0.30, 0.00, 1.00),
            (0.34, 0.04, 0.96),
            (0.28, -0.04, 1.04),
            (0.38, 0.02, 0.98),
        ]
        candidates: list[GraspCandidate] = []
        for idx in range(count):
            T = np.eye(4, dtype=float)
            T[:3, 3] = base_translations[idx % len(base_translations)]
            candidates.append(
                GraspCandidate.from_pose(
                    T,
                    width=0.035 + 0.005 * idx,
                    score=1.0 - 0.1 * idx,
                    source=self.name,
                    rank=idx,
                    collision_free=True,
                    metadata={
                        "description": "deterministic mock grasp for dry-run only",
                        "color_path": str(color_path) if color_path else None,
                        "depth_path": str(depth_path) if depth_path else None,
                        "points_path": str(points_path) if points_path else None,
                        "intrinsics_path": str(intrinsics_path) if intrinsics_path else None,
                    },
                )
            )
        return sort_candidates(candidates)
