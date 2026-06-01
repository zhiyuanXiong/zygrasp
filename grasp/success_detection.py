"""Success verifier interfaces for closed-loop grasping."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rgbd_utils import load_color, load_depth


@dataclass
class VerificationResult:
    success: bool
    reason: str
    details: dict[str, Any] | None = None


class BaseVerifier:
    name = "base"

    def attach_gripper(self, gripper: Any) -> None:
        return None

    def prepare_attempt(self, **_kwargs: Any) -> None:
        return None

    def verify(self) -> VerificationResult:
        raise NotImplementedError


class MockSequenceVerifier(BaseVerifier):
    """Deterministic verifier for tests and non-interactive dry runs."""

    name = "mock"

    def __init__(self, outcomes: list[bool] | None = None):
        self.outcomes = list(outcomes if outcomes is not None else [True])
        self.index = 0

    def verify(self) -> VerificationResult:
        if self.index < len(self.outcomes):
            success = self.outcomes[self.index]
        else:
            success = self.outcomes[-1] if self.outcomes else True
        self.index += 1
        return VerificationResult(success=bool(success), reason=f"mock outcome #{self.index}: {success}")


class ManualVerifier(BaseVerifier):
    name = "manual"

    def verify(self) -> VerificationResult:
        while True:
            answer = input("Did the grasp succeed? [success/failure]: ").strip().lower()
            if answer in {"success", "s", "yes", "y"}:
                return VerificationResult(True, "operator reported success")
            if answer in {"failure", "fail", "f", "no", "n"}:
                return VerificationResult(False, "operator reported failure")
            print("Please enter success or failure.")


class GripperStateVerifier(BaseVerifier):
    name = "gripper_state"

    def __init__(
        self,
        state_reader: Callable[[], Any] | None = None,
        *,
        min_opening_raw: int = 20,
        min_power_raw: int = 0,
        success_statuses: str | list[str | int] | tuple[str | int, ...] | None = None,
        require_motion_finished: bool = True,
    ):
        self.state_reader = state_reader
        self.min_opening_raw = int(min_opening_raw)
        self.min_power_raw = int(min_power_raw)
        self.success_statuses = _normalize_success_statuses(success_statuses)
        self.require_motion_finished = require_motion_finished

    def attach_gripper(self, gripper: Any) -> None:
        reader = getattr(gripper, "read_state", None)
        if callable(reader):
            self.state_reader = reader

    def verify(self) -> VerificationResult:
        if self.state_reader is None:
            return VerificationResult(False, "gripper_state has no attached gripper state reader")
        try:
            state = self.state_reader()
        except Exception as exc:
            return VerificationResult(False, f"gripper state read failed: {type(exc).__name__}: {exc}")

        details = _state_details(state)
        if bool(getattr(state, "has_fault", False)):
            faults = ",".join(str(item) for item in getattr(state, "fault_names", ())) or str(getattr(state, "fault_code", "unknown"))
            return VerificationResult(False, f"gripper fault reported: {faults}", details)

        motion_finished = bool(getattr(state, "is_motion_finished", False))
        if self.require_motion_finished and not motion_finished:
            status = _state_status_text(state)
            return VerificationResult(False, f"gripper motion not finished: {status}", details)

        if not _state_matches_success_status(state, self.success_statuses):
            status = _state_status_text(state)
            expected = ",".join(sorted(self.success_statuses))
            return VerificationResult(False, f"gripper status {status} is not a configured grasp-contact status ({expected})", details)

        opening_raw = int(getattr(state, "opening_raw", -1))
        if opening_raw < self.min_opening_raw:
            return VerificationResult(
                False,
                f"gripper opening_raw={opening_raw} below success threshold {self.min_opening_raw}",
                details,
            )

        power_raw = int(getattr(state, "power_raw", 0))
        if self.min_power_raw > 0 and power_raw < self.min_power_raw:
            return VerificationResult(
                False,
                f"gripper power_raw={power_raw} below success threshold {self.min_power_raw}",
                details,
            )

        return VerificationResult(
            True,
            f"gripper contact inferred: {_state_status_text(state)}, opening_raw={opening_raw}, power_raw={power_raw}",
            details,
        )


def _normalize_success_statuses(value: str | list[str | int] | tuple[str | int, ...] | None) -> set[str]:
    if value is None:
        items: list[str | int] = [6, "force_control_stop"]
    elif isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    else:
        items = list(value)
    if not items:
        raise ValueError("gripper_state success_statuses cannot be empty")
    return {str(item).strip().lower() for item in items}


def _state_status_text(state: Any) -> str:
    status = getattr(state, "motion_status", "unknown")
    name = getattr(state, "motion_status_name", "unknown")
    return f"{status}/{name}"


def _state_matches_success_status(state: Any, success_statuses: set[str]) -> bool:
    status = str(getattr(state, "motion_status", "")).lower()
    name = str(getattr(state, "motion_status_name", "")).lower()
    return status in success_statuses or name in success_statuses


def _state_details(state: Any) -> dict[str, Any]:
    to_dict = getattr(state, "to_dict", None)
    if callable(to_dict):
        details = to_dict()
        if isinstance(details, dict):
            return details
    keys = [
        "motion_status",
        "motion_status_name",
        "is_motion_finished",
        "fault_code",
        "fault_names",
        "has_fault",
        "temperature_c",
        "opening_raw",
        "power_raw",
    ]
    return {key: getattr(state, key) for key in keys if hasattr(state, key)}


class VisionVerifier(BaseVerifier):
    name = "vision"

    def __init__(
        self,
        *,
        before_color_path: str | Path | None = None,
        before_depth_path: str | Path | None = None,
        after_color_path: str | Path | None = None,
        after_depth_path: str | Path | None = None,
        capture_after: Callable[[], dict[str, str] | None] | None = None,
        roi: str | tuple[int, int, int, int] | None = None,
        depth_delta_raw: float = 30.0,
        color_delta_raw: float = 35.0,
        min_changed_pixels: int = 500,
        min_changed_ratio: float = 0.002,
    ):
        self.before_color_path = str(before_color_path) if before_color_path else ""
        self.before_depth_path = str(before_depth_path) if before_depth_path else ""
        self.after_color_path = str(after_color_path) if after_color_path else ""
        self.after_depth_path = str(after_depth_path) if after_depth_path else ""
        self.capture_after = capture_after
        self.roi = _parse_roi(roi)
        self.depth_delta_raw = float(depth_delta_raw)
        self.color_delta_raw = float(color_delta_raw)
        self.min_changed_pixels = int(min_changed_pixels)
        self.min_changed_ratio = float(min_changed_ratio)

    def prepare_attempt(self, **kwargs: Any) -> None:
        for attr, key in [
            ("before_color_path", "before_color_path"),
            ("before_depth_path", "before_depth_path"),
            ("after_color_path", "after_color_path"),
            ("after_depth_path", "after_depth_path"),
        ]:
            value = kwargs.get(key)
            if value:
                setattr(self, attr, str(value))
        capture_after = kwargs.get("capture_after")
        if capture_after is not None:
            self.capture_after = capture_after

    def verify(self) -> VerificationResult:
        if (not self.after_color_path and not self.after_depth_path) and self.capture_after is not None:
            try:
                captured = self.capture_after() or {}
            except Exception as exc:
                return VerificationResult(False, f"vision post-capture failed: {type(exc).__name__}: {exc}")
            self.after_color_path = captured.get("color", self.after_color_path)
            self.after_depth_path = captured.get("depth", self.after_depth_path)

        details: dict[str, Any] = {
            "before_color": self.before_color_path,
            "before_depth": self.before_depth_path,
            "after_color": self.after_color_path,
            "after_depth": self.after_depth_path,
            "roi_xywh": list(self.roi) if self.roi else None,
            "min_changed_pixels": self.min_changed_pixels,
            "min_changed_ratio": self.min_changed_ratio,
            "depth_delta_raw": self.depth_delta_raw,
            "color_delta_raw": self.color_delta_raw,
        }

        checks: list[tuple[str, bool, str]] = []
        if self.before_depth_path and self.after_depth_path:
            depth_result = _depth_change_result(
                self.before_depth_path,
                self.after_depth_path,
                roi=self.roi,
                delta_raw=self.depth_delta_raw,
                min_changed_pixels=self.min_changed_pixels,
                min_changed_ratio=self.min_changed_ratio,
            )
            details["depth_change"] = depth_result
            checks.append(("depth", bool(depth_result["success"]), depth_result["reason"]))
        if self.before_color_path and self.after_color_path:
            color_result = _color_change_result(
                self.before_color_path,
                self.after_color_path,
                roi=self.roi,
                delta_raw=self.color_delta_raw,
                min_changed_pixels=self.min_changed_pixels,
                min_changed_ratio=self.min_changed_ratio,
            )
            details["color_change"] = color_result
            checks.append(("color", bool(color_result["success"]), color_result["reason"]))

        if not checks:
            return VerificationResult(
                False,
                "vision verifier needs before/after depth or color images",
                details,
            )

        successful = [name for name, ok, _reason in checks if ok]
        if successful:
            return VerificationResult(True, f"vision scene change detected by {','.join(successful)}", details)

        reasons = "; ".join(f"{name}: {reason}" for name, _ok, reason in checks)
        return VerificationResult(False, f"vision scene change below thresholds: {reasons}", details)


def _parse_roi(value: str | tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
    if value is None or value == "":
        return None
    if isinstance(value, tuple):
        if len(value) != 4:
            raise ValueError("vision roi must be x,y,w,h")
        x, y, w, h = value
    else:
        parts = [int(part.strip()) for part in str(value).replace(";", ",").split(",") if part.strip()]
        if len(parts) != 4:
            raise ValueError("--vision-roi must be x,y,w,h")
        x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise ValueError("vision roi width/height must be positive")
    return int(x), int(y), int(w), int(h)


def _crop_roi(arr: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    if roi is None:
        return arr
    x, y, w, h = roi
    height, width = arr.shape[:2]
    x1 = max(0, min(x, width))
    y1 = max(0, min(y, height))
    x2 = max(x1, min(x + w, width))
    y2 = max(y1, min(y + h, height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"vision roi {roi} is outside image shape {arr.shape[:2]}")
    return arr[y1:y2, x1:x2]


def _threshold_result(changed: np.ndarray, *, min_changed_pixels: int, min_changed_ratio: float) -> dict[str, Any]:
    total_pixels = int(changed.size)
    changed_pixels = int(np.count_nonzero(changed))
    changed_ratio = changed_pixels / max(total_pixels, 1)
    success = changed_pixels >= int(min_changed_pixels) and changed_ratio >= float(min_changed_ratio)
    return {
        "success": bool(success),
        "changed_pixels": changed_pixels,
        "total_pixels": total_pixels,
        "changed_ratio": changed_ratio,
        "reason": (
            f"changed_pixels={changed_pixels}, changed_ratio={changed_ratio:.6f}, "
            f"thresholds=({int(min_changed_pixels)}, {float(min_changed_ratio):.6f})"
        ),
    }


def _depth_change_result(
    before_path: str | Path,
    after_path: str | Path,
    *,
    roi: tuple[int, int, int, int] | None,
    delta_raw: float,
    min_changed_pixels: int,
    min_changed_ratio: float,
) -> dict[str, Any]:
    before = _crop_roi(load_depth(before_path).astype(float), roi)
    after = _crop_roi(load_depth(after_path).astype(float), roi)
    if before.shape != after.shape:
        return {
            "success": False,
            "reason": f"depth shape mismatch: {before.shape} vs {after.shape}",
            "before_shape": list(before.shape),
            "after_shape": list(after.shape),
        }
    before_valid = before > 0
    after_valid = after > 0
    both_valid = before_valid & after_valid
    changed = np.zeros(before.shape, dtype=bool)
    changed[both_valid] = np.abs(after[both_valid] - before[both_valid]) >= float(delta_raw)
    changed |= before_valid != after_valid
    result = _threshold_result(
        changed,
        min_changed_pixels=min_changed_pixels,
        min_changed_ratio=min_changed_ratio,
    )
    result.update(
        {
            "before_path": str(before_path),
            "after_path": str(after_path),
            "delta_raw": float(delta_raw),
            "valid_before_pixels": int(np.count_nonzero(before_valid)),
            "valid_after_pixels": int(np.count_nonzero(after_valid)),
        }
    )
    return result


def _color_change_result(
    before_path: str | Path,
    after_path: str | Path,
    *,
    roi: tuple[int, int, int, int] | None,
    delta_raw: float,
    min_changed_pixels: int,
    min_changed_ratio: float,
) -> dict[str, Any]:
    before = _crop_roi(load_color(before_path) * 255.0, roi)
    after = _crop_roi(load_color(after_path) * 255.0, roi)
    if before.shape != after.shape:
        return {
            "success": False,
            "reason": f"color shape mismatch: {before.shape} vs {after.shape}",
            "before_shape": list(before.shape),
            "after_shape": list(after.shape),
        }
    diff = np.mean(np.abs(after - before), axis=2)
    result = _threshold_result(
        diff >= float(delta_raw),
        min_changed_pixels=min_changed_pixels,
        min_changed_ratio=min_changed_ratio,
    )
    result.update(
        {
            "before_path": str(before_path),
            "after_path": str(after_path),
            "delta_raw": float(delta_raw),
        }
    )
    return result


class CompositeVerifier(BaseVerifier):
    name = "composite"

    def __init__(self, verifiers: list[BaseVerifier]):
        if not verifiers:
            raise ValueError("composite verifier requires at least one child verifier")
        self.verifiers = verifiers

    def attach_gripper(self, gripper: Any) -> None:
        for verifier in self.verifiers:
            verifier.attach_gripper(gripper)

    def prepare_attempt(self, **kwargs: Any) -> None:
        for verifier in self.verifiers:
            verifier.prepare_attempt(**kwargs)

    def verify(self) -> VerificationResult:
        results = []
        for verifier in self.verifiers:
            result = verifier.verify()
            results.append(result)
            if not result.success:
                break
        success = all(result.success for result in results)
        detail = "; ".join(f"{verifier.name}={result.success} ({result.reason})" for verifier, result in zip(self.verifiers, results))
        return VerificationResult(success=success, reason=f"composite: {detail}")


def build_verifier(
    name: str,
    mock_outcomes: str = "",
    composite_verifiers: str = "",
    *,
    gripper_min_opening_raw: int = 20,
    gripper_min_power_raw: int = 0,
    gripper_success_statuses: str = "",
    vision_before_color_path: str = "",
    vision_before_depth_path: str = "",
    vision_after_color_path: str = "",
    vision_after_depth_path: str = "",
    vision_roi: str = "",
    vision_depth_delta_raw: float = 30.0,
    vision_color_delta_raw: float = 35.0,
    vision_min_changed_pixels: int = 500,
    vision_min_changed_ratio: float = 0.002,
) -> BaseVerifier:
    if name == "mock":
        outcomes = None
        if mock_outcomes:
            outcomes = [item.strip().lower() in {"1", "true", "success", "s", "yes", "y"} for item in mock_outcomes.split(",")]
        return MockSequenceVerifier(outcomes)
    if name == "manual":
        return ManualVerifier()
    if name == "gripper_state":
        return GripperStateVerifier(
            min_opening_raw=gripper_min_opening_raw,
            min_power_raw=gripper_min_power_raw,
            success_statuses=gripper_success_statuses or None,
        )
    if name == "vision":
        return VisionVerifier(
            before_color_path=vision_before_color_path,
            before_depth_path=vision_before_depth_path,
            after_color_path=vision_after_color_path,
            after_depth_path=vision_after_depth_path,
            roi=vision_roi,
            depth_delta_raw=vision_depth_delta_raw,
            color_delta_raw=vision_color_delta_raw,
            min_changed_pixels=vision_min_changed_pixels,
            min_changed_ratio=vision_min_changed_ratio,
        )
    if name == "composite":
        names = [item.strip() for item in composite_verifiers.split(",") if item.strip()]
        if not names:
            names = ["gripper_state", "vision"]
        if any(item == "composite" for item in names):
            raise ValueError("nested composite verifier is not supported")
        return CompositeVerifier(
            [
                build_verifier(
                    item,
                    mock_outcomes=mock_outcomes,
                    gripper_min_opening_raw=gripper_min_opening_raw,
                    gripper_min_power_raw=gripper_min_power_raw,
                    gripper_success_statuses=gripper_success_statuses,
                    vision_before_color_path=vision_before_color_path,
                    vision_before_depth_path=vision_before_depth_path,
                    vision_after_color_path=vision_after_color_path,
                    vision_after_depth_path=vision_after_depth_path,
                    vision_roi=vision_roi,
                    vision_depth_delta_raw=vision_depth_delta_raw,
                    vision_color_delta_raw=vision_color_delta_raw,
                    vision_min_changed_pixels=vision_min_changed_pixels,
                    vision_min_changed_ratio=vision_min_changed_ratio,
                )
                for item in names
            ]
        )
    raise ValueError(f"unsupported verifier: {name}")
