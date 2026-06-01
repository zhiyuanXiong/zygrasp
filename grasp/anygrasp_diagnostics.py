"""Reproducible AnyGrasp SDK environment diagnostics."""

from __future__ import annotations

import importlib
import importlib.machinery
import json
from pathlib import Path
import platform
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SDK_ROOT = PROJECT_ROOT / "third_party" / "anygrasp_sdk"
DEFAULT_CHECKPOINT_PATH = DEFAULT_SDK_ROOT / "grasp_detection" / "log" / "checkpoint_detection.tar"


def _exists(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size": path.stat().st_size if path.exists() and path.is_file() else None,
    }


def _file_magic(path: Path, size: int = 4) -> str:
    if not path.exists() or not path.is_file():
        return ""
    with path.open("rb") as f:
        return f.read(size).hex(" ")


def _import_status(module_name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "version": getattr(module, "__version__", None)}


def classify_anygrasp_report(report: dict[str, Any]) -> tuple[str, str]:
    files = report["files"]
    deps = report["dependencies"]
    if not report["sdk_root_exists"]:
        return "A", "official anygrasp_sdk repository is not present"
    if not files["license_cfg"]["exists"]:
        return "B", "license/licenseCfg.json is missing under grasp_detection"
    if not files["checkpoint_detection"]["exists"]:
        return "C", "detection checkpoint is missing"
    if not files["gsnet"]["exists"] or not files["lib_cxx"]["exists"]:
        return "D", "gsnet.so or lib_cxx.so is missing under grasp_detection"
    if report["binary_suffix_mismatch"]:
        return "D/H", "official SDK binary suffix is not importable by this Python runtime"
    if not deps["graspnetAPI"]["ok"]:
        return "E", "graspnetAPI import failed"
    if not deps["MinkowskiEngine"]["ok"]:
        return "E", "MinkowskiEngine import failed"
    if not report["pointnet2_source_exists"]:
        return "F", "pointnet2 source directory is missing"
    if not report["dependencies"]["torch"]["ok"]:
        return "G", "PyTorch import failed"
    if report["dependencies"]["torch"].get("cuda_available") is False:
        return "G", "PyTorch imported but CUDA is not available"
    if not deps["pointnet2._ext"]["ok"]:
        return "F", "pointnet2 CUDA extension import failed"
    if report["platform_system"].lower().startswith("win") and report["gsnet_magic"].startswith("7f 45 4c 46"):
        return "H", "Linux ELF SDK binary is present on native Windows"
    return "I", "no known blocker detected by static diagnostics; run official demo next"


def diagnose_anygrasp_sdk(
    sdk_root: str | Path = DEFAULT_SDK_ROOT,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, Any]:
    sdk = Path(sdk_root).resolve()
    detection = sdk / "grasp_detection"
    license_registration = sdk / "license_registration"
    checkpoint = Path(checkpoint_path).resolve()
    extension_suffixes = importlib.machinery.EXTENSION_SUFFIXES

    files = {
        "gsnet": _exists(detection / "gsnet.so"),
        "lib_cxx": _exists(detection / "lib_cxx.so"),
        "license_cfg": _exists(detection / "license" / "licenseCfg.json"),
        "checkpoint_detection": _exists(checkpoint),
        "demo_py": _exists(detection / "demo.py"),
        "license_checker": _exists(license_registration / "license_checker"),
    }
    gsnet_name = Path(files["gsnet"]["path"]).name
    binary_suffix_mismatch = files["gsnet"]["exists"] and all(not gsnet_name.endswith(suffix) for suffix in extension_suffixes)

    old_path = list(sys.path)
    for local_path in [sdk / "pointnet2", PROJECT_ROOT / "third_party" / "graspnetAPI"]:
        if local_path.exists():
            local_path_str = str(local_path)
            if local_path_str not in sys.path:
                sys.path.insert(0, local_path_str)
    try:
        dependencies = {
            "torch": _import_status("torch"),
            "numpy": _import_status("numpy"),
            "open3d": _import_status("open3d"),
            "cv2": _import_status("cv2"),
            "PIL": _import_status("PIL"),
            "graspnetAPI": _import_status("graspnetAPI"),
            "MinkowskiEngine": _import_status("MinkowskiEngine"),
            "pointnet2._ext": _import_status("pointnet2._ext"),
            "pyrealsense2": _import_status("pyrealsense2"),
            "serial": _import_status("serial"),
        }
    finally:
        sys.path[:] = old_path
    if dependencies["torch"]["ok"]:
        try:
            import torch

            dependencies["torch"]["cuda_available"] = bool(torch.cuda.is_available())
            dependencies["torch"]["cuda_version"] = torch.version.cuda
            dependencies["torch"]["device_count"] = int(torch.cuda.device_count())
        except Exception as exc:
            dependencies["torch"]["cuda_error"] = f"{type(exc).__name__}: {exc}"

    report: dict[str, Any] = {
        "python_version": sys.version,
        "platform_system": platform.system(),
        "platform_platform": platform.platform(),
        "extension_suffixes": extension_suffixes,
        "sdk_root": str(sdk),
        "sdk_root_exists": sdk.exists(),
        "pointnet2_source_exists": (sdk / "pointnet2").exists(),
        "graspnetAPI_source_exists": (PROJECT_ROOT / "third_party" / "graspnetAPI" / "graspnetAPI").exists(),
        "files": files,
        "gsnet_magic": _file_magic(detection / "gsnet.so"),
        "license_checker_magic": _file_magic(license_registration / "license_checker"),
        "binary_suffix_mismatch": bool(binary_suffix_mismatch),
        "dependencies": dependencies,
    }
    blocker_code, blocker_reason = classify_anygrasp_report(report)
    report["blocker_code"] = blocker_code
    report["blocker_reason"] = blocker_reason
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [
        f"blocker: {report['blocker_code']} - {report['blocker_reason']}",
        f"python: {report['python_version'].splitlines()[0]}",
        f"platform: {report['platform_platform']}",
        f"extension_suffixes: {report['extension_suffixes']}",
        f"sdk_root: {report['sdk_root']} exists={report['sdk_root_exists']}",
        f"pointnet2_source_exists: {report['pointnet2_source_exists']}",
        f"graspnetAPI_source_exists: {report['graspnetAPI_source_exists']}",
        f"binary_suffix_mismatch: {report['binary_suffix_mismatch']}",
        f"gsnet_magic: {report['gsnet_magic']}",
        f"license_checker_magic: {report['license_checker_magic']}",
        "files:",
    ]
    for name, info in report["files"].items():
        lines.append(f"  {name}: exists={info['exists']} size={info['size']} path={info['path']}")
    lines.append("dependencies:")
    for name, info in report["dependencies"].items():
        if info["ok"]:
            extra = ""
            if name == "torch":
                extra = f" cuda_available={info.get('cuda_available')} cuda={info.get('cuda_version')} devices={info.get('device_count')}"
            lines.append(f"  {name}: OK version={info.get('version')}{extra}")
        else:
            lines.append(f"  {name}: FAIL {info['error']}")
    return "\n".join(lines)


def report_to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2)
