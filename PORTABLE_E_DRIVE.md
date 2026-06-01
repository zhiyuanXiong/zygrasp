# Portable AnyGrasp Project

This project is intended to run from its own root directory, for example:

```text
E:\anygrasp
```

Most scripts locate the project root from their own path, so the same commands work after moving from `D:\anygrasp` to `E:\anygrasp`.

## Quick Check

From the project root:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\deploy_graspnet_baseline.ps1
```

The script should print:

```text
Conda env path: E:\anygrasp\.conda\envs\anygrasp
```

## Environment

The copied `.conda\envs\anygrasp` environment may work directly on the same machine. If Python or packages fail after moving drives, rebuild the environment in place:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\rebuild_anygrasp_env.ps1 -Force
```

To refresh the environment spec before copying:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\export_anygrasp_env.ps1
```

## GraspNet Demo

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\run_graspnet_demo.ps1 -CheckpointPath .\checkpoints\graspnet-baseline\checkpoint-rs.tar
```

Full GraspNet rank inference still requires native extensions:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\build_graspnet_extensions.ps1
```

That build needs CUDA Toolkit 11.8 and Visual Studio C++ Build Tools installed on the machine.

## Robot Pipeline Dry Run

```powershell
conda run -p .\.conda\envs\anygrasp python .\grasp\run_grasp_plan.py --example --robot aubo --T-base-camera .\calibration\T_base_camera.npy --gripper-port COM3
```

The old project at `E:\Grasp` is only used as a reference source for AUBO/gripper wrappers. It is not modified by these scripts.

## RealSense Capture

To reuse the existing Any6D RealSense capture workflow:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\run_any6d_realsense_capture.ps1
```

Default output:

```text
E:\anygrasp\input\any6d_realsense
```

The Any6D capture script is read from:

```text
E:\Auto_code\Auto-claude-code-research-in-sleep-main\Any6D-main-codex\archive\entrypoints\capture_realsense2.py
```
