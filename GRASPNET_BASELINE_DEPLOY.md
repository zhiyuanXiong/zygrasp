# GraspNet Baseline Deployment

This project vendors:

- `third_party/graspnet-baseline`: GraspNet-1Billion baseline model.
- `third_party/graspnetAPI`: API used by demo/test output handling.

The baseline is a PointNet++ based 6-DoF grasp detector. It normally uses PyTorch plus two native extensions:

- `pointnet2`, CUDA-only in this repo.
- `knn_pytorch`, CPU/CUDA extension.

This checkout includes slower PyTorch fallbacks for both extension paths so imports, model construction, and small inference smoke tests can run before the native extensions are built. Build the native extensions for normal demo speed and production-style inference.

## Current Machine Status

Detected during deployment:

- Usable GPU driver: RTX 4060 Laptop, driver CUDA support 12.7.
- Project-local conda env: `D:\anygrasp\.conda\envs\anygrasp`, Python `3.10.20`, PyTorch `2.7.1+cu118`.
- Missing system compiler pieces: `nvcc`, `CUDA_HOME`, and Visual Studio C++ Build Tools were not found.
- Official RealSense checkpoint is present at `checkpoints\graspnet-baseline\checkpoint-rs.tar`.
- Headless demo verification passed with the vendored example RGB-D data:
  - `-CollisionThresh -1`: loaded epoch 18 checkpoint and produced 50 grasps.
  - `-CollisionThresh 0.01`: loaded epoch 18 checkpoint and produced 18 grasps after collision filtering.
  - In the project-local `anygrasp` environment, the fallback PointNet++ path can import and load the checkpoint, but full rank inference is not reliable until the native CUDA extensions are built.

Because the native `pointnet2` operator is CUDA-only, the fast extension build cannot complete until CUDA Toolkit and C++ Build Tools are installed. The fallback operators let the model run, but they are much slower.

## Recommended Setup

Use the project-local `anygrasp` environment:

```powershell
.\scripts\deploy_graspnet_baseline.ps1 -InstallPackages
```

If PowerShell blocks local scripts, run them through:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\deploy_graspnet_baseline.ps1 -InstallPackages
```

Then install system build tools:

- Visual Studio 2022 Build Tools with "Desktop development with C++".
- CUDA Toolkit compatible with PyTorch CUDA 11.8, preferably CUDA 11.8 for this env.
- `CUDA_HOME` pointing to the CUDA install root, for example `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8`.

After that, build the native extensions:

```powershell
.\scripts\deploy_graspnet_baseline.ps1 -BuildExtensions
```

Or do everything in one pass after system tools are ready:

```powershell
.\scripts\deploy_graspnet_baseline.ps1 -Full
```

## Checkpoints

The official RealSense checkpoint has already been downloaded to:

```text
checkpoints\graspnet-baseline\checkpoint-rs.tar
```

Official checkpoint names:

- `checkpoint-rs.tar`: trained on RealSense data, recommended for demo/transfer.
- `checkpoint-kn.tar`: trained on Kinect data.

## Run Demo

The demo uses the vendored example RGB-D data in `third_party/graspnet-baseline/doc/example_data`.

```powershell
.\scripts\run_graspnet_demo.ps1 -CheckpointPath .\checkpoints\graspnet-baseline\checkpoint-rs.tar
```

If PowerShell blocks the script:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\scripts\run_graspnet_demo.ps1 -CheckpointPath .\checkpoints\graspnet-baseline\checkpoint-rs.tar
```

The Open3D visualizer should show the point cloud and top predicted gripper poses.

Without the native extensions, imports and small checks can run through the PyTorch fallbacks, but full rank inference can run out of memory on an 8GB GPU. Build `pointnet2._ext` and `knn_pytorch` before using production settings such as `-NumPoint 20000 -NumView 300`. The checkpoint file is still required.

## Notes

The vendored baseline source has small compatibility changes for modern PyTorch:

- C++ extension tensor access changed from `data<T>()` to `data_ptr<T>()`.
- `torch.load(..., weights_only=False)` is used for old checkpoint files on PyTorch 2.6+.
- `graspnetAPI` now lazily imports the heavy evaluation modules, so demo use of `GraspGroup` does not require the full evaluation dependency stack.
- `GraspGroup.nms()` has a NumPy fallback if the optional `grasp_nms` package is not installed.
- `pointnet2_utils.py` has inference-only PyTorch fallbacks for the PointNet++ operators when `pointnet2._ext` is not built.
- `knn_modules.py` has a PyTorch fallback when `knn_pytorch` is not built.

For full benchmark evaluation, install `graspnetAPI` with dependencies and provide the full GraspNet dataset:

```powershell
.\scripts\deploy_graspnet_baseline.ps1 -InstallApiEditable
```

Some evaluation dependencies are old/heavy, so the default deployment keeps demo dependencies separate.
