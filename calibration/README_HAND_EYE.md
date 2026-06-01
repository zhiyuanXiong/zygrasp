# Hand-Eye Calibration for Grasp Execution

这个目录用于整理真实抓取需要的手眼标定。

GraspNet 输出的是相机坐标系下的抓取位姿：

```text
T_camera_grasp
```

机械臂执行需要机器人 base 坐标系下的 TCP 位姿：

```text
T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp
```

所以必须有：

```text
T_base_camera.npy
```

## 从 E:\Grasp 复用的内容

旧项目里已经有两组标定数据：

```text
E:\Grasp\calibration\img\0430
E:\Grasp\calibration\img\0512_1
```

每组里面有：

```text
camera_calibration_pose\0.npy ... 19.npy   # 机械臂末端位姿，4x4
r.txt                                      # 标定板在相机下的旋转向量
t.txt                                      # 标定板在相机下的平移，旧项目里单位是 mm
Tcb.npy                                    # 旧项目已经算出的手眼结果
```

本目录里的 `hand_eye_calibration.py` 是从 `E:\Grasp\calibration\calibration.py` 的手眼标定函数抽出来重写的清晰版本。

## 快速复算旧数据

使用 0512_1 数据复算：

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\hand_eye_calibration.py --dataset E:\Grasp\calibration\img\0512_1 --output .\calibration\T_base_camera_0512_1.npy
```

使用 0430 数据复算：

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\hand_eye_calibration.py --dataset E:\Grasp\calibration\img\0430 --output .\calibration\T_base_camera_0430.npy
```

## 直接导出旧项目已有 Tcb.npy

如果你信任旧项目已经算好的 `Tcb.npy`，可以直接复制/转换成抓取系统默认使用的名字：

```powershell
Copy-Item E:\Grasp\calibration\img\0512_1\Tcb.npy .\calibration\T_base_camera.npy
```

然后抓取计划里传：

```powershell
--T-base-camera .\calibration\T_base_camera.npy
```

## hand-in-eye / hand-to-eye 怎么选

旧项目默认 `is_hand_in_eye=False`，也就是相机固定在外部，眼在手外。

- 相机固定在机器人外面：使用默认 `--mode hand-to-eye`
- 相机装在机械臂末端：使用 `--mode hand-in-eye`

## 注意

标定结果的方向必须和抓取脚本一致。这里输出文件名叫 `T_base_camera.npy`，表示：

```text
相机坐标点 -> 机器人 base 坐标点
```

如果发现机械臂往反方向走，通常是矩阵方向、相机坐标系或 TCP 修正方向错了，不要硬调抓取点，先回到标定检查。

## RealSense capture and point cloud

Any6D-style RealSense capture is integrated in:

```text
calibration\capture_realsense2.py
```

It saves aligned color/depth, camera intrinsics, and point clouds for each
calibration photo:

```text
calibration\realsense_dataset\camera_calibration_images\left\00.png
calibration\realsense_dataset\camera_calibration_images\right\depth_00.png
calibration\realsense_dataset\point_clouds\points_00.npy
calibration\realsense_dataset\intrinsics.json
calibration\realsense_dataset\cam_K.txt
```

Run:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\capture_realsense2.py
```

Press `SPACE` to save one sample, `ESC` to quit. To also save colored `.ply`:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\capture_realsense2.py --save-ply
```

To save AUBO end pose together with each RealSense frame:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\capture_realsense2.py --save-robot-pose --execute
```
