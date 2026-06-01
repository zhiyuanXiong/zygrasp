# zygrasp 主线重点文件导航

这个文件用于在 VS Code 里快速标记和打开主线重点代码。  
VS Code 默认不能直接给左侧文件树里的某个文件名单独改颜色，所以这里用 Markdown 彩色标签来做“重点文件地图”。打开本文件后，直接点击文件名就能跳转。

## 颜色说明

- <span style="color:#d32f2f">红色：主线入口和闭环抓取核心，最重要。</span>
- <span style="color:#1976d2">蓝色：RealSense 输入、RGB-D 保存和点云处理。</span>
- <span style="color:#7b1fa2">紫色：GraspNet/AnyGrasp 抓取位姿候选生成。</span>
- <span style="color:#f57c00">橙色：安全检查、抓取路径和坐标变换。</span>
- <span style="color:#388e3c">绿色：AUBO 机械臂、夹爪和真实硬件执行。</span>
- <span style="color:#0097a7">青色：离线 demo、部署检查和辅助脚本。</span>

## <span style="color:#d32f2f">红色：主线抓取入口</span>

- [run_grasp.py](run_grasp.py)  
  项目主目录的薄入口。默认补上 `--provider graspnet`、`--observation-source realsense`、`--visual-select-candidate`，然后调用真正的闭环主程序。

- [grasp/run_closed_loop_grasp.py](grasp/run_closed_loop_grasp.py)  
  闭环抓取主流程。负责采集 RealSense、调用抓取位姿模型、Open3D 可视化选择、坐标变换、安全检查、机械臂和夹爪执行。

## <span style="color:#1976d2">蓝色：RealSense 输入和 RGB-D 数据</span>

- [grasp/realsense_capture.py](grasp/realsense_capture.py)  
  RealSense 拍 RGB 图、深度图、相机内参，并保存到 `input/realsense_runs/rs_xxxxxx/`。

- [grasp/rgbd_utils.py](grasp/rgbd_utils.py)  
  RGB-D、深度图、点云相关工具函数。demo 和主流程都会间接依赖这类能力。

## <span style="color:#7b1fa2">紫色：抓取候选和权重调用</span>

- [grasp/providers/graspnet_provider.py](grasp/providers/graspnet_provider.py)  
  GraspNet Baseline 推理入口。用 `checkpoints/` 里的 GraspNet 权重生成 top grasp candidates。

- [grasp/providers/anygrasp_provider.py](grasp/providers/anygrasp_provider.py)  
  AnyGrasp SDK 推理入口。需要 AnyGrasp license 能通过时才适合真实调用。

- [grasp/providers/base.py](grasp/providers/base.py)  
  抓取候选 provider 的统一接口定义。

- [grasp/providers/replay_provider.py](grasp/providers/replay_provider.py)  
  回放已保存的候选位姿，用于复现实验和调试。

- [grasp/providers/mock_provider.py](grasp/providers/mock_provider.py)  
  没有模型或硬件时的模拟候选。

## <span style="color:#f57c00">橙色：安全、路径和坐标变换</span>

- [grasp/safety_guard.py](grasp/safety_guard.py)  
  抓取路径规划和安全检查。当前路径是 `pre-grasp -> grasp -> lift -> retreat`，并检查工作空间、高度、TCP 方向。

- [grasp/transforms.py](grasp/transforms.py)  
  4x4 位姿矩阵、标定矩阵等坐标变换工具。

- [grasp/grasp_types.py](grasp/grasp_types.py)  
  `GraspCandidate` 等抓取候选数据结构。

- [grasp/success_detection.py](grasp/success_detection.py)  
  抓取成功检测接口，目前可用于闭环判断是否需要下一轮。

## <span style="color:#388e3c">绿色：机械臂、夹爪和硬件</span>

- [grasp/aubo_driver.py](grasp/aubo_driver.py)  
  AUBO 机械臂驱动封装。把 4x4 `T_base_tcp` 转成 AUBO SDK 的位姿命令，执行直线运动。

- [grasp/inspire_gripper_driver.py](grasp/inspire_gripper_driver.py)  
  因时 Inspire 夹爪串口控制。负责打开、闭合、按目标开口宽度运动。

- [grasp/hardware_config.py](grasp/hardware_config.py)  
  硬件配置加载和参数组织。

- [grasp/hardware_smoke.py](grasp/hardware_smoke.py)  
  现场硬件冒烟测试。连接真实机械臂和夹爪前后可以用来检查基础通信。

## <span style="color:#0097a7">青色：离线 demo 和辅助脚本</span>

- [scripts/demo_rsr_grasp_open3d.py](scripts/demo_rsr_grasp_open3d.py)  
  离线 RGB-D 抓取位姿可视化 demo。输入已有 `input/rsr` 图片，显示 top 5 抓取位姿，不控制机械臂、不闭环、不做真实抓取。

- [scripts/run_ubuntu_closed_loop.sh](scripts/run_ubuntu_closed_loop.sh)  
  Ubuntu 上启动闭环抓取的 shell 脚本入口。

- [scripts/check_pre_execute_gate.py](scripts/check_pre_execute_gate.py)  
  真实执行前的安全门检查，避免没有确认硬件和标定就误执行。

- [scripts/review_calibration.py](scripts/review_calibration.py)  
  检查标定文件是否合理。

- [scripts/review_candidate_package.py](scripts/review_candidate_package.py)  
  检查抓取候选包内容。

- [scripts/visualize_candidate_package.py](scripts/visualize_candidate_package.py)  
  可视化已经保存的抓取候选包。

## 推荐阅读顺序

1. [run_grasp.py](run_grasp.py)
2. [grasp/run_closed_loop_grasp.py](grasp/run_closed_loop_grasp.py)
3. [grasp/realsense_capture.py](grasp/realsense_capture.py)
4. [grasp/providers/graspnet_provider.py](grasp/providers/graspnet_provider.py)
5. [grasp/safety_guard.py](grasp/safety_guard.py)
6. [grasp/aubo_driver.py](grasp/aubo_driver.py)
7. [grasp/inspire_gripper_driver.py](grasp/inspire_gripper_driver.py)
8. [scripts/demo_rsr_grasp_open3d.py](scripts/demo_rsr_grasp_open3d.py)

## VS Code 里怎么用

1. 打开本文件：`MAIN_FLOW_FILES.md`。
2. 右上角点击 Markdown Preview，可以看到彩色标签。
3. 按住 Ctrl 点击文件名，可以跳转到对应代码。
4. 可以把本文件固定在标签页，作为 zygrasp 的主线导航。

如果你想在代码里也有明显标记，可以安装 VS Code 插件 `Todo Tree`，然后搜索 `TODO-MAIN`、`TODO-HARDWARE`、`TODO-SAFETY` 这类注释标签。
