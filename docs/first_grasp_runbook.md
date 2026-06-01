# First Grasp Runbook

This runbook lists the code paths used for the first Ubuntu 20.04 closed-loop
grasp. It is intentionally operational: use `scripts/run_ubuntu_closed_loop.sh`
as the entry point and avoid calling lower-level modules directly during
onsite bringup.

## One Entry Point

```bash
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh first-status
```

`first-status` is read-only. It checks saved reports and logs, then prints the
next command to run. It does not connect to AUBO, does not open the EG2-4C
serial port, and does not run AnyGrasp inference.

## Code Used During Grasp

| Stage | Main code | Purpose | Main evidence |
| --- | --- | --- | --- |
| Ubuntu copy/readiness | `grasp/deployment_readiness.py` | Confirms required scripts, SDK files, configs, calibration candidates, and wrapper modes are present. | readiness stdout |
| Environment preflight | `grasp/linux_preflight.py` | Checks Ubuntu runtime imports, CUDA/PyTorch, AnyGrasp static blockers, RealSense/serial imports, and transform files. | preflight stdout |
| Official AnyGrasp demo | `scripts/check_anygrasp_official_demo.py` | Prepares SDK demo layout, checks license, runs official detection demo on example data when requested. | bringup manifest |
| Live observation | `grasp/realsense_capture.py` | Captures RGB-D, intrinsics, and optional verification frames. | execution log and saved candidate metadata |
| AnyGrasp provider | `grasp/providers/anygrasp_provider.py` | Converts RGB-D to points/colors, calls official `AnyGrasp.get_grasp`, runs NMS/sort, returns candidates. | `output/top_grasps_metadata.json` |
| Candidate format | `grasp/grasp_types.py` | Stores `T_camera_grasp`, width, score, rank, source, and metadata. | `output/top_grasp.npy`, `output/top_grasps.npy` |
| Transform/safety | `grasp/transforms.py`, `grasp/safety_guard.py`, `config/grasp_safety.yaml` | Computes `T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp` and checks workspace, height, speed, and path. | execution log safety section |
| Main closed loop | `grasp/run_closed_loop_grasp.py` | Runs observation, inference/replay, candidate retry, path planning, robot/gripper execution, verification, and re-inference retry. | `output/closed_loop_execution_log.json` |
| AUBO driver | `grasp/aubo_driver.py`, `config/robot.yaml` | Connects to AUBO and sends low-speed linear/pose moves only after explicit execute confirmations. | hardware smoke and execution log |
| EG2-4C driver | `grasp/inspire_gripper_driver.py`, `config/gripper.yaml` | Sends the old `E:\Grasp` compatible gripper packets: `movemax(1000)`, `movemin(500, 400)`, `getstate`. | hardware smoke and gripper feedback |
| Success detection | `grasp/success_detection.py` | Uses manual, gripper-state, vision, or composite verification and triggers retry on failure. | attempt verification log |
| Final gate | `scripts/check_pre_execute_gate.py` | Read-only consistency gate for bringup, live hardware smoke, calibration review, candidate visualization/review, and latest log. | pre-execute stdout |
| Diagnostics | `scripts/collect_ubuntu_diagnostics.py` | Bundles reports/logs for offboard triage without copying checkpoints, SDK binaries, datasets, or license files. | diagnostics zip |

## Normal Onsite Order

```bash
bash scripts/run_ubuntu_closed_loop.sh readiness
bash scripts/run_ubuntu_closed_loop.sh bringup --check-license --prepare-demo --run-official-demo
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh dry-run
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh plan-only
bash scripts/run_ubuntu_closed_loop.sh aubo-state --execute --confirm-real-hardware
AUBO_SAFE_POINT='x,y,z' bash scripts/run_ubuntu_closed_loop.sh aubo-safe-point --execute --confirm-real-hardware --confirm-aubo-motion
bash scripts/run_ubuntu_closed_loop.sh gripper-state --execute --confirm-real-hardware
bash scripts/run_ubuntu_closed_loop.sh gripper-open --execute --confirm-real-hardware --confirm-gripper-motion
bash scripts/run_ubuntu_closed_loop.sh gripper-close --execute --confirm-real-hardware --confirm-gripper-motion
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh review-calibration --approve --operator "<name>" --note "checked onsite"
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh visualize-candidates --show
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh review-candidates --approve --operator "<name>" --note "candidate checked"
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh pre-execute
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh pre-grasp
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh approach
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh empty-path
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh first-status
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh execute
```

Only run `execute` after `first-status` reports
`ready_for_first_full_execute: True` and the final human safety review is done.

## Failure Triage

- If AnyGrasp/license/CUDA fails, inspect the bringup manifest and run
  `bash scripts/run_ubuntu_closed_loop.sh diagnostics`.
- If RealSense candidates are wrong, inspect `output/top_grasps_metadata.json`
  and rerun `visualize-candidates --show`.
- If transforms or TCP are suspicious, rerun `review-calibration` only after
  physically checking `T_base_camera` and `T_grasp_tcp`.
- If AUBO or EG2-4C fails, rerun only the relevant hardware smoke command.
- If a real grasp fails, inspect `output/closed_loop_execution_log.json`; the
  runner records the failed candidate, reason, retreat, and retry path.
