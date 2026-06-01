# EG2-4C Gripper Notes for GraspNet Integration

This folder summarizes how to connect the current GraspNet perception output to an Inspire Robots EG2-4C series electric gripper.

## Current Status

The GraspNet side can already produce candidate 6D grasp poses and visualize them with Open3D:

```powershell
powershell.exe -ExecutionPolicy Bypass -File ..\scripts\run_graspnet_demo.ps1 -CheckpointPath ..\checkpoints\graspnet-baseline\checkpoint-rs.tar -DataDir ..\third_party\graspnet-baseline\doc\example_data -CollisionThresh 0.01
```

That is only the perception stage. A real robot grasp still needs:

- RGB-D camera live capture.
- Hand-eye calibration from camera frame to robot base frame.
- Conversion from GraspNet gripper pose to robot TCP pose.
- Robot motion planning: pre-grasp, approach, close, lift, retreat.
- EG2-4C serial/Modbus command layer.

## EG2-4C Interface Summary

The EG2-4C series is an Inspire Robots two-finger servo electric gripper. Public product materials indicate it is intended for industrial gripping and is controlled through a serial industrial interface. The exact register map, baud rate, force range, position range, and status bits must be taken from the matching official user manual for your exact EG2-4C model/firmware.

Local assets currently found under `D:\anygrasp\lisence` are for AnyGrasp SDK, not for this gripper.

## Coordinate Pipeline

GraspNet returns a grasp in the camera/point-cloud coordinate frame:

```text
T_camera_grasp
```

The robot needs a TCP target in robot base frame:

```text
T_base_tcp = T_base_camera * T_camera_grasp * T_grasp_tcp
```

Required calibration/transforms:

- `T_base_camera`: hand-eye calibration.
- `T_grasp_tcp`: fixed transform between GraspNet gripper frame and your physical EG2-4C TCP frame.

## Width Mapping

GraspNet predicts grasp width in meters. The gripper controller usually expects a target position value in its own units.

You need to calibrate:

```text
grasp_width_m -> gripper_position_command
```

A simple linear mapping is usually enough to start:

```text
position = round((width_m - width_min_m) / (width_max_m - width_min_m) * (pos_open - pos_closed) + pos_closed)
```

Clamp the command to the official position range.

## Recommended Execution Sequence

1. Open gripper to a safe width.
2. Move robot to pre-grasp pose, offset along the negative approach axis.
3. Move linearly to grasp pose.
4. Close gripper to target width or until force/contact threshold.
5. Lift along robot/world up direction.
6. Move to place pose.
7. Open gripper.

## Safety Checklist

- Start with dry-run logging only.
- Test gripper open/close without robot motion.
- Test robot motion without closing the gripper.
- Use low speed and force limits.
- Keep emergency stop reachable.
- Verify all transforms with visualization before execution.

## Files

- `eg2_4c_driver_stub.py`: dry-run first control skeleton for a future serial/Modbus EG2-4C driver.
- `README_EG2_4C_GraspNet.md`: this integration note.

## Sources

- Inspire Robots EG2-4C product page: https://www.inspire-robots.com/dexterous%20hands/eg2-4c-series/
- Inspire Robots EG2 industrial version user manual PDF found via the product site/download materials.
