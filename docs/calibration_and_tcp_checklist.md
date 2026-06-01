# Calibration And TCP Checklist

## Coordinate Contract

The execution transform is:

```text
T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp
```

Definitions:

- `T_camera_grasp`: AnyGrasp grasp frame pose in camera frame.
- `T_base_camera`: camera frame pose in AUBO base frame.
- `T_grasp_tcp`: fixed transform from AnyGrasp grasp frame to the real robot TCP frame.
- Length unit: meters.
- Rotations: 3x3 orthonormal matrices with determinant near `1`.
- Homogeneous transform last row: `[0, 0, 0, 1]`.

## Validation Command

Dry-run only, using identity TCP:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\validate_transforms.py --T-base-camera .\calibration\T_base_camera.npy --allow-identity-tcp-dry-run
```

With a real TCP calibration file:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\validate_transforms.py --T-base-camera .\calibration\T_base_camera.npy --T-grasp-tcp .\calibration\T_grasp_tcp.npy --T-camera-grasp .\output\top_grasp.npy
```

## Legacy E:/Grasp TCP Offset

The old `E:\Grasp` project has TCP/grasp offset information, but it is
integrated into the pick formula instead of saved as `T_grasp_tcp.npy`.

Old evidence:

```text
E:/Grasp/demo_test_AUBO_grasp.py:
T_grasp_B = translation(0.0009, 0.0029, tool_length)
tool_length = 0.175 for tracking_data_name=0512_1
T_move_pick = T_obj_base @ inv(T_grasp_B)

E:/Grasp/auto_pose/grasp/shiyan.py and shissyan.py:
tool_length = 0.17
T_move_pick = T_objB_base @ inv(T_grasp_B)
```

Generate the closed-loop TCP candidate:

```bash
bash scripts/run_ubuntu_closed_loop.sh legacy-tcp
```

or on Windows:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\calibration\legacy_tcp_from_grasp.py --profile grasp_0512_1 --output .\calibration\T_grasp_tcp_legacy_0512_1.npy
```

This writes:

```text
calibration/T_grasp_tcp_legacy_0512_1.npy
calibration/T_grasp_tcp_legacy_0512_1.txt
calibration/T_grasp_tcp_legacy_0512_1.json
```

Use it only after onsite frame-direction review:

```bash
REQUIRE_TCP=1 T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh preflight --check-license
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh dry-run
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh review-calibration --approve --operator "<name>" --note "T_base_camera revalidated and legacy TCP direction checked"
```

If onsite checks confirm the AnyGrasp grasp frame matches the old object/grasp
frame convention, copy or rename the verified matrix to
`calibration/T_grasp_tcp.npy`. Until then it remains a legacy-derived candidate,
not a fresh physical TCP measurement.

## Onsite Checks Before Real Motion

1. Confirm the camera mount has not moved since `T_base_camera` was captured.
2. Re-run hand-eye calibration if the camera, robot base, table, or calibration board setup changed.
3. Confirm `T_base_camera` direction by projecting a known camera-frame point into robot base frame.
4. Measure and save `T_grasp_tcp.npy` for the actual EG2-4C mount and TCP convention.
5. Verify TCP z/approach direction matches `safety_guard.make_pre_grasp`.
6. Run `validate_transforms.py` with a known safe `T_camera_grasp`.
7. Run `review-calibration --approve` to write `output/calibration_review.json`.
8. Dry-run the closed-loop script and inspect pre-grasp, grasp, lift, and retreat poses.
9. Use real robot motion only after the dry-run trajectory is manually confirmed.

## Hard Rule

Identity `T_grasp_tcp` is named and treated as `identity_for_dry_run_only`.
It must not be used with `--execute`.
