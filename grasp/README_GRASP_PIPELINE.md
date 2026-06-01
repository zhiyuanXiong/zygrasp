# Grasp Pipeline Integration Notes

This project is now organized for copying to Ubuntu 20.04 and running the
closed-loop grasp pipeline there:

```text
RealSense RGB-D
-> official AnyGrasp SDK
-> candidate sorting
-> T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp
-> safety filtering
-> AUBO + EG2-4C execution
-> manual and/or gripper-state feedback verifier
```

Real hardware remains disabled unless `--execute` is passed together with the
explicit confirmation flags.

## Ubuntu Quick Path

On the staging machine, create a deploy archive:

```bash
bash scripts/run_ubuntu_closed_loop.sh package
bash scripts/run_ubuntu_closed_loop.sh package --apply
```

Check that the copied tree has all required deployment files:

```bash
bash scripts/run_ubuntu_closed_loop.sh readiness
```

Run the no-hardware bringup gate sequence:

```bash
bash scripts/run_ubuntu_closed_loop.sh bringup
```

Collect a compact report bundle if bringup fails:

```bash
bash scripts/run_ubuntu_closed_loop.sh diagnostics
```

Run preflight first:

```bash
bash scripts/run_ubuntu_closed_loop.sh preflight --check-license
```

Verify the official AnyGrasp example demo before RealSense/AUBO integration:

```bash
bash scripts/run_ubuntu_closed_loop.sh official-demo --prepare --check-license --run-demo
```

This is still a no-hardware check. It prepares the detection demo layout, runs
the license checker, and classifies failures with the task A-I blocker codes.

After that succeeds, run the same official example data through this project's
provider and closed-loop planning path:

```bash
bash scripts/run_ubuntu_closed_loop.sh example-infer
bash scripts/run_ubuntu_closed_loop.sh example-plan
```

`example-infer` writes a candidate package under `output/anygrasp_example`.
`example-plan` uses `--execution-stage plan-only`, so it does not construct
robot/gripper objects.

For first-time Ubuntu setup, use:

```bash
bash scripts/setup_ubuntu20_anygrasp.sh
```

The setup script now writes a no-hardware bringup manifest after preflight.
Use `SKIP_BRINGUP=1` to skip that report, or `RUN_BRINGUP_EXAMPLE=1` to also
run the official demo and project example path.

Run a dry-run closed loop from RealSense:

```bash
bash scripts/run_ubuntu_closed_loop.sh dry-run
```

Run real hardware only after AnyGrasp visualization, calibration, TCP, AUBO,
and EG2-4C bringup have all passed:

```bash
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh plan-only
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh review-calibration --approve --operator "<name>" --note "T_base_camera revalidated and TCP checked"
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh visualize-candidates --show
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh review-candidates --approve --operator "<name>" --note "Open3D candidates are on the object and approach is clear"
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh pre-grasp
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh approach
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh empty-path
bash scripts/run_ubuntu_closed_loop.sh pre-execute
bash scripts/run_ubuntu_closed_loop.sh execute
```

`plan-only` is an explicit dry-run and never passes `--execute`; it logs the
candidate transform and safety-checked path without constructing robot/gripper
objects. Only `execute` performs the full close-and-verify grasp. The
motion-producing staged modes are for onsite bringup: pre-grasp only,
approach-and-retreat, and an empty full path without gripper motion.
The motion-producing staged wrappers and `execute` automatically run the
read-only `pre-execute` gate first unless `SKIP_PRE_EXECUTE_GATE=1` is set.
The gate also requires `output/calibration_review.json`,
`output/candidate_visualization.json`, and `output/candidate_review.json`, so
calibration/TCP, Open3D candidate visualization, and visual candidate approval
are recorded before hardware motion.

Hardware smoke checks before full execution:

```bash
bash scripts/run_ubuntu_closed_loop.sh hardware-summary
bash scripts/run_ubuntu_closed_loop.sh aubo-state --execute --confirm-real-hardware
AUBO_SAFE_POINT='0.30,0.00,0.35' bash scripts/run_ubuntu_closed_loop.sh aubo-safe-point --execute --confirm-real-hardware --confirm-aubo-motion
bash scripts/run_ubuntu_closed_loop.sh gripper-state --execute --confirm-real-hardware
```

The live checks write `output/hardware_smoke/aubo_state.json`,
`output/hardware_smoke/aubo_safe_point.json`,
`output/hardware_smoke/gripper_state.json`,
`output/hardware_smoke/gripper_open.json`, and
`output/hardware_smoke/gripper_close.json`. `pre-execute` and `execute` require
fresh non-dry-run AUBO state, AUBO safe-point motion, gripper-state, and
gripper open/close motion reports by default. Set `REQUIRE_AUBO_MOTION_SMOKE=0`
or `REQUIRE_GRIPPER_MOTION_SMOKE=0` only for controlled offline debugging.

The execute wrapper uses `--verifier gripper_state` by default and keeps
`mock` forbidden with `--execute`. For first onsite attempts, override with
`EXECUTE_VERIFIER=manual` or pass
`--verifier composite --composite-verifiers manual,gripper_state`.

## Key Paths

```text
third_party/anygrasp_sdk
third_party/aubo
config/robot.yaml
config/gripper.yaml
config/grasp_safety.yaml
calibration/T_base_camera.npy
calibration/T_grasp_tcp.npy
```

Default Ubuntu hardware values:

```text
AUBO: 192.168.1.199:8899
AUBO SDK root: third_party/aubo
EG2-4C serial: /dev/ttyUSB0
EG2-4C baudrate: 115200
```

`T_base_camera.npy` must match the current camera mount. `T_grasp_tcp.npy` must
be measured for the mounted EG2-4C before real execution.

## Important Files

- `run_closed_loop_grasp.py`: main state machine.
- `linux_preflight.py`: Ubuntu readiness report.
- `providers/anygrasp_provider.py`: official SDK wrapper based on demo.py.
- `realsense_capture.py`: RGB-D capture and intrinsics export.
- `aubo_driver.py`: AUBO SDK/wrapper adapter.
- `inspire_gripper_driver.py`: EG2-4C packet commands and getstate parser.
- `success_detection.py`: manual/mock/gripper-state/composite verifier interfaces.
- `hardware_smoke.py`: AUBO/EG2-4C independent bringup checks.
- `scripts/setup_ubuntu20_anygrasp.sh`: Ubuntu environment and SDK prep.
- `docs/ubuntu20_deployment.md`: copy-to-Ubuntu deployment sequence.

## Manual Commands

Prepare AnyGrasp demo layout on Ubuntu:

```bash
bash scripts/run_ubuntu_closed_loop.sh official-demo --prepare --check-license --run-demo
```

Run official example RGB-D through the project provider:

```bash
bash scripts/run_ubuntu_closed_loop.sh example-infer
bash scripts/run_ubuntu_closed_loop.sh example-plan
```

Run closed-loop dry-run with live RealSense:

```bash
python grasp/run_closed_loop_grasp.py \
  --provider anygrasp \
  --observation-source realsense \
  --T-base-camera calibration/T_base_camera.npy \
  --T-grasp-tcp calibration/T_grasp_tcp.npy \
  --dry-run \
  --verifier mock
```

In `anygrasp` mode the runner saves the generated candidate package to
`output/top_grasp.npy`, `output/top_grasps.npy`,
`output/top_grasps_metadata.json`, plus a per-round copy under
`output/closed_loop_round_XXX/`. The execution log records those paths so a
dry-run or real attempt can be reviewed against the exact RGB-D frame and
candidate matrix that drove it.

If the official AnyGrasp demo workspace crop is too narrow for the onsite
camera view, set the camera-frame crop explicitly:

```bash
ANYGRASP_WORKSPACE_LIMITS='-0.4,0.4,-0.3,0.3,0.05,1.2' \
bash scripts/run_ubuntu_closed_loop.sh dry-run
```

The six values are `xmin,xmax,ymin,ymax,zmin,zmax` in meters in the camera
frame. The same runner also accepts `ANYGRASP_TOP_DOWN=1`,
`ANYGRASP_DENSE=1`, `ANYGRASP_NO_OBJECT_MASK=1`, and
`ANYGRASP_NO_COLLISION=1` for controlled onsite debugging.

Run real execution only after checklist sign-off:

```bash
python grasp/run_closed_loop_grasp.py \
  --provider anygrasp \
  --observation-source realsense \
  --T-base-camera calibration/T_base_camera.npy \
  --T-grasp-tcp calibration/T_grasp_tcp.npy \
  --execute \
  --confirm-real-hardware \
  --confirm-calibration \
  --confirm-tcp \
  --gripper-close-mode min \
  --gripper-power 400 \
  --verifier gripper_state
```

`gripper_state` attaches to the same EG2-4C driver instance used for execution
and reads `getstate` after closing. By default it treats status `6`
(`force_control_stop`) with no fault and `opening_raw >= 20` as success.
