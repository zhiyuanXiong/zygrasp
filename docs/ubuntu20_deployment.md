# Ubuntu 20.04 Deployment

This project is prepared to be copied to Ubuntu 20.04 and run as one closed-loop
package. The Windows workspace is only a staging and no-hardware test
environment; official AnyGrasp inference must run on Linux because the SDK
libraries in this package are Linux `.so` binaries.

## 1. Copy And Enter

On the staging machine, create an audited archive instead of copying the whole
working tree by hand:

```bash
bash scripts/run_ubuntu_closed_loop.sh package
bash scripts/run_ubuntu_closed_loop.sh package --apply
```

The first command is dry-run and prints the manifest. The second writes
`output/deploy/anygrasp_ubuntu20_deploy_*.tar.gz`. The archive excludes local
environments, caches, pytest output, diagnostics, bringup logs, and hardware
smoke reports while keeping source, config, calibration candidates,
AnyGrasp/AUBO SDK files, checkpoints, license resources, tests, and docs.

On the Ubuntu 20.04 machine:

```bash
tar -xzf anygrasp_ubuntu20_deploy_*.tar.gz
cd /path/to/anygrasp
```

Expected bundled resources:

```text
third_party/anygrasp_sdk
third_party/aubo
third_party/graspnetAPI
lisence/checkpoint_detection.tar
lisence/checkpoint_tracking.tar
lisence/license_ZhiyuanXiong.zip
config/robot.yaml
config/gripper.yaml
config/grasp_safety.yaml
```

Before copying, or immediately after copying, run the package-readiness audit:

```bash
bash scripts/run_ubuntu_closed_loop.sh readiness
```

This checks that the deployable tree contains the AnyGrasp SDK layout,
checkpoints, license files, AUBO SDK files, config files, scripts, and
calibration files. It reports separate `ready_for_dry_run_copy` and
`ready_for_execute_copy` flags. A missing `calibration/T_grasp_tcp.npy` blocks
real execution but still allows dry-run bringup.

For a compact map of which code files participate in the first real grasp and
what report to inspect at each stage, keep `docs/first_grasp_runbook.md` open
while bringing up the Ubuntu machine.

When any bringup step fails, collect a compact diagnostics bundle:

```bash
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh diagnostics
```

The bundle is written under `output/diagnostics/` and zipped. It contains
readiness/preflight/hardware-summary reports, the read-only pre-execute gate
report, config files, calibration summaries, recent closed-loop logs,
candidate package files, calibration/candidate review reports, candidate
visualization reports, and hardware-smoke JSON reports when present. It
intentionally excludes checkpoints, datasets, SDK binaries, and license files.

For a single no-hardware gate report on a fresh Ubuntu machine, run:

```bash
bash scripts/run_ubuntu_closed_loop.sh bringup
```

This writes `output/bringup/ubuntu_bringup_*/manifest.json` and per-step
stdout/stderr files. By default it runs copy-readiness, runtime preflight, and
official demo checks without `--execute` and without robot/gripper motion. Add
`--check-license --prepare-demo --run-official-demo --run-example` only when
the Ubuntu environment is ready to run the Linux license checker and AnyGrasp
example inference.

If you want to reuse the old `E:\Grasp` integrated TCP/gripper offset, generate
the explicit new-format TCP candidate first:

```bash
bash scripts/run_ubuntu_closed_loop.sh legacy-tcp
```

This calls `calibration/legacy_tcp_from_grasp.py` and writes
`calibration/T_grasp_tcp_legacy_0512_1.npy` plus `.txt` and `.json` metadata.
It is derived from the old formula
`T_move_pick = T_obj_base @ inv(T_grasp_B)`, with the `0512_1` profile using
`tool_length=0.175`, `x=0.0009`, and `y=0.0029` meters.

## 2. Create Environment

The convenience installer creates a conda env, installs Python dependencies,
builds MinkowskiEngine and pointnet2, prepares the official SDK demo layout,
then runs preflight and writes a no-hardware bringup manifest.

```bash
bash scripts/setup_ubuntu20_anygrasp.sh
```

Useful overrides:

```bash
ENV_NAME=anygrasp PYTHON_VERSION=3.10 PYTHON_TAG=310 bash scripts/setup_ubuntu20_anygrasp.sh
INSTALL_SYSTEM_PACKAGES=1 bash scripts/setup_ubuntu20_anygrasp.sh
SKIP_TORCH=1 SKIP_MINKOWSKI=1 bash scripts/setup_ubuntu20_anygrasp.sh
REQUIRE_TCP=1 bash scripts/setup_ubuntu20_anygrasp.sh
SKIP_BRINGUP=1 bash scripts/setup_ubuntu20_anygrasp.sh
RUN_BRINGUP_EXAMPLE=1 bash scripts/setup_ubuntu20_anygrasp.sh
GRIPPER_CLOSE_MODE=hold GRIPPER_POWER=400 bash scripts/run_ubuntu_closed_loop.sh dry-run
```

`REQUIRE_TCP=1` should be used only after `calibration/T_grasp_tcp.npy` has been
measured for the mounted EG2-4C, or after the legacy candidate has been
explicitly reviewed and selected with `T_GRASP_TCP=...`.

`RUN_BRINGUP_EXAMPLE=1` additionally runs the official demo and project
example-provider path after setup. Keep it disabled until the Linux license
checker and SDK dependencies are expected to work.

If preflight reports blockers, the setup script still attempts to write the
bringup manifest before exiting non-zero. Check `output/bringup/` for the
combined report.

## 3. Preflight

```bash
conda activate anygrasp
bash scripts/run_ubuntu_closed_loop.sh preflight --check-license
```

The report must show no blocking issues before real execution. In particular:

```text
AnyGrasp blocker: I
torch CUDA available: True
pyrealsense2 import: OK
serial import: OK
AUBO SDK files present
T_base_camera valid
T_grasp_tcp valid before execute
```

For the final pre-execution check, require the real TCP file explicitly:

```bash
REQUIRE_TCP=1 T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh preflight --check-license
```

For the legacy-derived candidate from `E:\Grasp`, use:

```bash
REQUIRE_TCP=1 T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh preflight --check-license
```

## 4. Official AnyGrasp Demo

```bash
bash scripts/run_ubuntu_closed_loop.sh official-demo --prepare --check-license --run-demo
```

This prepares only the detection demo layout, runs the Linux license checker,
then runs the official `grasp_detection/demo.py` on bundled example data. It
does not connect to RealSense, AUBO, or EG2-4C.

For a report-only check that prints the exact commands without running the demo:

```bash
bash scripts/run_ubuntu_closed_loop.sh official-demo
```

Do not continue to robot execution until `official_demo_verified: True` and the
official demo produces reasonable grasp candidates on example data. If it
fails, the report classifies the blocker with the task1 A-I codes, for example
license, checkpoint, SDK binary, MinkowskiEngine, pointnet2, CUDA/PyTorch, or
platform incompatibility.

## 5. Provider Example Path

After the official demo succeeds, run the same bundled example RGB-D frame
through this project's AnyGrasp provider and candidate package writer:

```bash
bash scripts/run_ubuntu_closed_loop.sh example-infer
```

This writes `output/anygrasp_example/top_grasp.npy`,
`output/anygrasp_example/top_grasps.npy`, and
`output/anygrasp_example/top_grasps_metadata.json`. It still does not connect
to RealSense, AUBO, or EG2-4C.

Then verify that the candidate can enter the closed-loop transform and safety
path without constructing robot/gripper objects:

```bash
bash scripts/run_ubuntu_closed_loop.sh example-plan
```

`example-plan` uses `--observation-source example` and `--execution-stage
plan-only`. If the example pose is outside your current `T_base_camera` or
workspace config, treat that as a transform/safety configuration issue to
review before live RealSense bringup, not as permission to bypass safety gates.

For a full dry-run of the same example path using dry-run robot/gripper stubs:

```bash
bash scripts/run_ubuntu_closed_loop.sh example-dry-run
```

## 6. Live Dry-Run

Return to the project root:

```bash
cd /path/to/anygrasp
bash scripts/run_ubuntu_closed_loop.sh dry-run
```

This captures RealSense RGB-D, runs AnyGrasp, transforms candidates with
`T_base_camera` and dry-run `T_grasp_tcp` if unset, checks the configured
workspace, and logs planned pre-grasp/grasp/lift/retreat poses. It does not
connect to or move the robot.

If AnyGrasp returns no candidates because the default official demo crop is too
narrow for the mounted camera, widen the camera-frame crop:

```bash
ANYGRASP_WORKSPACE_LIMITS='-0.4,0.4,-0.3,0.3,0.05,1.2' bash scripts/run_ubuntu_closed_loop.sh dry-run
```

The values are `xmin,xmax,ymin,ymax,zmin,zmax` in meters. For controlled
debugging you may also set `ANYGRASP_TOP_DOWN=1`, `ANYGRASP_DENSE=1`,
`ANYGRASP_NO_OBJECT_MASK=1`, or `ANYGRASP_NO_COLLISION=1`. Keep collision
detection enabled for execution unless the resulting candidates have been
visually inspected.

## 7. Execute Gate

Before execution, complete the onsite checklist:

```text
AnyGrasp candidate visualization is correct
T_base_camera is revalidated for the mounted camera
calibration/T_grasp_tcp.npy is measured for the mounted EG2-4C, or the
legacy-derived TCP candidate has been checked against the real mounted gripper
output/calibration_review.json records the approved calibration/TCP review
AUBO read-state and low-speed safe-point tests pass
EG2-4C open/close/state tests pass
workspace is clear and emergency stop is confirmed
```

Use staged execution before the first grasp attempt:

```bash
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh plan-only
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh review-calibration --approve --operator "<name>" --note "T_base_camera revalidated; legacy TCP frame direction checked on mounted EG2-4C"
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh visualize-candidates --show
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh review-candidates --approve --operator "<name>" --note "Open3D candidates are on the object and approach is clear"
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh pre-grasp
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh approach
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh empty-path
```

`plan-only` is an explicit dry-run; it logs the candidate path without passing
`--execute` or constructing robot/gripper objects.
`review-calibration` records the required onsite `T_base_camera` and
`T_grasp_tcp` approval in `output/calibration_review.json`; it refuses
`--approve` if either transform file is invalid.
`visualize-candidates` validates the current package and writes
`output/candidate_visualization.json`; with `--show`, Open3D displays the
scene point cloud together with candidate grasp frames. The report records the
exact candidate, top grasp, metadata, and scene input paths.
`review-candidates` records the required human visual approval in
`output/candidate_review.json`; it refuses `--approve` if the current candidate
package does not pass validation and safety checks or the visualization report
is missing/not ok.
`pre-grasp` moves only to the pre-grasp pose. `approach` moves to the grasp pose
and retreats. `empty-path` runs pre-grasp, grasp, lift, and retreat without
opening or closing the EG2-4C. The `pre-grasp`, `approach`, and `empty-path`
wrappers run the same read-only `pre-execute` gate before any AUBO motion
unless `SKIP_PRE_EXECUTE_GATE=1` is set for controlled onsite debugging.

Before the first full close-and-verify execution, run the read-only final gate:

```bash
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh pre-execute
```

This checks the latest bringup manifest, live hardware smoke reports,
transform files, approved calibration/TCP review report, latest closed-loop
log, candidate package safety report, approved candidate visualization report,
and approved candidate visual review report.
The visualization and review reports must point to the same candidate package
recorded in the latest closed-loop execution log; stale reports from an older
candidate package are rejected.
It does not connect to AUBO or EG2-4C. By default it requires fresh
`output/hardware_smoke/aubo_state.json`,
`output/hardware_smoke/aubo_safe_point.json`, and
`output/hardware_smoke/gripper_state.json` reports from the last 24 hours.
A passing `pre-execute` report is still not a substitute for the final onsite
human safety review.
If this gate fails, run `bash scripts/run_ubuntu_closed_loop.sh diagnostics`;
the diagnostics zip now includes the pre-execute stdout/stderr plus the saved
reports it checked, so the failed link in the chain can be reviewed offboard.

For a shorter onsite answer to "what command is next before the first grasp",
run the read-only first-grasp status helper:

```bash
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh first-status
```

It summarizes copy readiness, official demo/bringup, latest live RealSense
plan, hardware smoke, calibration/TCP review, candidate visual review, and
`pre-execute`. It prints the next command to run and does not connect to AUBO
or EG2-4C. It treats dry-run `empty-path` only as planning evidence; full
`execute` is recommended only after a real staged `empty-path` motion has been
logged.

Then run:

```bash
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh execute
```

If the onsite review approves the old `E:\Grasp` offset, use:

```bash
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh execute
```

The execute wrapper passes all confirmation flags intentionally, so only run it
after the checklist has actually been completed. It also defaults to:

Before full execution, the wrapper automatically runs the read-only
`pre-execute` gate. To bypass it during a controlled onsite debug session, set
`SKIP_PRE_EXECUTE_GATE=1`; do not use that shortcut for normal grasp attempts.
If you need a longer or shorter hardware-smoke validity window, set
`HARDWARE_SMOKE_MAX_AGE_HOURS`. `ALLOW_MISSING_HARDWARE_SMOKE=1` exists only
for offline debugging and should not be used for real grasp attempts. The AUBO
safe-point motion smoke is required by default; set
`REQUIRE_AUBO_MOTION_SMOKE=0` only during controlled offline/debug runs.

```text
GRIPPER_CLOSE_MODE=min
GRIPPER_POWER=400
EXECUTE_VERIFIER=gripper_state
GRIPPER_STATE_SUCCESS_STATUSES=6,force_control_stop
```

This matches the older `E:\Grasp` EG2-4C pattern of closing with
`movemin(500, 400)` and then checking `getstate`. During first onsite tests,
set `EXECUTE_VERIFIER=manual` or use
`--verifier composite --composite-verifiers manual,gripper_state` to compare
operator judgement with parsed gripper feedback.

For a conservative camera-based second check, enable a post-grasp RealSense
capture and combine it with gripper feedback:

```bash
EXECUTE_VERIFIER=composite \
VISION_CAPTURE_AFTER=1 \
VISION_ROI='x,y,w,h' \
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy \
bash scripts/run_ubuntu_closed_loop.sh execute --composite-verifiers gripper_state,vision
```

The first `vision` verifier is a scene-change check, not object segmentation.
It compares pre/post depth or color frames and records changed-pixel counts in
`output/closed_loop_execution_log.json`. Tune with
`VISION_DEPTH_DELTA_RAW`, `VISION_COLOR_DELTA_RAW`,
`VISION_MIN_CHANGED_PIXELS`, and `VISION_MIN_CHANGED_RATIO`.

## 8. Hardware Smoke Checks

Use these before the first full closed-loop execution. They do not run
AnyGrasp and do not plan a grasp:

```bash
bash scripts/run_ubuntu_closed_loop.sh hardware-summary
bash scripts/run_ubuntu_closed_loop.sh aubo-state
bash scripts/run_ubuntu_closed_loop.sh gripper-state
```

The commands above are dry-run unless you explicitly add hardware confirmation.
To open connections and read live state:

```bash
bash scripts/run_ubuntu_closed_loop.sh aubo-state --execute --confirm-real-hardware
bash scripts/run_ubuntu_closed_loop.sh gripper-state --execute --confirm-real-hardware
```

After the operator chooses a known clear TCP target inside the workspace, run a
low-speed AUBO safe-point motion. The command reads the current TCP pose,
keeps the current orientation, replaces only XYZ, checks
`config/grasp_safety.yaml`, then uses `move_linear`:

```bash
AUBO_SAFE_POINT='0.30,0.00,0.35' bash scripts/run_ubuntu_closed_loop.sh aubo-safe-point --execute --confirm-real-hardware --confirm-aubo-motion
```

These write:

```text
output/hardware_smoke/aubo_state.json
output/hardware_smoke/aubo_safe_point.json
output/hardware_smoke/gripper_state.json
output/hardware_smoke/gripper_open.json
output/hardware_smoke/gripper_close.json
```

The `pre-execute` and `execute` wrappers read those files and reject real
execution if they are missing, dry-run, stale, show gripper faults, or lack the
required motion confirmation.

Only after the gripper is clear of people and objects, test motion:

```bash
bash scripts/run_ubuntu_closed_loop.sh gripper-open --execute --confirm-real-hardware --confirm-gripper-motion
bash scripts/run_ubuntu_closed_loop.sh gripper-close --execute --confirm-real-hardware --confirm-gripper-motion
```

`REQUIRE_GRIPPER_MOTION_SMOKE=auto` is the default: final `pre-execute` and
`execute` require those live open/close reports, while staged AUBO bringup
commands can still run before gripper motion has been tested. Set it to `0`
only for controlled onsite debugging.
