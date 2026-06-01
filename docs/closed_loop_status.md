# Closed Loop Grasp Status

Updated: 2026-05-29

## Current Goal

Build a safe Ubuntu 20.04 closed-loop grasp package that can be copied and run directly:

```text
RealSense observation
-> AnyGrasp detection candidates
-> transform and safety checks
-> AUBO + EG2-4C execution
-> success verification
-> retry next candidate on failure
```

No real robot or gripper motion has been executed in this work session.

## Project Audit

- Source tree edited in this session: `D:\anygrasp`
- Original task file: `E:\anygrasp\task1.md`
- `git status --short`: not available because `git` is not found in the current shell PATH.
- Existing local AnyGrasp license/checkpoint resources:
  - `lisence/checkpoint_detection.tar`
  - `lisence/checkpoint_tracking.tar`
  - `lisence/license_ZhiyuanXiong.zip`
- Existing baseline resources:
  - `third_party/graspnet-baseline`
  - `third_party/graspnetAPI`
  - `checkpoints/graspnet-baseline/checkpoint-rs.tar`
- AUBO Linux SDK/wrapper resources are now included under:
  - `third_party/aubo`
- Calibration files found:
  - `calibration/T_base_camera.npy`
  - `calibration/T_base_camera.txt`
  - `calibration/T_base_camera_0512_1.npy`
  - `calibration/T_base_camera_0512_1.txt`
- `calibration/T_grasp_tcp.npy` was not found. Identity TCP is allowed only for dry-run checks and is forbidden for real execution.
- The old `E:\Grasp` project does contain an integrated TCP/gripper offset in
  its grasp pose formula. It is now exported as a new-format candidate:
  - `calibration/T_grasp_tcp_legacy_0512_1.npy`
  - `calibration/T_grasp_tcp_legacy_0512_1.txt`
  - `calibration/T_grasp_tcp_legacy_0512_1.json`
- No saved RealSense offline input frames were found under `input` or `output` during this audit.

Legacy TCP evidence:

```text
E:/Grasp/demo_test_AUBO_grasp.py:1456-1499
T_grasp_B = translation(0.0009, 0.0029, tool_length)
T_move_pick = T_obj_base @ inv(T_grasp_B)

E:/Grasp/demo_test_AUBO_grasp.py:1609
tool_length = 0.175

E:/Grasp/auto_pose/grasp/shiyan.py:827-871
E:/Grasp/auto_pose/grasp/shissyan.py:827-871
same integrated formula, default tool_length = 0.17
```

The generated `grasp_0512_1` candidate is:

```text
T_grasp_tcp = inv(T_grasp_B)
translation_m = [-0.0009, -0.0029, -0.175]
```

Use it explicitly with `T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy`
after onsite frame-direction review. It is not automatically renamed to
`T_grasp_tcp.npy` because AnyGrasp's grasp frame must be checked against the old
object/grasp frame convention first.

## Official AnyGrasp SDK

Official SDK was obtained and placed at:

```text
third_party/anygrasp_sdk
```

Read and confirmed:

- `third_party/anygrasp_sdk/README.md`
- `third_party/anygrasp_sdk/grasp_detection/README.md`
- `third_party/anygrasp_sdk/grasp_detection/demo.py`
- `third_party/anygrasp_sdk/grasp_tracking/README.md`
- `third_party/anygrasp_sdk/grasp_tracking/demo.py`
- `third_party/anygrasp_sdk/license_registration/README.md`
- `third_party/anygrasp_sdk/requirements.txt`
- `third_party/anygrasp_sdk/pointnet2/*`

Official detection import and call pattern:

```python
from gsnet import AnyGrasp

anygrasp = AnyGrasp(cfgs)
anygrasp.load_net()
gg, cloud = anygrasp.get_grasp(
    points,
    colors,
    lims=lims,
    apply_object_mask=True,
    dense_grasp=False,
    collision_detection=True,
)
gg = gg.nms().sort_by_score()
```

The checkpoint path is passed by `--checkpoint_path`. Official demo expects:

```text
grasp_detection/log/checkpoint_detection.tar
```

License folder is expected at:

```text
grasp_detection/license
grasp_tracking/license
```

The local license zip contains:

```text
ZhiyuanXiong.signature
ZhiyuanXiong.lic
ZhiyuanXiong.public_key
licenseCfg.json
```

## Official Demo Attempt

Prepared detection demo files:

```text
third_party/anygrasp_sdk/grasp_detection/gsnet.so
third_party/anygrasp_sdk/grasp_detection/lib_cxx.so
third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar
third_party/anygrasp_sdk/grasp_detection/license/licenseCfg.json
```

A reproducible preparation helper is now available:

```text
scripts/prepare_anygrasp_sdk_demo.py
```

It plans or applies the official SDK demo file layout without running
inference or touching robot hardware. By default it is dry-run only:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\scripts\prepare_anygrasp_sdk_demo.py --python-tag 310
```

Current dry-run result:

```text
missing sources: none
plans gsnet.cpython-310-x86_64-linux-gnu.so -> grasp_detection/gsnet.so
plans lib_cxx.cpython-310-x86_64-linux-gnu.so -> grasp_detection/lib_cxx.so
plans license_ZhiyuanXiong.zip -> grasp_detection/license and grasp_tracking/license
plans checkpoint_detection.tar -> grasp_detection/log/checkpoint_detection.tar
plans tracker.cpython-310-x86_64-linux-gnu.so -> grasp_tracking/tracker.so
plans checkpoint_tracking.tar -> grasp_tracking/log/checkpoint_tracking.tar
```

The helper was then applied once in this workspace to complete the local demo
layout for both detection and tracking. This still does not make the current
Windows workstation able to import the Linux `.so` binaries; it only ensures
the official file structure is reproducible for transfer to a compatible Ubuntu
environment.

A reproducible official detection demo gate is now available:

```text
scripts/check_anygrasp_official_demo.py
bash scripts/run_ubuntu_closed_loop.sh official-demo
bash scripts/run_ubuntu_closed_loop.sh example-infer
bash scripts/run_ubuntu_closed_loop.sh example-plan
bash scripts/run_ubuntu_closed_loop.sh bringup
bash scripts/run_ubuntu_closed_loop.sh pre-execute
```

Default behavior is report-only and does not run inference or touch hardware.
On Ubuntu, use:

```bash
bash scripts/run_ubuntu_closed_loop.sh official-demo --prepare --check-license --run-demo
```

That command prepares the detection demo layout, runs
`license_registration/license_checker -c grasp_detection/license/licenseCfg.json`,
then runs official `grasp_detection/demo.py` on `example_data`. The report
records the planned commands, stdout/stderr, whether candidate grasp output was
seen, and the task1 A-I blocker code when it fails. It never opens AUBO or
EG2-4C connections.

After `official-demo --run-demo` passes on Ubuntu, `example-infer` runs the
same official example RGB-D frame through `grasp/providers/anygrasp_provider.py`
and writes a candidate package under `output/anygrasp_example`. `example-plan`
then feeds the provider into `run_closed_loop_grasp.py` with
`--observation-source example --execution-stage plan-only`, so the transform,
safety, path logging, and candidate package logging are exercised without
constructing robot or gripper objects.

Tracking demo files now present:

```text
third_party/anygrasp_sdk/grasp_tracking/tracker.so
third_party/anygrasp_sdk/grasp_tracking/lib_cxx.so
third_party/anygrasp_sdk/grasp_tracking/log/checkpoint_tracking.tar
third_party/anygrasp_sdk/grasp_tracking/license/licenseCfg.json
```

On the Linux inference machine, after creating the target Python/CUDA
environment, run the same helper with `--apply`, then verify the license and
start from the official detection demo:

```bash
python scripts/prepare_anygrasp_sdk_demo.py --python-tag 310 --apply
cd third_party/anygrasp_sdk/grasp_detection
../license_registration/license_checker -c license/licenseCfg.json
python demo.py --checkpoint_path log/checkpoint_detection.tar --top_down_grasp
```

Command attempted:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python demo.py --checkpoint_path log/checkpoint_detection.tar --top_down_grasp
```

Working directory:

```text
D:\anygrasp\third_party\anygrasp_sdk\grasp_detection
```

Result:

```text
ModuleNotFoundError: No module named 'gsnet'
```

Root cause:

```text
Current Python is Windows CPython 3.10.20 and accepts extension suffixes:
['.cp310-win_amd64.pyd', '.pyd']

Official SDK binary is:
gsnet.cpython-310-x86_64-linux-gnu.so
```

Blocker classification:

```text
D/H: official SDK binary exists, but it is a Linux .so and cannot be imported by the current Windows Python runtime.
```

License recognition:

```text
Not verified. license_checker is a Linux executable and was not run successfully in the current Windows environment.
```

Checkpoint loading:

```text
Not reached. Import of gsnet failed before AnyGrasp.load_net().
```

Windows conclusion:

```text
Native Windows is currently blocked for official AnyGrasp detection SDK because the released binary modules are Linux .so files.
Recommended next inference environment: Ubuntu/Linux with CUDA, matching Python version, MinkowskiEngine, pointnet2, gsnet.so, lib_cxx.so, and valid license.
This workspace currently hosts robot execution, calibration management, replay/mock testing, and dry-run validation while the deployable target remains Ubuntu 20.04.
```

Reproducible diagnosis command:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\diagnose_anygrasp_sdk.py
```

Current diagnosis summary:

```text
blocker: D/H - official SDK binary suffix is not importable by this Python runtime
extension_suffixes: ['.cp310-win_amd64.pyd', '.pyd']
gsnet_magic: 7f 45 4c 46
license_checker_magic: 7f 45 4c 46
torch: OK, CUDA available
graspnetAPI: OK through the bundled third_party/graspnetAPI source path
MinkowskiEngine: not installed
pointnet2._ext: not built in the current Windows environment
pyrealsense2: not installed in this environment
```

## Dependency Audit

Environment command:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python --version
```

Observed:

```text
Python 3.10.20
torch 2.7.1+cu118
CUDA available: True
CUDA version reported by torch: 11.8
device_count: 1
```

Imports verified:

```text
numpy OK
Pillow OK
scipy OK
tqdm OK
open3d OK
opencv-python OK
```

Imports not verified or missing in this session:

```text
pyrealsense2: ModuleNotFoundError in current environment
MinkowskiEngine: ModuleNotFoundError in current Windows environment; still required by official AnyGrasp
pointnet2: source exists in official SDK but extension was not built
graspnetAPI: source exists in third_party and is importable when the project path is added
```

## Implemented Offline Chain

New unified candidate format:

```text
grasp/grasp_types.py
```

Standard output format:

```text
output/top_grasp.npy
output/top_grasps.npy
output/top_grasps_metadata.json
```

Coordinate convention:

```text
T_camera_grasp: grasp frame pose in camera frame
T_base_camera: camera frame pose in AUBO base frame
T_grasp_tcp: fixed transform from AnyGrasp grasp frame to real robot TCP frame
T_base_tcp = T_base_camera @ T_camera_grasp @ T_grasp_tcp
Length unit: meters
```

Provider architecture:

```text
grasp/providers/base.py
grasp/providers/anygrasp_provider.py
grasp/providers/replay_provider.py
grasp/providers/mock_provider.py
```

Offline inference entry point:

```text
grasp/run_anygrasp_inference.py
```

RGB-D input inspection:

```text
grasp/rgbd_utils.py
```

`run_anygrasp_inference.py` supports `--inspect-rgbd` so official AnyGrasp
example data or RealSense saved frames can be validated and recorded in
metadata even when real AnyGrasp inference is unavailable on this workstation. It checks
color/depth shape compatibility, intrinsics, depth scale, and valid point count.

Candidate package validation before replay:

```text
grasp/validate_candidate_package.py
```

This is the handoff gate for AnyGrasp results generated on a Linux inference
machine and copied into the Ubuntu deployment workspace. It validates:

```text
top_grasp.npy matches the first pose in top_grasps.npy
all poses are valid 4x4 homogeneous transforms
metadata uses coordinate_frame=camera and unit_length=m
metadata includes score, width, rank, source, and execution_formula
optional input-frame file references still exist
optional T_base_camera / T_grasp_tcp composition and path safety checks
```

Example package validation check:

```powershell
python grasp/validate_candidate_package.py --candidate-file output/top_grasps.npy --top-grasp-file output/top_grasp.npy --metadata-file output/top_grasps_metadata.json --T-base-camera calibration/T_base_camera.npy --allow-identity-tcp-dry-run --workspace-config config/grasp_safety.yaml --require-safe-candidate
```

For real execution, replace `--allow-identity-tcp-dry-run` with a real
`--T-grasp-tcp <calibrated file>` and keep `--execute` disabled until the full
hardware checklist has been completed.

Dry-run closed-loop entry point:

```text
grasp/run_closed_loop_grasp.py
```

When `--provider replay` is used, `run_closed_loop_grasp.py` now runs candidate
package validation before loading candidates into the execution state machine.
The validation result is written into the execution log under
`replay_validation`. A failed replay validation stops before robot/gripper
objects are created. This makes the Linux AnyGrasp package validation a default
safety gate rather than a purely manual checklist item.

Replay validation defaults:

```text
validates top_grasp.npy / top_grasps.npy / top_grasps_metadata.json
checks metadata coordinate_frame=camera and unit_length=m
uses T_base_camera plus identity T_grasp_tcp in dry-run when no TCP file is provided
requires at least one candidate to pass transform and path safety
forbids --skip-replay-validation with --execute
```

Useful replay dry-run command:

```powershell
conda run --no-capture-output -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\run_closed_loop_grasp.py --provider replay --candidate-file .\output\top_grasps.npy --top-grasp-file .\output\top_grasp.npy --metadata-file .\output\top_grasps_metadata.json --T-base-camera .\calibration\T_base_camera.npy --dry-run --max-attempts 3
```

For format-only debugging, use `--no-require-replay-safe-candidate`. For early
local experiments only, `--skip-replay-validation` exists, but it is forbidden
with `--execute`.

Real execution gate in `run_closed_loop_grasp.py` now requires all of:

```text
--execute
--confirm-real-hardware
--confirm-calibration
--confirm-tcp
--T-grasp-tcp <real calibrated transform>
```

Robot/gripper objects are built only after a candidate passes transform and
path safety checks. If every candidate is rejected by safety filters, no
hardware connection is attempted.

Candidate retry and optional re-inference:

```text
run_closed_loop_grasp.py tries candidates in score order within the current inference round.
Failures from safety or verifier move to the next candidate until max_attempts is reached.
--max-inference-rounds defaults to 1, preserving the previous one-batch behavior.
When --max-inference-rounds > 1 and a round is exhausted without success, the runner returns to LOAD_OBSERVATION / INFER_OR_LOAD_CANDIDATES and calls the provider again.
The execution log records inference_rounds, each attempt's inference_round, and round_transitions.
```

Generated candidate package logging:

```text
run_closed_loop_grasp.py now saves generated non-replay candidates when
--save-candidates is passed, and always saves them for --provider anygrasp.
Latest files are written to --output-dir/top_grasp.npy,
--output-dir/top_grasps.npy, and --output-dir/top_grasps_metadata.json.
Per-round copies are written to --output-dir/closed_loop_round_XXX/.
The execution log records these paths under generated_candidate_packages and
inference_rounds[].generated_candidate_package.
```

Dry-run re-inference example:

```powershell
conda run --no-capture-output -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\run_closed_loop_grasp.py --provider mock --dry-run --max-attempts 3 --max-inference-rounds 2 --mock-verifier-outcomes failure,failure,success --T-base-camera .\calibration\T_base_camera.npy
```

The closed-loop runner writes a JSON execution log by default:

```text
output/closed_loop_execution_log.json
```

The log records candidates, `T_camera_grasp`, `T_base_tcp`,
pre-grasp/grasp/lift/retreat poses, safety results, verification results, and
failure reasons.

Hardware runtime defaults are now loaded from:

```text
config/robot.yaml
config/gripper.yaml
```

CLI options such as `--aubo-ip`, `--aubo-port`, `--gripper-port`, and
`--gripper-speed` override the config files for a single run. If an exception
occurs after the robot object has been created, `run_closed_loop_grasp.py`
calls `robot.stop()` and records the result in the execution log.

Safety and path generation:

```text
grasp/safety_guard.py
config/grasp_safety.yaml
```

Safety checks now include:

```text
workspace x/y/z bounds
minimum TCP height
TCP z-axis orientation dot product against base +Z
speed scale limit
pre-grasp / grasp / lift / retreat path checks
```

The orientation gate is configured by `tcp_z_axis_min_dot_base_z` and
`tcp_z_axis_max_dot_base_z`. The default range is `[-1.0, 1.0]`, which records
the check without narrowing valid poses until onsite TCP/approach direction is
confirmed.

Success verifier interfaces:

```text
grasp/success_detection.py
```

Supported verifier modes:

```text
mock
manual
gripper_state
vision
composite
```

`composite` combines child verifiers from `--composite-verifiers`. By default it
uses `gripper_state,vision`. `gripper_state` is now connected to the EG2-4C
`read_state()` path and fails closed if no gripper state reader is attached.
It checks for no fault, finished motion, configured contact status
(`6,force_control_stop` by default), and minimum `opening_raw` / `power_raw`
thresholds. Early dry-runs should pass an explicit safe combination such as
`--composite-verifiers mock,mock`; onsite bringup can use
`--composite-verifiers manual,gripper_state` to compare operator judgement with
the parsed gripper feedback. `vision` now compares pre/post depth or color
frames with conservative changed-pixel thresholds. With
`VISION_CAPTURE_AFTER=1` the Ubuntu wrapper captures a post-grasp RealSense
frame during verification; use `VISION_ROI='x,y,w,h'` to restrict the check to
the object area.

Transform validation:

```text
calibration/validate_transforms.py
```

Candidate package validation:

```text
grasp/validate_candidate_package.py
scripts/review_candidate_package.py
```

AnyGrasp SDK diagnostics:

```text
grasp/anygrasp_diagnostics.py
grasp/diagnose_anygrasp_sdk.py
scripts/prepare_anygrasp_sdk_demo.py
scripts/check_anygrasp_official_demo.py
```

Ubuntu deployment helpers:

```text
grasp/deployment_readiness.py
scripts/create_ubuntu_deploy_package.py
scripts/setup_ubuntu20_anygrasp.sh
scripts/run_ubuntu_closed_loop.sh
scripts/check_anygrasp_official_demo.py
scripts/run_ubuntu_bringup_sequence.py
scripts/check_pre_execute_gate.py
scripts/run_ubuntu_closed_loop.sh example-infer|example-plan|example-dry-run
requirements-ubuntu20-anygrasp.txt
docs/ubuntu20_deployment.md
```

The Ubuntu runner exports `PYTHONPATH` for local `graspnetAPI` and `pointnet2`
sources and `LD_LIBRARY_PATH` for AUBO and AnyGrasp `.so` locations. Dry-run
does not require `T_grasp_tcp.npy`; final pre-execution checks should use
`REQUIRE_TCP=1 T_GRASP_TCP=calibration/T_grasp_tcp.npy`.

AnyGrasp runtime parameters are now configurable from the closed-loop CLI and
Ubuntu wrapper. The key onsite knob is:

```text
ANYGRASP_WORKSPACE_LIMITS='xmin,xmax,ymin,ymax,zmin,zmax'
```

It is passed as `--anygrasp-workspace-limits=...` so negative camera-frame
limits are parsed correctly. The execution log and saved candidate metadata
record the effective AnyGrasp settings.

Copy-readiness audit:

```text
scripts/run_ubuntu_closed_loop.sh readiness
```

This runs `grasp/deployment_readiness.py` and checks that the project tree has
the required deployable files before or after copying to Ubuntu. It reports
`ready_for_dry_run_copy` separately from `ready_for_execute_copy`, so a missing
`calibration/T_grasp_tcp.npy` blocks real execution without blocking dry-run
bringup.

Deploy package creation:

```text
scripts/run_ubuntu_closed_loop.sh package
scripts/create_ubuntu_deploy_package.py
```

The package command is dry-run by default and writes an archive only with
`--apply`. It excludes local environments, caches, pytest output, diagnostics,
bringup logs, and hardware smoke reports while keeping source, configs,
calibration candidates, SDK/checkpoint/license resources, tests, and docs.

Hardware smoke checks:

```text
grasp/hardware_smoke.py
scripts/run_ubuntu_closed_loop.sh hardware-summary
scripts/run_ubuntu_closed_loop.sh aubo-state
scripts/run_ubuntu_closed_loop.sh gripper-state
scripts/run_ubuntu_closed_loop.sh gripper-open|gripper-close|gripper-hold|gripper-move
```

These entry points let the Ubuntu operator validate config, AUBO connection and
current pose read, EG2-4C `getstate`, and isolated gripper commands before a
full AnyGrasp closed-loop run. They default to dry-run; live hardware access
requires `--execute --confirm-real-hardware`, and gripper motion additionally
requires `--confirm-gripper-motion`.

## Dry-Run Validation

Mock inference command:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\run_anygrasp_inference.py --provider mock --output-dir output --max-grasps 3
```

Result:

```text
Saved output/top_grasp.npy, output/top_grasps.npy, output/top_grasps_metadata.json
Top score: 1.0
Top width: 0.035 m
```

Closed-loop dry-run command:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\run_closed_loop_grasp.py --provider mock --dry-run --max-attempts 3 --mock-verifier-outcomes failure,success
```

Result:

```text
Attempt 1: candidate rank 0 passed safety, dry-run executed pre-grasp/grasp/close/lift, mock verifier returned failure, retreat executed.
Candidate rank 1: rejected by minimum TCP height safety check.
Attempt 2: candidate rank 2 passed safety and mock verifier returned success.
No real hardware command was sent.
```

Closed-loop re-inference command:

```powershell
conda run --no-capture-output -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\run_closed_loop_grasp.py --provider mock --dry-run --max-attempts 3 --max-inference-rounds 2 --mock-verifier-outcomes failure,failure,success --T-base-camera .\calibration\T_base_camera.npy
```

This exercises the candidate-exhaustion path that returns to observation and
inference before retrying with a fresh candidate batch. It remains dry-run and
does not connect real hardware.

RGB-D inspection command using official example data:

```powershell
conda run -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\run_anygrasp_inference.py --provider mock --inspect-rgbd --color .\third_party\anygrasp_sdk\grasp_detection\example_data\color.png --depth .\third_party\anygrasp_sdk\grasp_detection\example_data\depth.png --output-dir output --max-grasps 2
```

This validates the RGB-D input and records `run_metadata.rgbd.valid_point_count`
and intrinsics source in `output/top_grasps_metadata.json`.

Candidate package validation command:

```powershell
conda run --no-capture-output -p D:\anygrasp\.conda\envs\anygrasp python .\grasp\validate_candidate_package.py --candidate-file .\output\top_grasps.npy --top-grasp-file .\output\top_grasp.npy --metadata-file .\output\top_grasps_metadata.json --T-base-camera .\calibration\T_base_camera.npy --allow-identity-tcp-dry-run --workspace-config .\config\grasp_safety.yaml --require-safe-candidate
```

This check is intended to run after copying real AnyGrasp outputs from the
Linux inference machine and before starting `run_closed_loop_grasp.py
--provider replay`. The closed-loop runner also performs this validation
automatically for replay mode.

Tests:

```powershell
conda run --no-capture-output -p D:\anygrasp\.conda\envs\anygrasp pytest -q --basetemp .\.tmp\pytest_basetemp_full_execute_gate_wrapper
```

Result:

```text
138 passed
```

The current no-hardware tests cover:

```text
GraspCandidate validation and save/load
T_base_tcp composition
mock/replay providers
official example RGB-D to point-cloud conversion
mock inference metadata with RGB-D inspection
workspace, height, orientation, speed, and path safety checks
pre-grasp, grasp, lift, and retreat path offsets
closed-loop dry-run retry after mock failure
closed-loop optional re-inference after candidate exhaustion
closed-loop generated candidate package saving and logging
AnyGrasp workspace/runtime option parsing, logging, and wrapper pass-through
closed-loop replay validation before candidate execution
closed-loop replay validation failure stops before robot/gripper construction
execution log content
robot/gripper config loading
execute confirmation gates
exception stop handling
manual verifier success/failure paths
composite verifier success/failure and unimplemented-child paths
gripper_state verifier no-reader, fault, status, threshold, and success paths
vision verifier pre/post depth or color scene-change success/failure paths
closed-loop attaching the execution gripper to gripper_state verification
closed-loop logging vision verification details
closed-loop EG2-4C close modes and gripper feedback logging
AnyGrasp SDK blocker classification
AnyGrasp SDK diagnostics CLI/report generation
AnyGrasp provider keeping SDK cwd/sys.path context through load_net/get_grasp
official SDK demo preparation planning and safe license extraction
official AnyGrasp detection demo gate planning, static report, and missing-checkpoint classification
official example RGB-D shortcut into project AnyGrasp provider output
closed-loop top-level logging for observation source, candidate package, and staged completion
Ubuntu no-hardware bringup sequence manifest generation
read-only pre-execute gate for bringup, live hardware smoke reports, dry-run log, transform, calibration/TCP review, candidate package, candidate visualization, and candidate visual review
motion-producing staged wrappers and execute run pre-execute gate by default before hardware motion
pre-execute gate now requires fresh live AUBO state, AUBO safe-point motion, and EG2-4C state smoke reports by default
candidate package validation before replay execution
Ubuntu preflight report generation
Ubuntu diagnostics bundle collection
Ubuntu diagnostics now runs the read-only pre-execute gate and bundles saved
calibration review, candidate visualization/review, candidate package, execution
log, and hardware-smoke reports for offboard failure triage
First-grasp status helper for the onsite "what command is next?" question
First-grasp status requires a live staged empty-path log before recommending
full execute; dry-run empty-path remains planning evidence only
EG2-4C getstate parsing and checksum handling
EG2-4C command packets are covered against the old E:/Grasp InspireGripper
protocol for movemax(1000), movemin(500, 400), moveminhold(500, 400),
movetgt(1000), and getstate()
Ubuntu-oriented default hardware config
RealSense capture RGB saving
execute mode forbidding mock verifier
closed-loop official-example observation capture path
execute mode forbidding mock provider
Ubuntu setup/deployment script coverage
Ubuntu setup runs no-hardware bringup manifest by default after preflight
Ubuntu setup preserves bringup report generation even when preflight reports blockers
Ubuntu copy-readiness dry-run/execute gating
Ubuntu deploy archive manifest and cache/environment exclusion
pre-execute gate enforced before staged AUBO motion wrappers
calibration/TCP review report required by pre-execute gate
candidate visualization report required by pre-execute gate
candidate visual review report required by pre-execute gate
pre-execute rejects stale candidate visualization/review reports that do not match the latest execution-log candidate package
plan-only wrapper remains explicit dry-run/no-hardware path logging
staged execution modes for pre-grasp, approach, and empty-path bringup
AnyGrasp diagnostics for bundled graspnetAPI and pointnet2 extension
preflight license-check reporting
hardware smoke summary and confirmation gates
hardware smoke AUBO safe-point motion check with explicit --confirm-aubo-motion
hardware smoke EG2-4C open/close motion reports required by final execute gate
hardware smoke reports are written under output/hardware_smoke for execute gating
legacy E:/Grasp TCP offset generation and readiness/preflight reporting
```

## Ubuntu Deployment Status

AUBO:

- File: `grasp/aubo_driver.py`
- Default dry-run.
- Real import/connect happens only when `dry_run=False`.
- Uses `third_party/aubo` as the default SDK root.
- Can connect through either `Aubo.py` wrapper or direct `utils.py`-based SDK.
- Default `192.168.1.199:8899` remains a configurable placeholder until onsite verification.
- `move_linear`, `move_pose`, and `get_current_pose` wrappers exist.
- `hardware_smoke.py aubo-safe-point` can perform a low-speed, explicitly
  confirmed safe-point `move_linear` after checking `config/grasp_safety.yaml`.
- Stop now tries `move_stop`, `stop`, or `robot_shutdown` when present.

EG2-4C:

- File: `grasp/inspire_gripper_driver.py`
- Default dry-run.
- Packet protocol implemented for open, close, hold, move target, and get state.
- Serial port is opened only with `--execute`.
- `getstate` frames are parsed into a structured dataclass.
- `gripper_state` now uses the attached execution gripper's `read_state()` and
  records parsed feedback in the execution log.
- Ubuntu execute defaults to the older `E:\Grasp` close pattern
  (`movemin`, power `400`) plus `gripper_state`; thresholds still need onsite
  validation before unattended retries.

Ubuntu deployment helpers:

- `grasp/linux_preflight.py`
- `grasp/deployment_readiness.py`
- `scripts/create_ubuntu_deploy_package.py`
- `scripts/first_grasp_status.py`
- `scripts/visualize_candidate_package.py`
- `scripts/review_calibration.py`
- `scripts/review_candidate_package.py`
- `grasp/hardware_smoke.py`
- `scripts/collect_ubuntu_diagnostics.py`
- `scripts/check_anygrasp_official_demo.py`
- `scripts/run_ubuntu_bringup_sequence.py`
- `scripts/check_pre_execute_gate.py`
- `scripts/run_ubuntu_closed_loop.sh`
- `scripts/run_ubuntu_closed_loop.sh example-infer|example-plan|example-dry-run`
- `scripts/setup_ubuntu20_anygrasp.sh`
- `calibration/legacy_tcp_from_grasp.py`
- `docs/first_grasp_runbook.md`
- `docs/ubuntu20_deployment.md`
- `grasp/run_closed_loop_grasp.py --observation-source realsense|example`
- `grasp/run_closed_loop_grasp.py --execution-stage plan-only|pre-grasp|approach|empty-path|full`

## Current Blockers

- Official AnyGrasp detection still needs to be run in Ubuntu/Linux with CUDA, license, checkpoint, and matching dependencies.
- Default `calibration/T_grasp_tcp.npy` is missing. A legacy-derived candidate
  exists at `calibration/T_grasp_tcp_legacy_0512_1.npy`, but it still needs
  onsite frame-direction verification and an approved
  `output/calibration_review.json` before real execution.
- Existing `T_base_camera` is old and must be revalidated onsite before real grasping.
- `pyrealsense2` import failed in the current environment during this audit.
- No real RealSense frame has been captured in this session for live AnyGrasp provider testing.
- No live `aubo-state` / `aubo-safe-point` / `gripper-state` smoke reports have been produced on
  the target Ubuntu hardware yet. No live EG2-4C open/close smoke reports have
  been produced either. The final `execute` wrapper now requires all of those
  reports by default.

## Next Steps

1. On the staging machine, run `bash scripts/run_ubuntu_closed_loop.sh package --apply`.
2. Copy the generated archive to Ubuntu 20.04, extract it, and run `bash scripts/run_ubuntu_closed_loop.sh readiness`.
3. Run `bash scripts/setup_ubuntu20_anygrasp.sh`.
4. Run `bash scripts/run_ubuntu_closed_loop.sh preflight --check-license`.
5. Run official `grasp_detection/demo.py` on example data until candidate grasps are produced.
6. Capture a RealSense frame on Ubuntu and run `bash scripts/run_ubuntu_closed_loop.sh dry-run`.
7. Review `calibration/T_grasp_tcp_legacy_0512_1.json`; if the old `E:\Grasp`
   gripper frame convention matches the mounted EG2-4C, use
   `T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy` for preflight and
   dry-run. Otherwise measure a fresh `calibration/T_grasp_tcp.npy`.
8. Revalidate `T_base_camera` for the current physical camera mount.
9. Run live state smoke checks:
   `bash scripts/run_ubuntu_closed_loop.sh aubo-state --execute --confirm-real-hardware`
   and
   `bash scripts/run_ubuntu_closed_loop.sh gripper-state --execute --confirm-real-hardware`.
10. Test EG2-4C open/close with the gripper clear:
   `bash scripts/run_ubuntu_closed_loop.sh gripper-open --execute --confirm-real-hardware --confirm-gripper-motion`
   and
   `bash scripts/run_ubuntu_closed_loop.sh gripper-close --execute --confirm-real-hardware --confirm-gripper-motion`.
11. Select a known clear AUBO safe point and run
   `AUBO_SAFE_POINT='x,y,z' bash scripts/run_ubuntu_closed_loop.sh aubo-safe-point --execute --confirm-real-hardware --confirm-aubo-motion`.
12. Run `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh review-calibration --approve --operator "<name>" --note "<calibration/TCP check>"`.
13. Run `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh visualize-candidates --show`.
14. Run `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh review-candidates --approve --operator "<name>" --note "<visual check>"`.
15. Run `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh pre-execute`.
16. Only after visualized candidates, transforms, hardware smoke reports, calibration/TCP review, candidate visualization, and candidate review pass, start the staged hardware bring-up checklist.
