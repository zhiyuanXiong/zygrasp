# Hardware Bringup Checklist

No closed-loop candidate should drive real AUBO motion until AnyGrasp visual
results, calibration, TCP, and dry-run path checks have all passed.

## AUBO

Current code:

```text
grasp/aubo_driver.py
config/robot.yaml
```

Known but unverified defaults:

```text
IP: 192.168.1.199
port: 8899
SDK root on Ubuntu copy: third_party/aubo
```

Checklist:

1. Confirm emergency stop works and workspace is clear.
2. Confirm controller IP, port, robot model, and SDK version.
3. Run connection/read-state only; do not move.
4. Implement or verify SDK stop command.
5. Move to one manually confirmed safe point at very low speed.
6. Verify reported TCP pose matches physical robot pose.
7. Verify speed scaling is applied.
8. Run only pre-grasp to a safe high pose.
9. Run pre-grasp to retreat path without closing the gripper.

## EG2-4C Gripper

Current code:

```text
grasp/inspire_gripper_driver.py
config/gripper.yaml
```

Protocol pieces implemented:

- Packet header `EB 90`
- Gripper ID
- Data length
- Opcode
- Low-byte checksum
- `movetgt`
- `movemax`
- `movemin`
- `moveminhold`
- `getstate`

Checklist:

1. Confirm serial port name, baudrate, and gripper ID.
2. Run dry-run open/close commands and inspect packet bytes.
3. Test open command with gripper unloaded and clear of people.
4. Test close command at low speed and low force.
5. Test target position mapping for 0, 500, 1000.
6. Capture and document `getstate` response bytes.
7. Compare parsed `motion_status`, `fault_names`, `opening_raw`, and `power_raw` with physical behavior.
8. Validate the `getstate` thresholds used by `gripper_state` on the real
   object set before unattended retries.

## Ubuntu 20.04 Bringup Order

1. Copy this project to Ubuntu 20.04.
2. Run `bash scripts/run_ubuntu_closed_loop.sh readiness`.
3. If readiness or any later step fails, run `bash scripts/run_ubuntu_closed_loop.sh diagnostics` and keep the generated zip.
4. Run `bash scripts/setup_ubuntu20_anygrasp.sh`.
5. Run `bash scripts/run_ubuntu_closed_loop.sh preflight --check-license`.
6. Official AnyGrasp demo succeeds in the Ubuntu environment.
7. RealSense frame produces visually reasonable candidates.
8. `top_grasp.npy` to `T_base_tcp` dry-run passes safety checks.
9. `T_base_camera` is revalidated onsite.
10. Generate the old `E:\Grasp` TCP candidate if reusing that gripper setup:
   `bash scripts/run_ubuntu_closed_loop.sh legacy-tcp`.
11. `T_grasp_tcp` is measured and saved, or the legacy-derived TCP candidate is
   checked against the real mounted EG2-4C frame convention.
12. Re-run `REQUIRE_TCP=1 bash scripts/setup_ubuntu20_anygrasp.sh` or `REQUIRE_TCP=1 T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh preflight --check-license`.
13. `bash scripts/run_ubuntu_closed_loop.sh aubo-state --execute --confirm-real-hardware` succeeds without motion.
14. A known clear safe point is selected inside `config/grasp_safety.yaml` bounds.
15. `AUBO_SAFE_POINT='x,y,z' bash scripts/run_ubuntu_closed_loop.sh aubo-safe-point --execute --confirm-real-hardware --confirm-aubo-motion` succeeds at low speed.
16. `bash scripts/run_ubuntu_closed_loop.sh gripper-state --execute --confirm-real-hardware` reads a valid `getstate` frame.
17. Confirm `output/hardware_smoke/aubo_state.json`,
   `output/hardware_smoke/aubo_safe_point.json`, and
   `output/hardware_smoke/gripper_state.json` were written by those live checks.
18. EG2-4C open/close succeeds independently with `--confirm-gripper-motion`,
   writing `output/hardware_smoke/gripper_open.json` and
   `output/hardware_smoke/gripper_close.json`.
19. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh plan-only` runs as dry-run and logs a safe candidate path without constructing robot/gripper objects.
20. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh review-calibration --approve --operator "<name>" --note "<calibration/TCP check>"` records onsite calibration/TCP approval.
21. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh visualize-candidates --show` displays the scene point cloud and candidate frames, and writes `output/candidate_visualization.json`.
22. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh review-candidates --approve --operator "<name>" --note "<visual check>"` records candidate visual approval.
23. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh pre-grasp` reaches only the pre-grasp pose.
24. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh approach` reaches the grasp pose and retreats without closing the gripper.
25. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh empty-path` runs pre-grasp, grasp, lift, and retreat without opening or closing the gripper.
26. `T_GRASP_TCP=<verified tcp> bash scripts/run_ubuntu_closed_loop.sh pre-execute` passes with fresh hardware smoke, calibration/TCP review, candidate visualization, and candidate review reports.
27. Low-speed single grasp on a soft object with `--verifier manual`.
28. Enable success verification and retry logic.

Early success verification modes:

```text
--verifier manual
--verifier composite --composite-verifiers manual,gripper_state
--verifier gripper_state
--verifier composite --composite-verifiers gripper_state,vision
```

`gripper_state` is now wired to the EG2-4C `getstate` parser. By default it
treats `force_control_stop` / status `6` with no fault and a nonzero
`opening_raw` as a grasp-contact success. Tune onsite with:

```text
--gripper-state-success-statuses 6,force_control_stop
--gripper-state-min-opening-raw 20
--gripper-state-min-power-raw 0
```

Use `manual` first, then `composite --composite-verifiers manual,gripper_state`
while confirming the thresholds. `vision` is a conservative pre/post RealSense
scene-change check. Enable automatic post-grasp capture with
`VISION_CAPTURE_AFTER=1` and restrict the check to the object area with
`VISION_ROI='x,y,w,h'`; tune `VISION_DEPTH_DELTA_RAW`,
`VISION_COLOR_DELTA_RAW`, `VISION_MIN_CHANGED_PIXELS`, and
`VISION_MIN_CHANGED_RATIO` onsite.

Convenience entry points on Ubuntu:

```bash
bash scripts/run_ubuntu_closed_loop.sh preflight
bash scripts/run_ubuntu_closed_loop.sh readiness
bash scripts/run_ubuntu_closed_loop.sh diagnostics
bash scripts/run_ubuntu_closed_loop.sh legacy-tcp
bash scripts/run_ubuntu_closed_loop.sh hardware-summary
bash scripts/run_ubuntu_closed_loop.sh aubo-state --execute --confirm-real-hardware
AUBO_SAFE_POINT='0.30,0.00,0.35' bash scripts/run_ubuntu_closed_loop.sh aubo-safe-point --execute --confirm-real-hardware --confirm-aubo-motion
bash scripts/run_ubuntu_closed_loop.sh gripper-state --execute --confirm-real-hardware
bash scripts/run_ubuntu_closed_loop.sh gripper-open --execute --confirm-real-hardware --confirm-gripper-motion
bash scripts/run_ubuntu_closed_loop.sh gripper-close --execute --confirm-real-hardware --confirm-gripper-motion
bash scripts/run_ubuntu_closed_loop.sh dry-run
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh plan-only
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh review-calibration --approve --operator "<name>" --note "T_base_camera revalidated and legacy TCP direction checked"
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh visualize-candidates --show
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh review-candidates --approve --operator "<name>" --note "Open3D candidates are on the object and approach is clear"
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh pre-grasp
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh approach
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh empty-path
T_GRASP_TCP=calibration/T_grasp_tcp_legacy_0512_1.npy bash scripts/run_ubuntu_closed_loop.sh pre-execute
T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh execute
```

The Ubuntu execute wrapper defaults to the old `E:\Grasp` close style
(`movemin`, speed from `config/gripper.yaml`, power `400`) and the
`gripper_state` verifier. Override with `GRIPPER_CLOSE_MODE=hold`,
`GRIPPER_POWER=...`, or `EXECUTE_VERIFIER=manual` during bringup.
The motion-producing staged wrappers and `execute` run the pre-execute gate by
default, which rejects missing, stale, or dry-run hardware smoke reports.
It also rejects missing or unapproved calibration/TCP and candidate visual
review reports.
Final `pre-execute` and `execute` require live EG2-4C open/close smoke reports
by default through `REQUIRE_GRIPPER_MOTION_SMOKE=auto`; staged AUBO bringup can
still run before gripper motion has been tested.

## Execute Gate

`grasp/run_closed_loop_grasp.py` must remain in dry-run unless the operator
passes all execution confirmations:

```powershell
--execute --confirm-real-hardware --confirm-calibration --confirm-tcp --T-grasp-tcp <path>
```

The confirmations mean:

- `--confirm-real-hardware`: emergency stop, workspace, robot, and gripper are physically ready.
- `--confirm-calibration`: `T_base_camera` has been revalidated onsite.
- `--confirm-tcp`: `T_grasp_tcp` is a real measured transform for the mounted EG2-4C, not identity.

Config files should be reviewed before any onsite test:

```text
config/robot.yaml
config/gripper.yaml
config/grasp_safety.yaml
```

Per-run CLI options may override these files, but the execution log records the
effective robot and gripper configuration used for the run.
