#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODE="${1:-dry-run}"
shift || true

PYTHON_BIN="${PYTHON_BIN:-python}"
SDK_ROOT="${SDK_ROOT:-third_party/anygrasp_sdk}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar}"
GRASPNET_CHECKPOINT="${GRASPNET_CHECKPOINT:-checkpoints/graspnet-baseline/checkpoint-rs.tar}"
GRASPNET_ROOT="${GRASPNET_ROOT:-third_party/graspnet-baseline}"
GRASPNET_NUM_POINT="${GRASPNET_NUM_POINT:-20000}"
GRASPNET_NUM_VIEW="${GRASPNET_NUM_VIEW:-300}"
GRASPNET_COLLISION_THRESH="${GRASPNET_COLLISION_THRESH:-0.01}"
GRASPNET_VOXEL_SIZE="${GRASPNET_VOXEL_SIZE:-0.01}"
GRASPNET_Z_MIN_M="${GRASPNET_Z_MIN_M:-0.05}"
GRASPNET_Z_MAX_M="${GRASPNET_Z_MAX_M:-1.2}"
GRASPNET_FOREGROUND_LUMA_MIN="${GRASPNET_FOREGROUND_LUMA_MIN:-0.24}"
GRASPNET_WORKSPACE_OUTLIER_M="${GRASPNET_WORKSPACE_OUTLIER_M:-0.02}"
T_BASE_CAMERA="${T_BASE_CAMERA:-calibration/T_base_camera.npy}"
T_GRASP_TCP="${T_GRASP_TCP:-}"
GRIPPER_PORT="${GRIPPER_PORT:-/dev/ttyUSB0}"
AUBO_SDK_ROOT="${AUBO_SDK_ROOT:-third_party/aubo}"
AUBO_SAFE_POINT="${AUBO_SAFE_POINT:-}"
REQUIRE_TCP="${REQUIRE_TCP:-0}"
ANYGRASP_WORKSPACE_LIMITS="${ANYGRASP_WORKSPACE_LIMITS:-}"
ANYGRASP_TOP_DOWN="${ANYGRASP_TOP_DOWN:-0}"
ANYGRASP_DENSE="${ANYGRASP_DENSE:-0}"
ANYGRASP_NO_OBJECT_MASK="${ANYGRASP_NO_OBJECT_MASK:-0}"
ANYGRASP_NO_COLLISION="${ANYGRASP_NO_COLLISION:-0}"
MAX_GRIPPER_WIDTH="${MAX_GRIPPER_WIDTH:-0.10}"
GRIPPER_HEIGHT="${GRIPPER_HEIGHT:-0.03}"
GRIPPER_CLOSE_MODE="${GRIPPER_CLOSE_MODE:-min}"
GRIPPER_POWER="${GRIPPER_POWER:-400}"
GRIPPER_SETTLE_S="${GRIPPER_SETTLE_S:-1.0}"
GRIPPER_STATE_MIN_OPENING_RAW="${GRIPPER_STATE_MIN_OPENING_RAW:-20}"
GRIPPER_STATE_MIN_POWER_RAW="${GRIPPER_STATE_MIN_POWER_RAW:-0}"
GRIPPER_STATE_SUCCESS_STATUSES="${GRIPPER_STATE_SUCCESS_STATUSES:-6,force_control_stop}"
EXECUTION_STAGE="${EXECUTION_STAGE:-full}"
VISION_CAPTURE_AFTER="${VISION_CAPTURE_AFTER:-0}"
VISION_ROI="${VISION_ROI:-}"
VISION_DEPTH_DELTA_RAW="${VISION_DEPTH_DELTA_RAW:-30}"
VISION_COLOR_DELTA_RAW="${VISION_COLOR_DELTA_RAW:-35}"
VISION_MIN_CHANGED_PIXELS="${VISION_MIN_CHANGED_PIXELS:-500}"
VISION_MIN_CHANGED_RATIO="${VISION_MIN_CHANGED_RATIO:-0.002}"
LEGACY_TCP_PROFILE="${LEGACY_TCP_PROFILE:-grasp_0512_1}"
LEGACY_TCP_OUTPUT="${LEGACY_TCP_OUTPUT:-calibration/T_grasp_tcp_legacy_0512_1.npy}"
PYTHON_TAG="${PYTHON_TAG:-310}"
MAX_GRASPS="${MAX_GRASPS:-20}"
EXAMPLE_OUTPUT_DIR="${EXAMPLE_OUTPUT_DIR:-output/anygrasp_example}"
EXAMPLE_CAPTURE_DIR="${EXAMPLE_CAPTURE_DIR:-input/anygrasp_example}"
SKIP_PRE_EXECUTE_GATE="${SKIP_PRE_EXECUTE_GATE:-0}"
HARDWARE_SMOKE_DIR="${HARDWARE_SMOKE_DIR:-output/hardware_smoke}"
HARDWARE_SMOKE_MAX_AGE_HOURS="${HARDWARE_SMOKE_MAX_AGE_HOURS:-24}"
ALLOW_MISSING_HARDWARE_SMOKE="${ALLOW_MISSING_HARDWARE_SMOKE:-0}"
REQUIRE_AUBO_MOTION_SMOKE="${REQUIRE_AUBO_MOTION_SMOKE:-1}"
REQUIRE_GRIPPER_MOTION_SMOKE="${REQUIRE_GRIPPER_MOTION_SMOKE:-auto}"
CALIBRATION_REVIEW="${CALIBRATION_REVIEW:-output/calibration_review.json}"
CANDIDATE_VISUALIZATION="${CANDIDATE_VISUALIZATION:-output/candidate_visualization.json}"

export PYTHONPATH="$ROOT/grasp:$ROOT/third_party/graspnetAPI:$ROOT/$SDK_ROOT/pointnet2:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$ROOT/$AUBO_SDK_ROOT:$ROOT/$SDK_ROOT/grasp_detection:$ROOT/$SDK_ROOT/grasp_tracking:$ROOT/$SDK_ROOT/license_registration:${LD_LIBRARY_PATH:-}"

COMMON_ARGS=(
  --provider anygrasp
  --observation-source realsense
  --sdk-root "$SDK_ROOT"
  --checkpoint-path "$CHECKPOINT_PATH"
  --max-gripper-width "$MAX_GRIPPER_WIDTH"
  --gripper-height "$GRIPPER_HEIGHT"
  --T-base-camera "$T_BASE_CAMERA"
  --robot-config config/robot.yaml
  --gripper-config config/gripper.yaml
  --aubo-sdk-root "$AUBO_SDK_ROOT"
  --gripper-port "$GRIPPER_PORT"
  --gripper-close-mode "$GRIPPER_CLOSE_MODE"
  --gripper-power "$GRIPPER_POWER"
  --gripper-settle-s "$GRIPPER_SETTLE_S"
  --gripper-state-min-opening-raw "$GRIPPER_STATE_MIN_OPENING_RAW"
  --gripper-state-min-power-raw "$GRIPPER_STATE_MIN_POWER_RAW"
  --gripper-state-success-statuses "$GRIPPER_STATE_SUCCESS_STATUSES"
  --workspace-config config/grasp_safety.yaml
  --execution-log output/closed_loop_execution_log.json
  --capture-dir input/realsense_runs
  --output-dir output/grasp_runs
  --max-attempts "${MAX_ATTEMPTS:-3}"
  --max-inference-rounds "${MAX_INFERENCE_ROUNDS:-1}"
  --execution-stage "$EXECUTION_STAGE"
  --speed-scale "${SPEED_SCALE:-0.20}"
)

GRASPNET_ARGS=(
  --provider graspnet
  --observation-source realsense
  --graspnet-checkpoint "$GRASPNET_CHECKPOINT"
  --graspnet-root "$GRASPNET_ROOT"
  --num-point "$GRASPNET_NUM_POINT"
  --num-view "$GRASPNET_NUM_VIEW"
  --collision-thresh "$GRASPNET_COLLISION_THRESH"
  --voxel-size "$GRASPNET_VOXEL_SIZE"
  --graspnet-z-min-m "$GRASPNET_Z_MIN_M"
  --graspnet-z-max-m "$GRASPNET_Z_MAX_M"
  --foreground-luma-min "$GRASPNET_FOREGROUND_LUMA_MIN"
  --workspace-outlier-m "$GRASPNET_WORKSPACE_OUTLIER_M"
  --T-base-camera "$T_BASE_CAMERA"
  --robot-config config/robot.yaml
  --gripper-config config/gripper.yaml
  --aubo-sdk-root "$AUBO_SDK_ROOT"
  --gripper-port "$GRIPPER_PORT"
  --gripper-close-mode "$GRIPPER_CLOSE_MODE"
  --gripper-power "$GRIPPER_POWER"
  --gripper-settle-s "$GRIPPER_SETTLE_S"
  --gripper-state-min-opening-raw "$GRIPPER_STATE_MIN_OPENING_RAW"
  --gripper-state-min-power-raw "$GRIPPER_STATE_MIN_POWER_RAW"
  --gripper-state-success-statuses "$GRIPPER_STATE_SUCCESS_STATUSES"
  --workspace-config config/grasp_safety.yaml
  --execution-log output/closed_loop_execution_log.json
  --capture-dir input/realsense_runs
  --output-dir output/grasp_runs
  --max-attempts "${MAX_ATTEMPTS:-3}"
  --max-inference-rounds "${MAX_INFERENCE_ROUNDS:-1}"
  --execution-stage "$EXECUTION_STAGE"
  --speed-scale "${SPEED_SCALE:-0.20}"
)

EXAMPLE_INFER_ARGS=(
  --provider anygrasp
  --sdk-root "$SDK_ROOT"
  --checkpoint-path "$CHECKPOINT_PATH"
  --official-example
  --max-gripper-width "$MAX_GRIPPER_WIDTH"
  --gripper-height "$GRIPPER_HEIGHT"
  --output-dir "$EXAMPLE_OUTPUT_DIR"
  --max-grasps "$MAX_GRASPS"
)

if [[ -n "$ANYGRASP_WORKSPACE_LIMITS" ]]; then
  COMMON_ARGS+=("--anygrasp-workspace-limits=$ANYGRASP_WORKSPACE_LIMITS")
  EXAMPLE_INFER_ARGS+=("--anygrasp-workspace-limits=$ANYGRASP_WORKSPACE_LIMITS")
fi
if [[ "$ANYGRASP_TOP_DOWN" == "1" ]]; then
  COMMON_ARGS+=(--top-down-grasp)
  EXAMPLE_INFER_ARGS+=(--top-down-grasp)
fi
if [[ "$ANYGRASP_DENSE" == "1" ]]; then
  COMMON_ARGS+=(--dense-grasp)
  EXAMPLE_INFER_ARGS+=(--dense-grasp)
fi
if [[ "$ANYGRASP_NO_OBJECT_MASK" == "1" ]]; then
  COMMON_ARGS+=(--no-object-mask)
  EXAMPLE_INFER_ARGS+=(--no-object-mask)
fi
if [[ "$ANYGRASP_NO_COLLISION" == "1" ]]; then
  COMMON_ARGS+=(--no-collision-detection)
  EXAMPLE_INFER_ARGS+=(--no-collision-detection)
fi
if [[ -n "$T_GRASP_TCP" ]]; then
  COMMON_ARGS+=(--T-grasp-tcp "$T_GRASP_TCP")
  GRASPNET_ARGS+=(--T-grasp-tcp "$T_GRASP_TCP")
fi
if [[ "$VISION_CAPTURE_AFTER" == "1" ]]; then
  COMMON_ARGS+=(--vision-capture-after)
  GRASPNET_ARGS+=(--vision-capture-after)
fi
if [[ -n "$VISION_ROI" ]]; then
  COMMON_ARGS+=("--vision-roi=$VISION_ROI")
  GRASPNET_ARGS+=("--vision-roi=$VISION_ROI")
fi
COMMON_ARGS+=(
  --vision-depth-delta-raw "$VISION_DEPTH_DELTA_RAW"
  --vision-color-delta-raw "$VISION_COLOR_DELTA_RAW"
  --vision-min-changed-pixels "$VISION_MIN_CHANGED_PIXELS"
  --vision-min-changed-ratio "$VISION_MIN_CHANGED_RATIO"
)
GRASPNET_ARGS+=(
  --vision-depth-delta-raw "$VISION_DEPTH_DELTA_RAW"
  --vision-color-delta-raw "$VISION_COLOR_DELTA_RAW"
  --vision-min-changed-pixels "$VISION_MIN_CHANGED_PIXELS"
  --vision-min-changed-ratio "$VISION_MIN_CHANGED_RATIO"
)

build_pre_execute_args() {
  PRE_EXECUTE_ARGS=(
    --bringup-dir output/bringup
    --execution-log output/closed_loop_execution_log.json
    --T-base-camera "$T_BASE_CAMERA"
    --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}"
    --workspace-config config/grasp_safety.yaml
    --calibration-review "$CALIBRATION_REVIEW"
    --candidate-review output/candidate_review.json
    --speed-scale "${SPEED_SCALE:-0.20}"
    --hardware-smoke-dir "$HARDWARE_SMOKE_DIR"
    --hardware-smoke-max-age-hours "$HARDWARE_SMOKE_MAX_AGE_HOURS"
  )
  if [[ "$ALLOW_MISSING_HARDWARE_SMOKE" == "1" ]]; then
    PRE_EXECUTE_ARGS+=(--allow-missing-hardware-smoke)
  fi
  if [[ "$REQUIRE_AUBO_MOTION_SMOKE" == "1" ]]; then
    PRE_EXECUTE_ARGS+=(--require-aubo-motion-smoke)
  fi
  if should_require_gripper_motion_smoke; then
    PRE_EXECUTE_ARGS+=(--require-gripper-motion-smoke)
  fi
}

run_pre_execute_gate() {
  build_pre_execute_args
  "$PYTHON_BIN" scripts/check_pre_execute_gate.py "${PRE_EXECUTE_ARGS[@]}"
}

should_require_gripper_motion_smoke() {
  case "$REQUIRE_GRIPPER_MOTION_SMOKE" in
    1|true|TRUE|yes|YES)
      return 0
      ;;
    0|false|FALSE|no|NO)
      return 1
      ;;
    auto|"")
      [[ "$MODE" == "pre-execute" || "$MODE" == "execute" ]]
      ;;
    *)
      echo "Invalid REQUIRE_GRIPPER_MOTION_SMOKE=$REQUIRE_GRIPPER_MOTION_SMOKE; use auto, 1, or 0." >&2
      exit 64
      ;;
  esac
}

case "$MODE" in
  legacy-tcp)
    exec "$PYTHON_BIN" calibration/legacy_tcp_from_grasp.py \
      --profile "$LEGACY_TCP_PROFILE" \
      --output "$LEGACY_TCP_OUTPUT" \
      "$@"
    ;;
  official-demo)
    exec "$PYTHON_BIN" scripts/check_anygrasp_official_demo.py \
      --python-bin "$PYTHON_BIN" \
      --sdk-root "$SDK_ROOT" \
      --checkpoint-path "$CHECKPOINT_PATH" \
      --python-tag "$PYTHON_TAG" \
      "$@"
    ;;
  review-candidates)
    exec "$PYTHON_BIN" scripts/review_candidate_package.py \
      --candidate-file output/top_grasps.npy \
      --top-grasp-file output/top_grasp.npy \
      --metadata-file output/top_grasps_metadata.json \
      --T-base-camera "$T_BASE_CAMERA" \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --workspace-config config/grasp_safety.yaml \
      --speed-scale "${SPEED_SCALE:-0.20}" \
      --visualization-report "$CANDIDATE_VISUALIZATION" \
      --require-visualization-report \
      --require-safe-candidate \
      "$@"
    ;;
  visualize-candidates)
    exec "$PYTHON_BIN" scripts/visualize_candidate_package.py \
      --candidate-file output/top_grasps.npy \
      --top-grasp-file output/top_grasp.npy \
      --metadata-file output/top_grasps_metadata.json \
      --T-base-camera "$T_BASE_CAMERA" \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --workspace-config config/grasp_safety.yaml \
      --speed-scale "${SPEED_SCALE:-0.20}" \
      --require-safe-candidate \
      --output "$CANDIDATE_VISUALIZATION" \
      "$@"
    ;;
  review-calibration)
    exec "$PYTHON_BIN" scripts/review_calibration.py \
      --T-base-camera "$T_BASE_CAMERA" \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --output "$CALIBRATION_REVIEW" \
      "$@"
    ;;
  example-infer)
    exec "$PYTHON_BIN" grasp/run_anygrasp_inference.py \
      "${EXAMPLE_INFER_ARGS[@]}" \
      "$@"
    ;;
  example-plan)
    exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py \
      "${COMMON_ARGS[@]}" \
      --observation-source example \
      --capture-dir "$EXAMPLE_CAPTURE_DIR" \
      --output-dir "$EXAMPLE_OUTPUT_DIR" \
      --dry-run \
      --execution-stage plan-only \
      --verifier mock \
      --mock-verifier-outcomes success \
      "$@"
    ;;
  example-dry-run)
    exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py \
      "${COMMON_ARGS[@]}" \
      --observation-source example \
      --capture-dir "$EXAMPLE_CAPTURE_DIR" \
      --output-dir "$EXAMPLE_OUTPUT_DIR" \
      --dry-run \
      --verifier mock \
      --mock-verifier-outcomes success \
      "$@"
    ;;
  graspnet-plan)
    EXECUTION_STAGE=plan-only exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py \
      "${GRASPNET_ARGS[@]}" \
      --dry-run \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --execution-stage plan-only \
      --verifier mock \
      --mock-verifier-outcomes success \
      "$@"
    ;;
  graspnet-select)
    exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py \
      "${GRASPNET_ARGS[@]}" \
      --visual-select-candidate \
      --execute \
      --confirm-real-hardware \
      --confirm-calibration \
      --confirm-tcp \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --verifier "${EXECUTE_VERIFIER:-gripper_state}" \
      "$@"
    ;;
  diagnostics)
    DIAG_ARGS=(
      --python-bin "$PYTHON_BIN"
      --sdk-root "$SDK_ROOT"
      --checkpoint-path "$CHECKPOINT_PATH"
      --robot-config config/robot.yaml
      --gripper-config config/gripper.yaml
      --workspace-config config/grasp_safety.yaml
      --aubo-sdk-root "$AUBO_SDK_ROOT"
      --gripper-port "$GRIPPER_PORT"
      --T-base-camera "$T_BASE_CAMERA"
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}"
      --bringup-dir output/bringup
      --hardware-smoke-dir "$HARDWARE_SMOKE_DIR"
      --hardware-smoke-max-age-hours "$HARDWARE_SMOKE_MAX_AGE_HOURS"
      --execution-log output/closed_loop_execution_log.json
      --candidate-file output/top_grasps.npy
      --top-grasp-file output/top_grasp.npy
      --metadata-file output/top_grasps_metadata.json
      --calibration-review "$CALIBRATION_REVIEW"
      --candidate-visualization "$CANDIDATE_VISUALIZATION"
      --candidate-review output/candidate_review.json
    )
    if [[ "$REQUIRE_TCP" == "1" ]]; then
      DIAG_ARGS+=(--require-tcp)
    fi
    exec "$PYTHON_BIN" scripts/collect_ubuntu_diagnostics.py \
      "${DIAG_ARGS[@]}" \
      "$@"
    ;;
  first-status)
    exec "$PYTHON_BIN" scripts/first_grasp_status.py \
      --sdk-root "$SDK_ROOT" \
      --checkpoint-path "$CHECKPOINT_PATH" \
      --robot-config config/robot.yaml \
      --gripper-config config/gripper.yaml \
      --workspace-config config/grasp_safety.yaml \
      --T-base-camera "$T_BASE_CAMERA" \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --bringup-dir output/bringup \
      --hardware-smoke-dir "$HARDWARE_SMOKE_DIR" \
      --hardware-smoke-max-age-hours "$HARDWARE_SMOKE_MAX_AGE_HOURS" \
      --execution-log output/closed_loop_execution_log.json \
      --candidate-file output/top_grasps.npy \
      --top-grasp-file output/top_grasp.npy \
      --metadata-file output/top_grasps_metadata.json \
      --calibration-review "$CALIBRATION_REVIEW" \
      --candidate-review output/candidate_review.json \
      --speed-scale "${SPEED_SCALE:-0.20}" \
      "$@"
    ;;
  package)
    exec "$PYTHON_BIN" scripts/create_ubuntu_deploy_package.py "$@"
    ;;
  bringup)
    BRINGUP_ARGS=(
      --python-bin "$PYTHON_BIN"
      --sdk-root "$SDK_ROOT"
      --checkpoint-path "$CHECKPOINT_PATH"
      --robot-config config/robot.yaml
      --gripper-config config/gripper.yaml
      --workspace-config config/grasp_safety.yaml
      --aubo-sdk-root "$AUBO_SDK_ROOT"
      --gripper-port "$GRIPPER_PORT"
      --T-base-camera "$T_BASE_CAMERA"
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}"
      --python-tag "$PYTHON_TAG"
      --example-output-dir "$EXAMPLE_OUTPUT_DIR"
      --example-capture-dir "$EXAMPLE_CAPTURE_DIR"
      --max-grasps "$MAX_GRASPS"
    )
    if [[ "$REQUIRE_TCP" == "1" ]]; then
      BRINGUP_ARGS+=(--require-tcp)
    fi
    if [[ -n "$ANYGRASP_WORKSPACE_LIMITS" ]]; then
      BRINGUP_ARGS+=("--anygrasp-workspace-limits=$ANYGRASP_WORKSPACE_LIMITS")
    fi
    if [[ "$ANYGRASP_TOP_DOWN" == "1" ]]; then
      BRINGUP_ARGS+=(--top-down-grasp)
    fi
    exec "$PYTHON_BIN" scripts/run_ubuntu_bringup_sequence.py \
      "${BRINGUP_ARGS[@]}" \
      "$@"
    ;;
  pre-execute)
    build_pre_execute_args
    exec "$PYTHON_BIN" scripts/check_pre_execute_gate.py \
      "${PRE_EXECUTE_ARGS[@]}" \
      "$@"
    ;;
  readiness)
    exec "$PYTHON_BIN" grasp/deployment_readiness.py \
      --sdk-root "$SDK_ROOT" \
      --checkpoint-path "$CHECKPOINT_PATH" \
      --robot-config config/robot.yaml \
      --gripper-config config/gripper.yaml \
      --T-base-camera "$T_BASE_CAMERA" \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      "$@"
    ;;
  preflight)
    PREFLIGHT_ARGS=(
      --sdk-root "$SDK_ROOT"
      --checkpoint-path "$CHECKPOINT_PATH"
      --aubo-sdk-root "$AUBO_SDK_ROOT"
      --gripper-port "$GRIPPER_PORT"
      --T-base-camera "$T_BASE_CAMERA"
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}"
    )
    if [[ "$REQUIRE_TCP" == "1" ]]; then
      PREFLIGHT_ARGS+=(--require-tcp)
    fi
    exec "$PYTHON_BIN" grasp/linux_preflight.py \
      "${PREFLIGHT_ARGS[@]}" \
      "$@"
    ;;
  hardware-summary)
    exec "$PYTHON_BIN" grasp/hardware_smoke.py summary \
      --robot-config config/robot.yaml \
      --gripper-config config/gripper.yaml \
      --aubo-sdk-root "$AUBO_SDK_ROOT" \
      --gripper-port "$GRIPPER_PORT" \
      --speed-scale "${SPEED_SCALE:-0.20}" \
      --report-json "$HARDWARE_SMOKE_DIR/summary.json" \
      "$@"
    ;;
  aubo-state)
    exec "$PYTHON_BIN" grasp/hardware_smoke.py aubo-state \
      --robot-config config/robot.yaml \
      --gripper-config config/gripper.yaml \
      --aubo-sdk-root "$AUBO_SDK_ROOT" \
      --gripper-port "$GRIPPER_PORT" \
      --speed-scale "${SPEED_SCALE:-0.20}" \
      --report-json "$HARDWARE_SMOKE_DIR/aubo_state.json" \
      "$@"
    ;;
  aubo-safe-point)
    AUBO_SAFE_POINT_ARGS=(
      --robot-config config/robot.yaml
      --gripper-config config/gripper.yaml
      --workspace-config config/grasp_safety.yaml
      --aubo-sdk-root "$AUBO_SDK_ROOT"
      --gripper-port "$GRIPPER_PORT"
      --speed-scale "${SPEED_SCALE:-0.20}"
      --report-json "$HARDWARE_SMOKE_DIR/aubo_safe_point.json"
    )
    if [[ -n "$AUBO_SAFE_POINT" ]]; then
      AUBO_SAFE_POINT_ARGS+=(--aubo-safe-point "$AUBO_SAFE_POINT")
    fi
    exec "$PYTHON_BIN" grasp/hardware_smoke.py aubo-safe-point \
      "${AUBO_SAFE_POINT_ARGS[@]}" \
      "$@"
    ;;
  gripper-state)
    exec "$PYTHON_BIN" grasp/hardware_smoke.py gripper-state \
      --robot-config config/robot.yaml \
      --gripper-config config/gripper.yaml \
      --aubo-sdk-root "$AUBO_SDK_ROOT" \
      --gripper-port "$GRIPPER_PORT" \
      --speed-scale "${SPEED_SCALE:-0.20}" \
      --report-json "$HARDWARE_SMOKE_DIR/gripper_state.json" \
      "$@"
    ;;
  gripper-open|gripper-close|gripper-hold|gripper-move)
    ACTION="${MODE}"
    ACTION="${ACTION#gripper-}"
    exec "$PYTHON_BIN" grasp/hardware_smoke.py "gripper-$ACTION" \
      --robot-config config/robot.yaml \
      --gripper-config config/gripper.yaml \
      --aubo-sdk-root "$AUBO_SDK_ROOT" \
      --gripper-port "$GRIPPER_PORT" \
      --speed-scale "${SPEED_SCALE:-0.20}" \
      --gripper-power "$GRIPPER_POWER" \
      --report-json "$HARDWARE_SMOKE_DIR/gripper_${ACTION}.json" \
      "$@"
    ;;
  dry-run)
    exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py "${COMMON_ARGS[@]}" --dry-run --verifier mock --mock-verifier-outcomes success "$@"
    ;;
  plan-only)
    EXECUTION_STAGE="$MODE" exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py \
      "${COMMON_ARGS[@]}" \
      --dry-run \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --execution-stage "$MODE" \
      --verifier mock \
      --mock-verifier-outcomes success \
      "$@"
    ;;
  pre-grasp|approach|empty-path)
    if [[ "$SKIP_PRE_EXECUTE_GATE" != "1" ]]; then
      run_pre_execute_gate
    fi
    EXECUTION_STAGE="$MODE" exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py \
      "${COMMON_ARGS[@]}" \
      --execute \
      --confirm-real-hardware \
      --confirm-calibration \
      --confirm-tcp \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --execution-stage "$MODE" \
      --verifier mock \
      --mock-verifier-outcomes success \
      "$@"
    ;;
  execute)
    if [[ "$SKIP_PRE_EXECUTE_GATE" != "1" ]]; then
      run_pre_execute_gate
    fi
    exec "$PYTHON_BIN" grasp/run_closed_loop_grasp.py \
      "${COMMON_ARGS[@]}" \
      --execute \
      --confirm-real-hardware \
      --confirm-calibration \
      --confirm-tcp \
      --T-grasp-tcp "${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}" \
      --verifier "${EXECUTE_VERIFIER:-gripper_state}" \
      "$@"
    ;;
  *)
    echo "Usage: $0 {legacy-tcp|official-demo|visualize-candidates|review-calibration|review-candidates|example-infer|example-plan|example-dry-run|graspnet-plan|graspnet-select|diagnostics|first-status|package|bringup|pre-execute|readiness|preflight|hardware-summary|aubo-state|aubo-safe-point|gripper-state|gripper-open|gripper-close|gripper-hold|gripper-move|dry-run|plan-only|pre-grasp|approach|empty-path|execute} [extra args]" >&2
    exit 64
    ;;
esac
