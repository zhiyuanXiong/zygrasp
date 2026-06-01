from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_ubuntu_setup_script_contains_required_steps():
    script = (ROOT / "scripts" / "setup_ubuntu20_anygrasp.sh").read_text(encoding="utf-8")

    assert "conda create" in script
    assert "requirements-ubuntu20-anygrasp.txt" in script
    assert "MinkowskiEngine" in script
    assert "third_party/anygrasp_sdk/pointnet2" in script
    assert "prepare_anygrasp_sdk_demo.py" in script
    assert "linux_preflight.py" in script
    assert "run_ubuntu_bringup_sequence.py" in script
    assert "SKIP_BRINGUP" in script
    assert "RUN_BRINGUP_EXAMPLE" in script
    assert "--run-official-demo --run-example" in script
    assert "PREFLIGHT_STATUS=$?" in script
    assert "BRINGUP_STATUS=$?" in script
    assert "Review the output above and output/bringup/" in script


def test_ubuntu_runner_exports_library_paths_and_allows_dry_run_without_tcp_file():
    script = (ROOT / "scripts" / "run_ubuntu_closed_loop.sh").read_text(encoding="utf-8")

    assert "LD_LIBRARY_PATH" in script
    assert "third_party/aubo" in script
    assert "ANYGRASP_WORKSPACE_LIMITS" in script
    assert "\"--anygrasp-workspace-limits=$ANYGRASP_WORKSPACE_LIMITS\"" in script
    assert "ANYGRASP_TOP_DOWN" in script
    assert "GRASPNET_CHECKPOINT" in script
    assert "GRASPNET_ARGS=(" in script
    assert "--provider graspnet" in script
    assert "--visual-select-candidate" in script
    assert "--capture-dir input/realsense_runs" in script
    assert "--output-dir output/grasp_runs" in script
    assert "MAX_GRIPPER_WIDTH" in script
    assert "GRIPPER_CLOSE_MODE=\"${GRIPPER_CLOSE_MODE:-min}\"" in script
    assert "GRIPPER_POWER=\"${GRIPPER_POWER:-400}\"" in script
    assert "--gripper-state-success-statuses" in script
    assert "--verifier \"${EXECUTE_VERIFIER:-gripper_state}\"" in script
    assert "VISION_CAPTURE_AFTER" in script
    assert "--vision-capture-after" in script
    assert "--vision-depth-delta-raw" in script
    assert "EXECUTION_STAGE" in script
    assert "--execution-stage" in script
    assert "plan-only)" in script
    assert "pre-grasp|approach|empty-path)" in script
    assert "hardware-summary)" in script
    assert "legacy-tcp)" in script
    assert "official-demo)" in script
    assert "visualize-candidates)" in script
    assert "review-calibration)" in script
    assert "review-candidates)" in script
    assert "example-infer)" in script
    assert "example-plan)" in script
    assert "example-dry-run)" in script
    assert "graspnet-plan)" in script
    assert "graspnet-select)" in script
    assert "--official-example" in script
    assert "EXAMPLE_OUTPUT_DIR" in script
    assert "EXAMPLE_CAPTURE_DIR" in script
    assert "readiness)" in script
    assert "aubo-state)" in script
    assert "aubo-safe-point)" in script
    assert "gripper-state)" in script
    assert "gripper-open|gripper-close|gripper-hold|gripper-move)" in script
    assert "grasp/hardware_smoke.py" in script
    assert "grasp/deployment_readiness.py" in script
    assert "scripts/collect_ubuntu_diagnostics.py" in script
    assert "scripts/check_anygrasp_official_demo.py" in script
    assert "scripts/first_grasp_status.py" in script
    assert "scripts/visualize_candidate_package.py" in script
    assert "scripts/review_calibration.py" in script
    assert "scripts/create_ubuntu_deploy_package.py" in script
    assert "scripts/review_candidate_package.py" in script
    assert "scripts/run_ubuntu_bringup_sequence.py" in script
    assert "scripts/check_pre_execute_gate.py" in script
    assert "diagnostics)" in script
    assert "first-status)" in script
    assert "package)" in script
    assert "bringup)" in script
    assert "pre-execute)" in script
    assert "calibration/legacy_tcp_from_grasp.py" in script
    assert "REQUIRE_TCP=\"${REQUIRE_TCP:-0}\"" in script
    assert "T_GRASP_TCP=\"${T_GRASP_TCP:-}\"" in script
    assert "if [[ -n \"$T_GRASP_TCP\" ]]" in script
    assert "--T-grasp-tcp \"${T_GRASP_TCP:-calibration/T_grasp_tcp.npy}\"" in script
    assert "PREFLIGHT_ARGS+=(--require-tcp)" in script
    assert "PYTHON_TAG=\"${PYTHON_TAG:-310}\"" in script
    assert "SKIP_PRE_EXECUTE_GATE=\"${SKIP_PRE_EXECUTE_GATE:-0}\"" in script
    assert "AUBO_SAFE_POINT=\"${AUBO_SAFE_POINT:-}\"" in script
    assert "HARDWARE_SMOKE_DIR=\"${HARDWARE_SMOKE_DIR:-output/hardware_smoke}\"" in script
    assert "ALLOW_MISSING_HARDWARE_SMOKE=\"${ALLOW_MISSING_HARDWARE_SMOKE:-0}\"" in script
    assert "REQUIRE_AUBO_MOTION_SMOKE=\"${REQUIRE_AUBO_MOTION_SMOKE:-1}\"" in script
    assert "REQUIRE_GRIPPER_MOTION_SMOKE=\"${REQUIRE_GRIPPER_MOTION_SMOKE:-auto}\"" in script
    assert "CALIBRATION_REVIEW=\"${CALIBRATION_REVIEW:-output/calibration_review.json}\"" in script
    assert "CANDIDATE_VISUALIZATION=\"${CANDIDATE_VISUALIZATION:-output/candidate_visualization.json}\"" in script
    assert "should_require_gripper_motion_smoke()" in script
    assert '[[ "$MODE" == "pre-execute" || "$MODE" == "execute" ]]' in script
    assert "if [[ \"$SKIP_PRE_EXECUTE_GATE\" != \"1\" ]]" in script
    assert "--hardware-smoke-dir \"$HARDWARE_SMOKE_DIR\"" in script
    assert "--hardware-smoke-max-age-hours \"$HARDWARE_SMOKE_MAX_AGE_HOURS\"" in script
    assert "--candidate-visualization \"$CANDIDATE_VISUALIZATION\"" in script
    assert "--allow-missing-hardware-smoke" in script
    assert "--require-aubo-motion-smoke" in script
    assert "--require-gripper-motion-smoke" in script
    assert "--candidate-review" in script
    assert "--visualization-report \"$CANDIDATE_VISUALIZATION\"" in script
    assert "--require-visualization-report" in script
    assert "--calibration-review \"$CALIBRATION_REVIEW\"" in script
    assert "--report-json \"$HARDWARE_SMOKE_DIR/aubo_state.json\"" in script
    assert "--report-json \"$HARDWARE_SMOKE_DIR/aubo_safe_point.json\"" in script
    assert "--report-json \"$HARDWARE_SMOKE_DIR/gripper_state.json\"" in script
    assert "scripts/check_pre_execute_gate.py" in script
    assert "build_pre_execute_args()" in script
    assert "run_pre_execute_gate()" in script
    plan_only_case = script[script.index("  plan-only)"):script.index("  pre-grasp|approach|empty-path)")]
    assert "--dry-run" in plan_only_case
    assert "--execute" not in plan_only_case
    assert "--confirm-real-hardware" not in plan_only_case
    assert "if [[ \"$SKIP_PRE_EXECUTE_GATE\" != \"1\" ]]; then\n      run_pre_execute_gate\n    fi\n    EXECUTION_STAGE=\"$MODE\" exec \"$PYTHON_BIN\" grasp/run_closed_loop_grasp.py" in script
    graspnet_select_case = script[script.index("  graspnet-select)"):script.index("  diagnostics)")]
    assert "run_pre_execute_gate" not in graspnet_select_case
    assert "--visual-select-candidate" in graspnet_select_case
    assert "--confirm-real-hardware" in graspnet_select_case
    assert script.index("scripts/check_pre_execute_gate.py") < script.index("grasp/run_closed_loop_grasp.py \\\n      \"${COMMON_ARGS[@]}\" \\\n      --execute")


def test_ubuntu_deployment_doc_points_to_setup_preflight_dry_run_and_execute():
    text = (ROOT / "docs" / "ubuntu20_deployment.md").read_text(encoding="utf-8")

    assert "bash scripts/setup_ubuntu20_anygrasp.sh" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh package --apply" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh preflight --check-license" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh readiness" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh bringup" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh official-demo" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh example-infer" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh example-plan" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh pre-execute" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh first-status" in text
    assert "docs/first_grasp_runbook.md" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh visualize-candidates" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh review-calibration" in text
    assert "bash scripts/run_ubuntu_closed_loop.sh dry-run" in text
    assert "calibration/legacy_tcp_from_grasp.py" in text
    assert "T_GRASP_TCP=calibration/T_grasp_tcp.npy bash scripts/run_ubuntu_closed_loop.sh execute" in text
