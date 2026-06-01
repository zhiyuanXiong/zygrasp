from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_grasp import main_argv


def test_run_grasp_defaults_to_graspnet_realsense_visual_selection():
    argv = main_argv(["run_grasp.py"])

    assert argv[:2] == ["run_grasp.py", "--provider"]
    assert "--provider" in argv
    assert argv[argv.index("--provider") + 1] == "graspnet"
    assert "--observation-source" in argv
    assert argv[argv.index("--observation-source") + 1] == "realsense"
    assert "--visual-select-candidate" in argv
    assert "--capture-dir" in argv
    assert argv[argv.index("--capture-dir") + 1] == "input/realsense_runs"
    assert "--output-dir" in argv
    assert argv[argv.index("--output-dir") + 1] == "output/grasp_runs"


def test_run_grasp_respects_explicit_provider_and_observation_source():
    argv = main_argv(
        [
            "run_grasp.py",
            "--provider",
            "mock",
            "--observation-source",
            "files",
            "--capture-dir",
            "input/custom",
            "--output-dir",
            "output/custom",
            "--no-visual-select-candidate",
        ]
    )

    assert argv.count("--provider") == 1
    assert argv[argv.index("--provider") + 1] == "mock"
    assert argv.count("--observation-source") == 1
    assert argv[argv.index("--observation-source") + 1] == "files"
    assert argv[argv.index("--capture-dir") + 1] == "input/custom"
    assert argv[argv.index("--output-dir") + 1] == "output/custom"
    assert "--visual-select-candidate" not in argv
