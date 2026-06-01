"""CLI for AnyGrasp SDK diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRASP_DIR = PROJECT_ROOT / "grasp"
if str(GRASP_DIR) not in sys.path:
    sys.path.insert(0, str(GRASP_DIR))

from anygrasp_diagnostics import diagnose_anygrasp_sdk, format_report, report_to_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose official AnyGrasp SDK deployment and environment.")
    parser.add_argument("--sdk-root", default="third_party/anygrasp_sdk")
    parser.add_argument("--checkpoint-path", default="third_party/anygrasp_sdk/grasp_detection/log/checkpoint_detection.tar")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a readable report.")
    parser.add_argument("--output", default="", help="Optional path to write the report.")
    args = parser.parse_args()

    report = diagnose_anygrasp_sdk(args.sdk_root, args.checkpoint_path)
    text = report_to_json(report) if args.json else format_report(report)
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
