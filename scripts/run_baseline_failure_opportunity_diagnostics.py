from __future__ import annotations

import argparse

from src.ml.baseline_failure_opportunity_diagnostics import (
    BaselineFailureOpportunityDiagnostics,
)
from src.research.research_preflight import (
    DEFAULT_BASELINE_METADATA,
    DEFAULT_BASELINE_OOF,
    DEFAULT_BASELINE_SUMMARY,
    DEFAULT_DATASET,
    DEFAULT_EXECUTABLE_DIR,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Baseline failure and opportunity diagnostics"
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument("--baseline-metadata", default=DEFAULT_BASELINE_METADATA)
    parser.add_argument("--baseline-summary", default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--executable-dir", default=DEFAULT_EXECUTABLE_DIR)
    parser.add_argument(
        "--output-dir",
        default="data/ml/diagnostics/baseline_failure_opportunity_v1",
    )
    return parser


def execute(args: argparse.Namespace) -> dict:
    return BaselineFailureOpportunityDiagnostics().run(
        dataset_path=args.dataset,
        baseline_oof_path=args.baseline_oof,
        baseline_metadata_path=args.baseline_metadata,
        baseline_summary_path=args.baseline_summary,
        executable_dir=args.executable_dir,
        output_dir=args.output_dir,
    )


def main() -> None:
    args = build_parser().parse_args()
    report = execute(args)
    print("Baseline Failure Opportunity Diagnostics")
    print("Status: " + str(report["summary"]["diagnostic_status"]))
    print("Conclusion: " + str(report["summary"]["conclusion"]))
    print("Output: data/ml/diagnostics/baseline_failure_opportunity_v1")


if __name__ == "__main__":
    main()
