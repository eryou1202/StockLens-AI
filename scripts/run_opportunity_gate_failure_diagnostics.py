from __future__ import annotations

import argparse
from pathlib import Path

from src.ml.opportunity_gate_failure_diagnostics import (
    DEFAULT_ARCHIVE_MANIFEST,
    DEFAULT_BASELINE_METADATA,
    DEFAULT_BASELINE_SUMMARY,
    DEFAULT_EXECUTABLE_DIR,
    DEFAULT_STATE_DOCUMENT,
    FORMAL_GATE_DIR,
    FORMAL_OUTPUT,
    OpportunityGateFailureDiagnostics,
)


DEFAULT_DATASET = "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
DEFAULT_BASELINE_OOF = "data/ml/evaluation/unified_oof_predictions.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Opportunity Gate v1 failure diagnostics"
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument("--baseline-metadata", default=str(DEFAULT_BASELINE_METADATA))
    parser.add_argument("--baseline-summary", default=str(DEFAULT_BASELINE_SUMMARY))
    parser.add_argument("--executable-dir", default=str(DEFAULT_EXECUTABLE_DIR))
    parser.add_argument("--gate-dir", default=str(FORMAL_GATE_DIR))
    parser.add_argument("--archive-manifest", default=str(DEFAULT_ARCHIVE_MANIFEST))
    parser.add_argument("--state-document", default=str(DEFAULT_STATE_DOCUMENT))
    parser.add_argument("--output-dir", default=str(FORMAL_OUTPUT))
    return parser


def execute(args: argparse.Namespace) -> dict:
    return OpportunityGateFailureDiagnostics().run(
        dataset_path=args.dataset,
        baseline_oof_path=args.baseline_oof,
        baseline_metadata_path=args.baseline_metadata,
        baseline_summary_path=args.baseline_summary,
        executable_dir=args.executable_dir,
        gate_dir=args.gate_dir,
        archive_manifest_path=args.archive_manifest,
        state_document_path=args.state_document,
        output_dir=args.output_dir,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    summary = result["summary"]
    print("Opportunity Gate v1 Failure Diagnostics")
    print("Status: " + str(summary["diagnostic_status"]))
    print("Conclusion: " + str(summary["primary_conclusion"]))
    print("Output: " + str(Path(args.output_dir)))


if __name__ == "__main__":
    main()
