from __future__ import annotations

import argparse

from src.ml.opportunity_gate_counterfactual import (
    DEFAULT_FULL_OUTPUT,
    DEFAULT_SMOKE_OUTPUT,
    OpportunityGateConfig,
    OpportunityGateCounterfactual,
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
        description="Read-only Opportunity Sufficiency Gate counterfactual"
    )
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--smoke-date-count", type=int, default=3)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument("--baseline-metadata", default=DEFAULT_BASELINE_METADATA)
    parser.add_argument("--baseline-summary", default=DEFAULT_BASELINE_SUMMARY)
    parser.add_argument("--executable-dir", default=DEFAULT_EXECUTABLE_DIR)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def execute(args: argparse.Namespace) -> dict:
    output_dir = args.output_dir or (
        str(DEFAULT_SMOKE_OUTPUT) if args.mode == "smoke" else str(DEFAULT_FULL_OUTPUT)
    )
    service = OpportunityGateCounterfactual(
        OpportunityGateConfig(
            mode=args.mode,
            smoke_date_count=args.smoke_date_count,
            overwrite=args.overwrite,
        )
    )
    return service.run(
        dataset_path=args.dataset,
        baseline_oof_path=args.baseline_oof,
        baseline_metadata_path=args.baseline_metadata,
        baseline_summary_path=args.baseline_summary,
        executable_dir=args.executable_dir,
        output_dir=output_dir,
    )


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    print("Opportunity Sufficiency Gate Counterfactual")
    print("Mode: " + str(args.mode))
    print("Status: " + str(result["summary"]["candidate_status"]))
    print(
        "Output: "
        + str(
            args.output_dir
            or (DEFAULT_SMOKE_OUTPUT if args.mode == "smoke" else DEFAULT_FULL_OUTPUT)
        )
    )


if __name__ == "__main__":
    main()
