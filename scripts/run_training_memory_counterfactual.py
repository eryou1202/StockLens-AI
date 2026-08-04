from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ml.training_memory_counterfactual import (
    TrainingMemoryConfig,
    TrainingMemoryCounterfactual,
)


DEFAULT_DATASET = (
    "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
)
DEFAULT_BASELINE_OOF = "data/ml/evaluation/unified_oof_predictions.csv"
DEFAULT_EXECUTABLE_OUTCOMES = (
    "data/ml/executable_evaluation/executable_symbol_outcomes.csv"
)
DEFAULT_EXECUTABLE_METADATA = (
    "data/ml/executable_evaluation/executable_evaluation_metadata.json"
)
DEFAULT_EXECUTABLE_AUDIT = (
    "data/ml/executable_evaluation/executable_data_audit.json"
)
DEFAULT_MARKET_DATA = None
DEFAULT_OUTPUT = "data/ml/challengers/training_memory_v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Research-only Training Memory & Sample Weighting "
            "Counterfactual v1.0"
        )
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument(
        "--executable-outcomes",
        default=DEFAULT_EXECUTABLE_OUTCOMES,
    )
    parser.add_argument(
        "--executable-metadata",
        default=DEFAULT_EXECUTABLE_METADATA,
    )
    parser.add_argument(
        "--executable-audit",
        default=DEFAULT_EXECUTABLE_AUDIT,
    )
    parser.add_argument(
        "--executable-contract-manifest",
        required=True,
        help="Frozen Executable Outcome contract manifest; no bypass exists",
    )
    parser.add_argument(
        "--market-data",
        default=DEFAULT_MARKET_DATA,
        help=(
            "Override local market roots. The frozen contract is used "
            "when omitted."
        ),
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument(
        "--smoke-date-count",
        type=int,
        choices=[2, 3],
        default=3,
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def execute(args: argparse.Namespace) -> dict:
    baseline_oof = Path(args.baseline_oof)
    counterfactual = TrainingMemoryCounterfactual(
        TrainingMemoryConfig(
            mode=args.mode,
            start_date=args.start_date,
            end_date=args.end_date,
            smoke_date_count=args.smoke_date_count,
        )
    )
    return counterfactual.run(
        dataset_path=args.dataset,
        baseline_oof_path=baseline_oof,
        baseline_metadata_path=baseline_oof.with_name(
            "unified_model_evaluation_metadata.json"
        ),
        baseline_summary_path=baseline_oof.with_name(
            "unified_model_evaluation_summary.json"
        ),
        executable_outcomes_path=args.executable_outcomes,
        executable_metadata_path=args.executable_metadata,
        executable_audit_path=args.executable_audit,
        executable_contract_manifest_path=(
            args.executable_contract_manifest
        ),
        market_data_path=args.market_data,
        output_dir=args.output_dir,
        overwrite=bool(args.overwrite),
    )


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    summary = result["summary"]
    print(json.dumps({
        "counterfactual_version": summary["counterfactual_version"],
        "evaluation_mode": summary["evaluation_mode"],
        "outcome_contract_parity": summary[
            "outcome_contract_parity"
        ]["outcome_contract_parity"],
        "training_memory_hypothesis_status": summary[
            "training_memory_hypothesis_status"
        ],
        "next_research_direction": summary["next_research_direction"],
        "variant_statuses": {
            name: value["status"]
            for name, value in summary["variant_acceptance"].items()
        },
        "output_dir": str(Path(args.output_dir)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
