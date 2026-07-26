from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ml.regime_interaction_challenger import (
    RegimeInteractionChallenger,
    RegimeInteractionConfig,
)


DEFAULT_DATASET = (
    "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
)
DEFAULT_BASELINE_OOF = "data/ml/evaluation/unified_oof_predictions.csv"
DEFAULT_OUTPUT = "data/ml/challengers/regime_interaction"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research-only Regime-Interaction Logistic Challenger v1.0"
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--baseline-oof", default=DEFAULT_BASELINE_OOF)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def execute(args: argparse.Namespace) -> dict:
    baseline_oof = Path(args.baseline_oof)
    config = RegimeInteractionConfig(
        mode=args.mode,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    challenger = RegimeInteractionChallenger(config)
    return challenger.run(
        dataset_path=args.dataset,
        baseline_oof_path=baseline_oof,
        baseline_metadata_path=baseline_oof.with_name(
            "unified_model_evaluation_metadata.json"
        ),
        baseline_summary_path=baseline_oof.with_name(
            "unified_model_evaluation_summary.json"
        ),
        output_dir=args.output_dir,
        overwrite=bool(args.overwrite),
    )


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    summary = result["summary"]
    print("StockLens AI Regime-Interaction Logistic Challenger v1.0")
    print(f"mode: {summary['evaluation_mode']}")
    print(f"challenger_status: {summary['challenger_status']}")
    print(f"prediction_rows: {summary['prediction_rows']}")
    print(f"interaction_count: {summary['interaction_count']}")
    print(f"duplicate_key_count: {summary['duplicate_key_count']}")
    print(json.dumps(
        {
            "baseline_files_unchanged": summary["baseline_files_unchanged"],
            "research_candidate_meaning": summary[
                "research_candidate_meaning"
            ],
            "output_dir": str(Path(args.output_dir)),
        },
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
