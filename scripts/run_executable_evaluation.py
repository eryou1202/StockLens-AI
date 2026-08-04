from __future__ import annotations

import argparse
import json

from src.ml.executable_evaluation import (
    ExecutableEvaluationConfig,
    ExecutableEvaluator,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Baseline OOF next-open executability using local data only"
    )
    parser.add_argument(
        "--dataset",
        default=(
            "data/ml/"
            "ml_research_dataset_liquid500_context_relative_daily_latest.csv"
        ),
    )
    parser.add_argument(
        "--baseline-oof",
        default="data/ml/evaluation/unified_oof_predictions.csv",
    )
    parser.add_argument("--market-data")
    parser.add_argument(
        "--output-dir",
        default="data/ml/executable_evaluation",
    )
    parser.add_argument("--mode", choices=["audit", "smoke", "full"], default="audit")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--entry-price", choices=["open"], default="open")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--update-plan-output",
        default="data/data_quality/local_market_update_plan.json",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    evaluator = ExecutableEvaluator(ExecutableEvaluationConfig(
        mode=args.mode,
        entry_price=args.entry_price,
        start_date=args.start_date,
        end_date=args.end_date,
    ))
    result = evaluator.run(
        args.dataset,
        args.baseline_oof,
        args.output_dir,
        market_data_path=args.market_data,
        overwrite=args.overwrite,
        update_plan_path=args.update_plan_output,
    )
    print(json.dumps({
        "mode": args.mode,
        "executable_signal_status": result["summary"]["executable_signal_status"],
        "next_model_direction": result["summary"]["next_model_direction"],
        "full_history_replay_allowed": result["audit"]["full_history_replay_allowed"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
