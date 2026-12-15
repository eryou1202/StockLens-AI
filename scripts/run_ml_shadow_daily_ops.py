from __future__ import annotations

import argparse
import json

from src.ml.shadow_daily_ops import ShadowDailyOps, ShadowDailyOpsConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan, execute, or validate research-only ML Shadow daily operations"
    )
    parser.add_argument("--mode", choices=("plan", "execute", "validate"), default="plan")
    parser.add_argument("--target-date")
    parser.add_argument("--cache-dir", default="data/ml/cache")
    parser.add_argument("--daily-dataset-dir", default="data/ml/daily_refresh")
    parser.add_argument("--shadow-dir", default="data/ml/shadow_mode")
    parser.add_argument(
        "--source-dataset",
        default="data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
    )
    parser.add_argument("--data-quality-dir", default="data/data_quality")
    parser.add_argument(
        "--material-conflict-summary",
        default="data/data_quality/local_market_conflict_repair_summary.json",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = ShadowDailyOps(ShadowDailyOpsConfig(
        mode=args.mode,
        target_date=args.target_date,
        cache_dir=args.cache_dir,
        daily_dataset_dir=args.daily_dataset_dir,
        shadow_dir=args.shadow_dir,
        source_dataset=args.source_dataset,
        data_quality_dir=args.data_quality_dir,
        material_conflict_summary=args.material_conflict_summary,
    )).run()
    print(json.dumps({
        "mode": result.get("mode"),
        "target_date": result.get("target_date"),
        "status": result.get("status", "planned"),
        "workflow_ready": result.get("workflow_ready"),
        "blockers": result.get("blockers", []),
        "output": result.get("output_dir") or result.get("run_summary"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
