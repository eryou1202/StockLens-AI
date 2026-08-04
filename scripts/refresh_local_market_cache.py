from __future__ import annotations

import argparse
import json

from src.data.local_market_cache_refresh import (
    LocalMarketCacheRefreshService,
    LocalMarketRefreshConfig,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plan or execute an incremental refresh of the canonical local "
            "market cache"
        )
    )
    parser.add_argument(
        "--plan",
        default="data/data_quality/local_market_update_plan.json",
    )
    parser.add_argument(
        "--oof",
        default="data/ml/evaluation/unified_oof_predictions.csv",
    )
    parser.add_argument("--cache-dir", default="data/ml/cache")
    parser.add_argument("--provider", default="baostock")
    parser.add_argument("--frequency", default="1d")
    parser.add_argument("--adjustment", default="qfq")
    parser.add_argument(
        "--mode",
        choices=["dry-run", "execute", "validate"],
        default="dry-run",
    )
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--symbols", nargs="*", default=[])
    parser.add_argument("--symbols-from-oof", action="store_true")
    parser.add_argument("--repair-conflicts", action="store_true")
    parser.add_argument(
        "--conflict-summary",
        default=(
            "data/ml/executable_evaluation/"
            "local_market_source_conflict_summary.json"
        ),
    )
    parser.add_argument(
        "--conflict-details",
        default=(
            "data/ml/executable_evaluation/local_market_source_conflicts.csv"
        ),
    )
    parser.add_argument(
        "--coverage-index",
        default=(
            "data/ml/executable_evaluation/local_market_coverage_index.csv"
        ),
    )
    parser.add_argument(
        "--coverage-summary",
        default=(
            "data/ml/executable_evaluation/local_market_coverage_summary.json"
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite-manifest", action="store_true")
    parser.add_argument("--max-symbols", type=int)
    parser.add_argument("--output-dir", default="data/data_quality")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    symbols = tuple(
        item.strip()
        for value in args.symbols
        for item in value.split(",")
        if item.strip()
    )
    config = LocalMarketRefreshConfig(
        plan_path=args.plan,
        oof_path=args.oof,
        cache_dir=args.cache_dir,
        provider=args.provider,
        frequency=args.frequency,
        adjustment=args.adjustment,
        mode=args.mode,
        start=args.start,
        end=args.end,
        symbols=symbols,
        symbols_from_oof=args.symbols_from_oof,
        repair_conflicts=args.repair_conflicts,
        conflict_summary_path=args.conflict_summary,
        conflict_details_path=args.conflict_details,
        coverage_index_path=args.coverage_index,
        coverage_summary_path=args.coverage_summary,
        resume=args.resume,
        overwrite_manifest=args.overwrite_manifest,
        max_symbols=args.max_symbols,
        output_dir=args.output_dir,
    )
    result = LocalMarketCacheRefreshService(config).run()
    print(json.dumps({
        "mode": args.mode,
        "status": result["summary"]["status"],
        "task_count": result["plan"]["task_count"],
        "symbol_count": result["plan"]["symbol_count"],
        "estimated_provider_queries": result["plan"][
            "estimated_provider_queries"
        ],
        "canonical_destination": result["plan"][
            "canonical_destination"
        ],
        "command_executed": result["plan"]["command_executed"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
