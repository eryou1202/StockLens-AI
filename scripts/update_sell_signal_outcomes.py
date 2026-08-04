from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from contextlib import nullcontext
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from src.data.market_data_provider import MarketDataProvider
from src.data.provider_factory import create_market_data_provider
from src.portfolio.position_manager import PositionManager
from src.portfolio.position_schema import Position
from src.recommendation.recommendation_schema import Recommendation
from src.tracking.sell_signal_outcome_tracker import (
    HORIZONS,
    SellSignalOutcomeConfig,
    SellSignalOutcomeTracker,
)


def parse_horizons(value: str) -> tuple[int, ...]:
    try:
        horizons = tuple(sorted({int(item.strip()) for item in value.split(",")}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("horizons must be comma-separated integers") from exc
    if not horizons or any(horizon not in HORIZONS for horizon in horizons):
        raise argparse.ArgumentTypeError(f"horizons must be a subset of {HORIZONS}")
    return horizons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect and update research-only sell signal outcomes"
    )
    parser.add_argument("--mode", choices=["collect", "update", "all"], default="all")
    parser.add_argument("--as-of-date", type=date.fromisoformat)
    parser.add_argument("--horizons", type=parse_horizons, default=HORIZONS)
    parser.add_argument("--effective-threshold-5d", type=float, default=-0.03)
    parser.add_argument("--harmful-threshold-5d", type=float, default=0.03)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", default="data/tracking")
    parser.add_argument("--database")
    parser.add_argument("--use-cache", action="store_true")
    return parser


def execute(
    args: argparse.Namespace,
    *,
    provider: MarketDataProvider | None = None,
    recommendations: list[Recommendation] | None = None,
    positions: list[Position] | None = None,
    settings: Any | None = None,
) -> dict[str, Any]:
    if settings is None:
        from src.config.settings import load_settings

        settings = load_settings()
    source_database = Path(args.database or settings.database_path)
    if args.dry_run:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            temporary_database = Path(directory) / "signals.sqlite"
            if source_database.exists():
                shutil.copy2(source_database, temporary_database)
            return _execute_with_database(
                args,
                temporary_database,
                settings,
                provider,
                recommendations,
                positions,
                write_outputs=False,
            )
    return _execute_with_database(
        args,
        source_database,
        settings,
        provider,
        recommendations,
        positions,
        write_outputs=True,
    )


def _execute_with_database(
    args: argparse.Namespace,
    database_path: Path,
    settings: Any,
    provider: MarketDataProvider | None,
    recommendations: list[Recommendation] | None,
    positions: list[Position] | None,
    *,
    write_outputs: bool,
) -> dict[str, Any]:
    needs_provider = args.mode in {"update", "all"} or recommendations is None
    selected_provider = provider
    if selected_provider is None and needs_provider:
        selected_provider = create_market_data_provider(
            settings.market_provider,
            cache_dir=settings.cache_dir,
            use_cache=bool(args.use_cache),
        )
    config = SellSignalOutcomeConfig(
        horizons=tuple(args.horizons),
        effective_threshold_5d=float(args.effective_threshold_5d),
        harmful_threshold_5d=float(args.harmful_threshold_5d),
        adjust_type=settings.market_adjust_type,
    )
    tracker = SellSignalOutcomeTracker(
        database_path,
        market_data_provider=selected_provider,
        config=config,
    )
    as_of = args.as_of_date or date.today()
    collection = tracker.empty_update_summary()
    update = tracker.empty_update_summary()
    session = (
        selected_provider.session()
        if selected_provider is not None
        else nullcontext()
    )
    with session:
        if args.mode in {"collect", "all"}:
            collected = recommendations
            if collected is None:
                from scripts.check_sell_signals import (
                    build_open_position_sell_signals,
                )

                collected = build_open_position_sell_signals(
                    as_of_time=datetime.combine(as_of, time(15, 0)),
                    use_cache=bool(args.use_cache),
                    force_refresh=not bool(args.use_cache),
                    market_data_provider=selected_provider,
                    database_path=str(database_path),
                )
            current_positions = positions
            if current_positions is None:
                current_positions = PositionManager(
                    str(database_path)
                ).list_positions("active")
            collection = tracker.collect_signals(
                collected,
                current_positions,
                dry_run=bool(args.dry_run),
            )
        if args.mode in {"update", "all"}:
            update = tracker.update_outcomes(
                as_of_date=as_of,
                horizons=args.horizons,
                refresh=bool(args.refresh),
                dry_run=bool(args.dry_run),
            )

    changed_signal_ids = set(collection.get("_changed_signal_ids") or [])
    changed_signal_ids.update(update.get("_changed_signal_ids") or [])
    combined = {
        "signals_found": (
            collection["signals_found"]
            if args.mode in {"collect", "all"}
            else update["signals_found"]
        ),
        "new_signals_inserted": collection["new_signals_inserted"],
        "processed_count": (
            update["processed_count"]
            if args.mode in {"update", "all"}
            else collection["processed_count"]
        ),
        "rows_changed": collection["rows_changed"] + update["rows_changed"],
        "unchanged_count": collection["unchanged_count"] + update["unchanged_count"],
        "anchor_resolved_count": update["anchor_resolved_count"],
        "missing_anchor_count": update["missing_anchor_count"],
        "unsupported_intraday_anchor_count": update[
            "unsupported_intraday_anchor_count"
        ],
        "insufficient_future_bars_count": update[
            "insufficient_future_bars_count"
        ],
        "provider_error_count": update["provider_error_count"],
        "signals_scanned_count": (
            collection["signals_scanned_count"]
            if args.mode in {"collect", "all"}
            else update["signals_scanned_count"]
        ),
        "signals_new_count": collection["signals_new_count"],
        "signals_existing_count": (
            collection["signals_existing_count"]
            if args.mode == "collect"
            else update["signals_existing_count"]
        ),
        "signal_snapshots_inserted_count": collection[
            "signal_snapshots_inserted_count"
        ],
        "outcome_rows_inserted_count": collection[
            "outcome_rows_inserted_count"
        ],
        "outcome_rows_updated_count": update["outcome_rows_updated_count"],
        "outcome_rows_unchanged_count": (
            collection["outcome_rows_unchanged_count"]
            + update["outcome_rows_unchanged_count"]
        ),
        "completed_outcomes_count": (
            collection["completed_outcomes_count"]
            if args.mode == "collect"
            else update["completed_outcomes_count"]
        ),
        "pending_outcomes_count": (
            collection["pending_outcomes_count"]
            if args.mode == "collect"
            else update["pending_outcomes_count"]
        ),
        "database_rows_changed_count": (
            collection["database_rows_changed_count"]
            + update["database_rows_changed_count"]
        ),
        "logical_signals_changed_count": len(changed_signal_ids),
        "signals_existing_before_collection_count": collection[
            "signals_existing_before_collection_count"
        ],
        "signals_present_after_collection_count": (
            collection["signals_present_after_collection_count"]
            if args.mode in {"collect", "all"}
            else update["signals_present_after_collection_count"]
        ),
        "eligible_outcome_rows_evaluated_count": update[
            "eligible_outcome_rows_evaluated_count"
        ],
        "would_change_database_rows_count": (
            collection["would_change_database_rows_count"]
            + update["would_change_database_rows_count"]
        ),
        "would_change_logical_signals_count": len(set(
            (collection.get("_would_change_signal_ids") or [])
            + (update.get("_would_change_signal_ids") or [])
        )),
    }
    combined["rows_changed"] = combined["database_rows_changed_count"]
    for horizon in HORIZONS:
        combined[f"filled_{horizon}d_count"] = update[
            f"filled_{horizon}d_count"
        ]
        combined[f"pending_{horizon}d_count"] = update[
            f"pending_{horizon}d_count"
        ]
    result: dict[str, Any] = {
        **combined,
        "collection": collection,
        "update": update,
        "dry_run": bool(args.dry_run),
        "research_counterfactual": True,
        "count_semantic_version": "sell_outcome_counts_v2",
        "count_semantics": {
            "processed_count": (
                "eligible outcome rows evaluated in update/all mode; "
                "signals scanned in collect-only mode"
            ),
            "rows_changed": (
                "compatibility alias for database_rows_changed_count"
            ),
            "database_rows_changed_count": (
                "actual sell_signal_outcomes inserts plus update statements "
                "that changed a stored row"
            ),
            "logical_signals_changed_count": (
                "unique signal_id values inserted or updated"
            ),
            "signals_existing_before_collection_count": (
                "stored logical signal rows before collection"
            ),
            "signals_present_after_collection_count": (
                "stored logical signal rows after collection"
            ),
            "eligible_outcome_rows_evaluated_count": (
                "logical signals evaluated for requested horizons"
            ),
            "would_change_database_rows_count": (
                "counterfactual changed rows in dry-run; actual writes remain zero"
            ),
        },
    }
    if write_outputs:
        result["reports"] = tracker.export_reports(args.output_dir)
    return result


def main() -> None:
    args = build_parser().parse_args()
    result = execute(args)
    print("StockLens Sell Signal Outcome Tracker v1.0")
    for key in (
        "signals_found",
        "new_signals_inserted",
        "processed_count",
        "rows_changed",
        "unchanged_count",
        "filled_1d_count",
        "filled_3d_count",
        "filled_5d_count",
        "filled_10d_count",
        "pending_1d_count",
        "pending_3d_count",
        "pending_5d_count",
        "pending_10d_count",
        "anchor_resolved_count",
        "missing_anchor_count",
        "unsupported_intraday_anchor_count",
        "insufficient_future_bars_count",
        "provider_error_count",
    ):
        print(f"{key}: {result[key]}")
    print(json.dumps(
        {
            "dry_run": result["dry_run"],
            "research_counterfactual": result["research_counterfactual"],
        },
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
