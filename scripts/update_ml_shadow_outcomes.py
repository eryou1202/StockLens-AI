from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.market_cache_contract import (
    inspect_market_cache_file,
    normalize_market_symbol,
)
from src.ml.daily_dataset_refresh import (
    confirmed_non_trading_by_date_from_cache_frames,
    inspect_label_maturity,
)
from src.ml.shadow_data_quality import (
    apply_evaluation_eligibility,
    read_quality_ledger,
)
from src.ml.shadow_manifest import atomic_write_json


HORIZONS = (1, 3, 5, 10)
TOPK_BUCKETS = ("top10", "top20", "top50", "outside_top50")
OUTCOME_COLUMNS = [
    "future_return_1d", "future_return_3d", "future_return_5d",
    "future_return_10d", "future_excess_return_5d", "future_rank_pct_5d",
    "hit_5d", "outcome_status",
]


def _read_research_dataset(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, encoding="utf-8-sig", nrows=0)
    dtype = {"label_error": "string"} if "label_error" in header.columns else None
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False,
        dtype=dtype,
    )


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if np.isfinite(result) else None


def _mean(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce")
    value = values.mean()
    return None if pd.isna(value) else float(value)


def _completed_mask(frame: pd.DataFrame, horizon: int) -> pd.Series:
    column = f"future_return_{horizon}d"
    if column not in frame.columns:
        return pd.Series(False, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").notna()


def _add_completion_counts(target: dict[str, Any], frame: pd.DataFrame) -> None:
    total = len(frame)
    for horizon in HORIZONS:
        completed = int(_completed_mask(frame, horizon).sum())
        target[f"completed_{horizon}d_count"] = completed
        target[f"pending_{horizon}d_count"] = int(total - completed)


def _bucket_frame(frame: pd.DataFrame, bucket: str) -> pd.DataFrame:
    if bucket == "top10":
        values = {"top10"}
    elif bucket == "top20":
        values = {"top10", "top20"}
    elif bucket == "top50":
        values = {"top10", "top20", "top50"}
    else:
        values = {bucket}
    return frame.loc[frame["ml_bucket"].isin(values)]


def _add_topk_multi_horizon_metrics(
    target: dict[str, Any],
    frame: pd.DataFrame,
) -> None:
    outside = _bucket_frame(frame, "outside_top50")
    outside_returns = {
        horizon: _mean(outside[f"future_return_{horizon}d"])
        for horizon in HORIZONS
    }
    for bucket in TOPK_BUCKETS:
        group = _bucket_frame(frame, bucket)
        for horizon in HORIZONS:
            avg_return = _mean(group[f"future_return_{horizon}d"])
            target[f"{bucket}_avg_return_{horizon}d"] = avg_return
            if bucket != "outside_top50":
                outside_return = outside_returns[horizon]
                target[f"{bucket}_excess_vs_outside_{horizon}d"] = (
                    None if avg_return is None or outside_return is None
                    else avg_return - outside_return
                )


def _group_metrics(frame: pd.DataFrame, dimension: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = frame.groupby(dimension, dropna=False, sort=True)
    for value, group in grouped:
        completed_5d = _completed_mask(group, 5)
        row: dict[str, Any] = {
            dimension: None if pd.isna(value) else str(value),
            "total_signals": int(len(group)),
            "completed_5d_count": int(completed_5d.sum()),
            "pending_count": int((~completed_5d).sum()),
            "avg_return_1d": _mean(group["future_return_1d"]),
            "avg_return_3d": _mean(group["future_return_3d"]),
            "avg_return_5d": _mean(group["future_return_5d"]),
            "avg_return_10d": _mean(group["future_return_10d"]),
            "avg_excess_return_5d": _mean(group["future_excess_return_5d"]),
            "avg_rank_pct_5d": _mean(group["future_rank_pct_5d"]),
            "hit_rate_5d": _mean(group["hit_5d"]),
        }
        _add_completion_counts(row, group)
        rows.append(row)
    return rows


def _date_metrics(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = frame.groupby("as_of_date", dropna=False, sort=True)
    for value, group in grouped:
        completed_5d = _completed_mask(group, 5)
        row: dict[str, Any] = {
            "as_of_date": None if pd.isna(value) else str(value),
            "total_signals": int(len(group)),
            "completed_5d_count": int(completed_5d.sum()),
            "pending_count": int((~completed_5d).sum()),
            "avg_return_1d": _mean(group["future_return_1d"]),
            "avg_return_3d": _mean(group["future_return_3d"]),
            "avg_return_5d": _mean(group["future_return_5d"]),
            "avg_return_10d": _mean(group["future_return_10d"]),
            "avg_excess_return_5d": _mean(group["future_excess_return_5d"]),
            "avg_rank_pct_5d": _mean(group["future_rank_pct_5d"]),
            "hit_rate_5d": _mean(group["hit_5d"]),
        }
        _add_completion_counts(row, group)
        _add_topk_multi_horizon_metrics(row, group)
        rows.append(row)
    return rows


def _dataset_label_frontiers(
    dataset: pd.DataFrame,
    *,
    expected_symbols: set[str] | None = None,
    confirmed_non_trading_by_date: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    dates = pd.to_datetime(dataset.get("as_of_date"), errors="coerce")
    symbols = {
        str(value).strip().upper()
        for value in dataset.get("symbol", pd.Series(dtype="string")).dropna()
        if str(value).strip()
    }
    calendar = sorted({value.normalize().date().isoformat() for value in dates.dropna()})
    if not calendar or not symbols:
        return {
            "dataset_label_actual_frontier_by_horizon": {},
            "dataset_future_top30_5d_actual_frontier": None,
        }
    maturity = inspect_label_maturity(
        dataset,
        calendar[-1],
        calendar,
        expected_symbols=expected_symbols or symbols,
        expected_symbol_count=len(expected_symbols or symbols),
        confirmed_non_trading_by_date=confirmed_non_trading_by_date,
    )
    return {
        "dataset_label_actual_frontier_by_horizon": maturity[
            "actual_frontier_by_horizon"
        ],
        "dataset_future_top30_5d_actual_frontier": maturity[
            "future_top30_5d_actual_frontier"
        ],
        "dataset_label_pending_row_count_by_horizon": maturity[
            "pending_row_count_by_horizon"
        ],
        "dataset_label_maturity_basis": maturity["maturity_basis"],
        "dataset_confirmed_non_trading_by_date": maturity[
            "confirmed_non_trading_by_date"
        ],
    }


def _confirmed_non_trading_cache_evidence(
    cache_dir: Path,
    *,
    provider: str,
    frequency: str,
    adjustment: str,
    expected_symbols: set[str],
) -> dict[str, list[str]]:
    canonical = cache_dir
    expected_parts = (provider.lower(), frequency.lower(), adjustment.lower())
    if tuple(part.lower() for part in canonical.parts[-3:]) != expected_parts:
        canonical = canonical / provider / frequency / adjustment
    frames_by_symbol: dict[str, pd.DataFrame] = {}
    for path in sorted(canonical.glob("*.csv")):
        fallback = normalize_market_symbol(path.stem.replace("_", "."))
        record, frame = inspect_market_cache_file(
            path,
            fallback_symbol=fallback,
            expected_provider=provider,
            expected_frequency=frequency,
            expected_adjustment=adjustment,
            required_fields=("open", "close", "pre_close", "trade_status", "is_st"),
            require_manifest=True,
        )
        if frame is not None and record["reader_contract_valid"]:
            frames_by_symbol[str(record["symbol"]).upper()] = frame
    return confirmed_non_trading_by_date_from_cache_frames(
        frames_by_symbol,
        expected_symbols,
    )


def _apply_confirmed_non_trading_status(
    outcomes: pd.DataFrame,
    confirmed_non_trading_by_date: dict[str, list[str]],
) -> pd.DataFrame:
    """Mark known suspended signals without manufacturing a return."""

    result = outcomes.copy()
    evidence = {
        (str(date_text), str(symbol).strip().upper())
        for date_text, symbols in confirmed_non_trading_by_date.items()
        for symbol in symbols
    }
    identities = list(zip(
        result["as_of_date"].astype(str),
        result["symbol"].astype("string").str.strip().str.upper(),
    ))
    suspended = pd.Series(
        [identity in evidence for identity in identities],
        index=result.index,
        dtype="boolean",
    )
    result["confirmed_non_trading"] = suspended
    result.loc[suspended.fillna(False), "outcome_status"] = "not_executable"
    return result


def _summary(
    frame: pd.DataFrame,
    history_file: str,
    dataset: str,
    dataset_frame: pd.DataFrame,
    quality_ledger: pd.DataFrame | None = None,
    expected_symbols: set[str] | None = None,
    confirmed_non_trading_by_date: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    qualified, quality_counts = apply_evaluation_eligibility(frame, quality_ledger)
    execution_eligible = qualified["outcome_status"].ne("not_executable")
    evaluation_frame = qualified.loc[
        qualified["evaluation_eligible"] & execution_eligible
    ].copy()
    completed_5d = _completed_mask(evaluation_frame, 5)
    summary: dict[str, Any] = {
        "history_file": history_file,
        "dataset": dataset,
        "total_signals": int(len(frame)),
        "total_rows": int(len(frame)),
        "completed_5d_count": int(completed_5d.sum()),
        "pending_count": int((~completed_5d).sum()),
        "bucket_scope": {
            "top10": "ml_bucket == top10",
            "top20": "top10 + top20 cumulative",
            "top50": "top10 + top20 + top50 cumulative",
            "outside_top50": "ml_bucket == outside_top50",
        },
    }
    summary.update(quality_counts)
    summary["not_executable_row_count"] = int((~execution_eligible).sum())
    summary["performance_evaluation_row_count"] = int(len(evaluation_frame))
    _add_completion_counts(summary, evaluation_frame)
    signal_dates = pd.to_datetime(frame.get("as_of_date"), errors="coerce")
    summary["latest_signal_date"] = (
        signal_dates.max().date().isoformat()
        if signal_dates.notna().any() else None
    )
    for horizon in HORIZONS:
        completed = evaluation_frame.loc[
            _completed_mask(evaluation_frame, horizon)
        ].copy()
        dates = pd.to_datetime(completed.get("as_of_date"), errors="coerce")
        summary[f"latest_completed_{horizon}d_date"] = (
            dates.max().date().isoformat() if dates.notna().any() else None
        )
    _add_topk_multi_horizon_metrics(summary, evaluation_frame)
    for bucket in ("top10", "top20", "top50"):
        group = _bucket_frame(evaluation_frame, bucket)
        summary[f"{bucket}_hit_rate_5d"] = _mean(group["hit_5d"])
    for level in ("extreme", "high", "medium", "low"):
        group = evaluation_frame.loc[
            evaluation_frame["shadow_risk_level"].eq(level)
        ]
        summary[f"{level}_avg_return_5d"] = _mean(group["future_return_5d"])
    summary["aggregations"] = {
        "by_ml_bucket": _group_metrics(evaluation_frame, "ml_bucket"),
        "by_shadow_risk_level": _group_metrics(
            evaluation_frame, "shadow_risk_level"
        ),
        "by_shadow_action": _group_metrics(evaluation_frame, "shadow_action"),
        "by_as_of_date": _date_metrics(evaluation_frame),
    }
    summary["research_only_note"] = (
        "ML shadow outcomes are research statistics and do not affect formal recommendations."
    )
    summary.update(_dataset_label_frontiers(
        dataset_frame,
        expected_symbols=expected_symbols,
        confirmed_non_trading_by_date=confirmed_non_trading_by_date,
    ))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Update research-only ML shadow outcomes")
    parser.add_argument(
        "--history-file", default="data/ml/shadow_mode/ml_shadow_history.csv"
    )
    parser.add_argument(
        "--dataset",
        default="data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
    )
    parser.add_argument("--output-dir", default="data/ml/shadow_mode")
    parser.add_argument(
        "--source-dataset",
        default="data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv",
        help="frozen fixed-universe source used only for maturity denominators",
    )
    parser.add_argument("--cache-dir", default="data/ml/cache")
    parser.add_argument("--provider", default="baostock")
    parser.add_argument("--frequency", default="1d")
    parser.add_argument("--adjustment", default="qfq")
    parser.add_argument(
        "--quality-ledger",
        help=(
            "defaults to ml_shadow_data_quality_ledger.csv inside --output-dir; "
            "only explicit false findings are excluded from research aggregates"
        ),
    )
    args = parser.parse_args()

    history_path = Path(args.history_file)
    dataset_path = Path(args.dataset)
    source_dataset_path = Path(args.source_dataset)
    if not history_path.exists():
        parser.error(f"history file not found: {history_path}")
    if not dataset_path.exists():
        parser.error(f"dataset not found: {dataset_path}")
    if not source_dataset_path.exists():
        parser.error(f"source dataset not found: {source_dataset_path}")
    history = pd.read_csv(history_path, encoding="utf-8-sig")
    dataset = _read_research_dataset(dataset_path)
    source_dataset = _read_research_dataset(source_dataset_path)
    required_history = {
        "as_of_date", "symbol", "ml_bucket", "shadow_risk_level", "shadow_action"
    }
    missing_history = sorted(required_history.difference(history.columns))
    if missing_history:
        parser.error(f"history missing columns: {missing_history}")
    required_dataset = {"as_of_date", "symbol"}
    missing_dataset = sorted(required_dataset.difference(dataset.columns))
    if missing_dataset:
        parser.error(f"dataset missing columns: {missing_dataset}")
    if "symbol" not in source_dataset.columns:
        parser.error("source dataset missing columns: ['symbol']")

    # Normalize merge keys without changing the values retained in the output.
    history["as_of_date"] = pd.to_datetime(
        history["as_of_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    dataset["as_of_date"] = pd.to_datetime(
        dataset["as_of_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    history["symbol"] = history["symbol"].astype("string").str.strip().str.upper()
    dataset["symbol"] = dataset["symbol"].astype("string").str.strip().str.upper()

    history = history.drop(columns=OUTCOME_COLUMNS, errors="ignore")
    label_columns = [column for column in OUTCOME_COLUMNS[:-1] if column in dataset.columns]
    labels = dataset[["as_of_date", "symbol", *label_columns]].copy()
    labels = labels.drop_duplicates(["as_of_date", "symbol"], keep="last")
    outcomes = history.merge(
        labels,
        on=["as_of_date", "symbol"],
        how="left",
        validate="many_to_one",
    )
    for column in OUTCOME_COLUMNS[:-1]:
        if column not in outcomes.columns:
            outcomes[column] = np.nan
        outcomes[column] = pd.to_numeric(outcomes[column], errors="coerce")
    missing_hit = outcomes["hit_5d"].isna() & outcomes["future_return_5d"].notna()
    outcomes.loc[missing_hit, "hit_5d"] = (
        outcomes.loc[missing_hit, "future_return_5d"].gt(0).astype(int)
    )
    outcomes["outcome_status"] = np.where(
        outcomes["future_return_5d"].notna(), "complete", "pending"
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "ml_shadow_outcomes.csv"
    output_json = output_dir / "ml_shadow_outcome_summary.json"
    quality_ledger_path = (
        Path(args.quality_ledger)
        if args.quality_ledger
        else output_dir / "ml_shadow_data_quality_ledger.csv"
    )
    quality_ledger = read_quality_ledger(quality_ledger_path)
    expected_symbols = {
        str(value).strip().upper()
        for value in source_dataset["symbol"].dropna()
        if str(value).strip()
    }
    confirmed_non_trading_by_date = _confirmed_non_trading_cache_evidence(
        Path(args.cache_dir),
        provider=args.provider,
        frequency=args.frequency,
        adjustment=args.adjustment,
        expected_symbols=expected_symbols,
    )
    outcomes = _apply_confirmed_non_trading_status(
        outcomes,
        confirmed_non_trading_by_date,
    )
    outcomes.to_csv(output_csv, index=False, encoding="utf-8-sig")
    summary = _summary(
        outcomes,
        args.history_file,
        args.dataset,
        dataset,
        quality_ledger,
        expected_symbols,
        confirmed_non_trading_by_date,
    )
    summary["quality_ledger"] = str(quality_ledger_path)
    atomic_write_json(output_json, summary)

    print("StockLens ML Shadow Outcome Tracker")
    print(f"total_signals: {summary['total_signals']}")
    print(f"evaluation_eligible_rows: {summary['evaluation_eligible_rows']}")
    print(f"evaluation_excluded_rows: {summary['evaluation_excluded_rows']}")
    for horizon in HORIZONS:
        print(f"completed_{horizon}d_count: {summary[f'completed_{horizon}d_count']}")
        print(f"pending_{horizon}d_count: {summary[f'pending_{horizon}d_count']}")
    print(f"top10_avg_return_5d: {summary['top10_avg_return_5d']}")
    print(f"top20_avg_return_5d: {summary['top20_avg_return_5d']}")
    print(f"top50_avg_return_5d: {summary['top50_avg_return_5d']}")
    print(f"output_csv: {output_csv}")
    print(f"output_json: {output_json}")


if __name__ == "__main__":
    main()
