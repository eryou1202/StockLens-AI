"""Cache-backed daily research-dataset refresh for ML Shadow operations.

The service deliberately writes a dated working dataset instead of mutating the
frozen research dataset.  It is small on purpose: cache validation and workflow
ordering belong to :mod:`src.ml.shadow_daily_ops`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from src.ml.ml_schema import (
    STANDARD_DRAWDOWN_HORIZONS,
    STANDARD_HIT_HORIZONS,
    STANDARD_RETURN_HORIZONS,
)
from src.ml.shadow_manifest import atomic_write_csv


LABEL_MATURITY_HORIZONS = (1, 3, 5, 10)
DATASET_KEY_COLUMNS = ("as_of_date", "symbol")
LABEL_VALUE_COLUMNS = (
    *(f"future_return_{horizon}d" for horizon in STANDARD_RETURN_HORIZONS),
    *(f"future_excess_return_{horizon}d" for horizon in STANDARD_HIT_HORIZONS),
    *(f"future_rank_pct_{horizon}d" for horizon in STANDARD_HIT_HORIZONS),
    *(f"future_top30_{horizon}d" for horizon in STANDARD_HIT_HORIZONS),
    *(f"future_bottom30_{horizon}d" for horizon in STANDARD_HIT_HORIZONS),
    *(f"hit_{horizon}d" for horizon in STANDARD_HIT_HORIZONS),
    *(
        f"future_max_drawdown_{horizon}d"
        for horizon in STANDARD_DRAWDOWN_HORIZONS
    ),
)
LABEL_METADATA_COLUMNS = ("label_status", "label_error")
LABEL_CONTRACT_COLUMNS = (*LABEL_VALUE_COLUMNS, *LABEL_METADATA_COLUMNS)
LABEL_NUMERIC_ABSOLUTE_TOLERANCE = 1e-12

if TYPE_CHECKING:
    from src.ml.ml_dataset_builder import MLDatasetBuilder


class DailyDatasetRefreshError(RuntimeError):
    """Raised when a cache-backed dated dataset cannot meet its contract."""


@dataclass(frozen=True)
class DailyDatasetRefreshConfig:
    target_date: str
    daily_dataset_dir: str | Path = "data/ml/daily_refresh"
    source_dataset: str | Path = (
        "data/ml/ml_research_dataset_liquid500_context_relative_daily_latest.csv"
    )
    # Daily Ops passes the same frozen source explicitly so the integration
    # boundary cannot accidentally validate a dated working Dataset against
    # itself. It must remain the fixed-universe source_dataset.
    immutable_feature_reference: str | Path | None = None
    cache_dir: str | Path = "data/ml/cache"
    expected_symbol_count: int = 500
    lookback_days: int = 120
    label_refresh_calendar_days: int = 60
    # Daily Ops supplies this from the validated canonical-cache common calendar.
    # Standalone callers may leave it unset, in which case this service validates
    # the same canonical-cache reader contract before rebuilding labels.
    maturity_calendar: tuple[str, ...] | None = None
    # Date-scoped evidence assembled only from validated canonical bars with
    # trade_status == "0". It changes label-completion denominators, never the
    # frozen liquid500 membership or any committed label value.
    confirmed_non_trading_by_date: Mapping[str, Iterable[str]] | None = None

    @property
    def output_path(self) -> Path:
        stamp = pd.Timestamp(self.target_date).strftime("%Y%m%d")
        return Path(self.daily_dataset_dir) / (
            "ml_research_dataset_liquid500_context_relative_daily_"
            f"{stamp}.csv"
        )


def read_dataset(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise DailyDatasetRefreshError(f"dataset not found: {source}")
    header = pd.read_csv(source, encoding="utf-8-sig", nrows=0)
    dtype = {"label_error": "string"} if "label_error" in header.columns else None
    return pd.read_csv(source, encoding="utf-8-sig", low_memory=False, dtype=dtype)


def label_columns_for_frame(
    frame: pd.DataFrame,
    *,
    include_metadata: bool = True,
) -> list[str]:
    """Return only schema-declared future/outcome columns in stable order."""

    contract = LABEL_CONTRACT_COLUMNS if include_metadata else LABEL_VALUE_COLUMNS
    return [column for column in contract if column in frame.columns]


def inspect_historical_feature_stability(
    frame: pd.DataFrame,
    authoritative_seed: pd.DataFrame,
) -> dict[str, Any]:
    """Compare historical signal-time fields against the immutable seed."""

    candidate = _normalized_dataset_frame(frame, label="daily dataset")
    seed = _normalized_dataset_frame(authoritative_seed, label="authoritative seed")
    _assert_unique_dataset_keys(candidate, label="daily dataset")
    _assert_unique_dataset_keys(seed, label="authoritative seed")
    non_label_columns = [
        column
        for column in seed.columns
        if column not in {*DATASET_KEY_COLUMNS, *LABEL_CONTRACT_COLUMNS}
    ]
    candidate_historical = candidate.loc[
        pd.to_datetime(candidate["as_of_date"], errors="raise").le(
            pd.to_datetime(seed["as_of_date"], errors="raise").max()
        )
    ].copy()
    seed_indexed = seed.set_index(list(DATASET_KEY_COLUMNS), drop=False)
    candidate_indexed = candidate_historical.set_index(
        list(DATASET_KEY_COLUMNS),
        drop=False,
    )
    seed_keys = seed_indexed.index
    candidate_keys = candidate_indexed.index
    common_keys = seed_keys.intersection(candidate_keys)
    missing_keys = seed_keys.difference(candidate_keys)
    extra_keys = candidate_keys.difference(seed_keys)
    mismatch_rows = set(missing_keys.tolist()) | set(extra_keys.tolist())
    mismatch_columns: list[str] = []
    for column in non_label_columns:
        if column not in candidate_indexed.columns:
            mismatch_columns.append(column)
            mismatch_rows.update(seed_keys.tolist())
            continue
        equal = _values_equal(
            seed_indexed.loc[common_keys, column],
            candidate_indexed.loc[common_keys, column],
        )
        if not bool(np.all(equal)):
            mismatch_columns.append(column)
            mismatch_rows.update(common_keys[~equal].tolist())
    return {
        "historical_feature_stability_checked": True,
        "historical_feature_stability_ready": not mismatch_rows,
        "historical_feature_mismatch_rows": int(len(mismatch_rows)),
        "historical_feature_mismatch_columns": sorted(set(mismatch_columns)),
        "historical_feature_missing_key_count": int(len(missing_keys)),
        "historical_feature_extra_key_count": int(len(extra_keys)),
        "historical_feature_checked_column_count": len(non_label_columns),
    }



def _effective_daily_universe_contract(
    date_text: str,
    expected_symbols: set[str] | None,
    expected_symbol_count: int,
    confirmed_non_trading_by_date: Mapping[str, Iterable[str]] | None = None,
) -> tuple[set[str] | None, int, frozenset[str]]:
    normalized_expected = (
        {
            str(value).strip().upper()
            for value in expected_symbols
        }
        if expected_symbols is not None
        else None
    )

    recorded = (
        confirmed_non_trading_by_date.get(date_text, ())
        if confirmed_non_trading_by_date is not None
        else ()
    )
    confirmed_non_trading = frozenset(
        str(value).strip().upper()
        for value in recorded
        if str(value).strip()
    )

    # Only apply the exception when the caller supplied the fixed universe
    # and every recorded non-trading symbol actually belongs to it.
    # Otherwise remain fail-closed.
    if (
        normalized_expected is None
        or not confirmed_non_trading.issubset(normalized_expected)
    ):
        return normalized_expected, expected_symbol_count, frozenset()

    effective_expected = normalized_expected.difference(
        confirmed_non_trading
    )
    effective_count = expected_symbol_count - len(
        confirmed_non_trading
    )

    return (
        effective_expected,
        effective_count,
        confirmed_non_trading,
    )


def confirmed_non_trading_by_date_from_cache_frames(
    frames_by_symbol: Mapping[str, pd.DataFrame],
    expected_symbols: Iterable[str],
) -> dict[str, list[str]]:
    """Extract fail-closed suspension evidence from normalized canonical bars.

    Only a validated canonical-cache row whose ``trade_status`` is exactly
    ``"0"`` can exclude that symbol for the given date. Missing bars, blank
    statuses, and all other values remain unknown missing data.
    """

    expected = {
        str(value).strip().upper()
        for value in expected_symbols
        if str(value).strip()
    }
    result: dict[str, set[str]] = {}
    for raw_symbol, frame in frames_by_symbol.items():
        symbol = str(raw_symbol).strip().upper()
        if symbol not in expected or frame is None or frame.empty:
            continue
        if not {"trade_date", "trade_status"}.issubset(frame.columns):
            continue
        dates = pd.to_datetime(frame["trade_date"], errors="coerce")
        suspended = frame["trade_status"].astype("string").str.strip().eq("0")
        for date_text in dates.loc[suspended].dropna().dt.strftime("%Y-%m-%d"):
            result.setdefault(str(date_text), set()).add(symbol)
    return {
        date_text: sorted(symbols)
        for date_text, symbols in sorted(result.items())
    }


def validate_daily_dataset(
    frame: pd.DataFrame,
    target_date: str,
    expected_symbols: set[str] | None = None,
    expected_symbol_count: int = 500,
    *,
    maturity_calendar: Iterable[str] | None = None,
    immutable_feature_reference: pd.DataFrame | None = None,
    confirmed_non_trading_by_date: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, Any]:
    required = {"as_of_date", "symbol"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise DailyDatasetRefreshError(f"dataset missing columns: {missing}")
    dates = pd.to_datetime(frame["as_of_date"], errors="coerce").dt.normalize()
    if dates.isna().any():
        raise DailyDatasetRefreshError("dataset contains invalid as_of_date values")
    normalized_target = pd.Timestamp(target_date).normalize()
    target_rows = frame.loc[dates.eq(normalized_target)].copy()
    all_duplicate_count = int(frame.duplicated(["as_of_date", "symbol"]).sum())
    target_duplicate_count = int(target_rows.duplicated(["as_of_date", "symbol"]).sum())
    target_symbols = {
        str(value).strip().upper() for value in target_rows["symbol"].dropna()
    }
    normalized_expected_symbols = (
        {
            str(value).strip().upper()
            for value in expected_symbols
            if str(value).strip()
        }
        if expected_symbols is not None
        else None
    )
    max_date = dates.max().date().isoformat() if not dates.empty else None
    (
        effective_expected_symbols,
        effective_expected_symbol_count,
        legitimate_non_trading_symbols,
    ) = _effective_daily_universe_contract(
        normalized_target.date().isoformat(),
        expected_symbols,
        expected_symbol_count,
        confirmed_non_trading_by_date,
    )

    target_unknown_missing_symbols = (
        sorted(effective_expected_symbols.difference(target_symbols))
        if effective_expected_symbols is not None
        else []
    )
    target_unexpected_symbols = (
        sorted(target_symbols.difference(normalized_expected_symbols))
        if normalized_expected_symbols is not None
        else []
    )
    target_universe_valid = (
        (
            not target_unknown_missing_symbols and not target_unexpected_symbols
        )
        if effective_expected_symbols is not None
        else (
            len(target_rows) == effective_expected_symbol_count
            and len(target_symbols) == effective_expected_symbol_count
        )
    )
    structural_valid = bool(
        max_date == normalized_target.date().isoformat()
        and all_duplicate_count == 0
        and target_duplicate_count == 0
        and target_universe_valid
    )
    status: dict[str, Any] = {
        "dataset_max_date": max_date,
        "target_row_count": int(len(target_rows)),
        "target_symbol_count": len(target_symbols),
        "expected_universe_count": expected_symbol_count,
        "original_expected_symbol_count": expected_symbol_count,
        "eligible_expected_symbol_count": effective_expected_symbol_count,
        "excluded_non_trading_count": len(legitimate_non_trading_symbols),
        "excluded_non_trading_symbols": sorted(legitimate_non_trading_symbols),
        "unknown_missing_symbol_count": len(target_unknown_missing_symbols),
        "unknown_missing_symbols": target_unknown_missing_symbols,
        "maturity_basis": "eligible_trading_universe",
        "expected_tradable_count": effective_expected_symbol_count,
        "legitimate_non_trading_count": len(
            legitimate_non_trading_symbols
        ),
        "legitimate_non_trading_symbols": sorted(
            legitimate_non_trading_symbols
        ),
        "duplicate_key_count": all_duplicate_count,
        "target_duplicate_key_count": target_duplicate_count,
        "structural_valid": structural_valid,
    }
    if immutable_feature_reference is None:
        status.update({
            "historical_feature_stability_checked": False,
            "historical_feature_stability_ready": None,
            "historical_feature_mismatch_rows": 0,
            "historical_feature_mismatch_columns": [],
        })
    else:
        status.update(
            inspect_historical_feature_stability(frame, immutable_feature_reference)
        )
    if maturity_calendar is None:
        # Historical callers can still perform the old structural check, but are
        # explicitly told that no label freshness conclusion was made.
        status.update({
            "label_maturity_checked": False,
            "label_maturity_ready": None,
            "valid": bool(
                structural_valid
                and status["historical_feature_stability_ready"] is not False
            ),
        })
        return status

    maturity = inspect_label_maturity(
        frame,
        target_date,
        maturity_calendar,
        expected_symbols=expected_symbols,
        expected_symbol_count=expected_symbol_count,
        confirmed_non_trading_by_date=confirmed_non_trading_by_date,
    )
    status.update(maturity)
    status["valid"] = bool(
        structural_valid
        and status["label_maturity_ready"]
        and status["recent_dataset_calendar_ready"]
        and status["historical_feature_stability_ready"] is not False
    )
    return status


def _normalized_calendar(values: Iterable[str]) -> list[pd.Timestamp]:
    parsed = pd.to_datetime(list(values), errors="coerce")
    if parsed.isna().any():
        raise DailyDatasetRefreshError("maturity calendar contains invalid trading dates")
    return sorted({value.normalize() for value in parsed})


def _expected_label_frontiers(
    calendar: list[pd.Timestamp],
    target: pd.Timestamp,
) -> tuple[dict[str, str | None], str | None]:
    if target not in calendar:
        return ({str(horizon): None for horizon in LABEL_MATURITY_HORIZONS}, "target_not_in_calendar")
    target_index = calendar.index(target)
    return (
        {
            str(horizon): (
                calendar[target_index - horizon].date().isoformat()
                if target_index >= horizon
                else None
            )
            for horizon in LABEL_MATURITY_HORIZONS
        },
        None,
    )


def inspect_label_support(
    maturity_calendar: Iterable[str],
    target_date: str,
) -> dict[str, Any]:
    """Check that a validated cache calendar can support the expected labels."""
    calendar = _normalized_calendar(maturity_calendar)
    target = pd.Timestamp(target_date).normalize()
    expected, error = _expected_label_frontiers(calendar, target)
    blockers: list[str] = []
    if error:
        blockers.append("cache_missing_required_future_sessions")
    return {
        "cache_calendar_date_count": len(calendar),
        "cache_calendar_max_date": calendar[-1].date().isoformat() if calendar else None,
        "expected_frontier_by_horizon": expected,
        "label_support_ready": not blockers,
        "label_support_blockers": blockers,
    }


def inspect_label_maturity(
    frame: pd.DataFrame,
    target_date: str,
    maturity_calendar: Iterable[str],
    *,
    expected_symbols: set[str] | None = None,
    expected_symbol_count: int = 500,
    confirmed_non_trading_by_date: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, Any]:
    """Inspect full-cross-section label maturity without manufacturing labels.

    The calendar is authoritative: a horizon is expected only when the target
    date has that many prior trading sessions. A date is mature only when every
    eligible fixed-universe row has a non-null label. A date-specific exclusion
    requires canonical-cache ``trade_status == "0"`` evidence for that exact
    symbol and date; an unexplained missing row remains blocking.
    """
    required = {"as_of_date", "symbol"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise DailyDatasetRefreshError(f"dataset missing columns: {missing}")
    calendar = _normalized_calendar(maturity_calendar)
    target = pd.Timestamp(target_date).normalize()
    expected_frontiers, calendar_error = _expected_label_frontiers(calendar, target)
    dates = _normalized_dates(frame, label="dataset")
    work = frame.copy()
    work["_maturity_date"] = dates.dt.strftime("%Y-%m-%d")
    work["_maturity_symbol"] = work["symbol"].astype("string").str.strip().str.upper()
    expected_set = (
        {str(value).strip().upper() for value in expected_symbols}
        if expected_symbols is not None
        else None
    )

    date_values = sorted(work["_maturity_date"].dropna().unique().tolist())
    status_by_horizon: dict[str, list[dict[str, Any]]] = {}
    actual_frontiers: dict[str, str | None] = {}
    expected_complete_counts: dict[str, int | None] = {}
    actual_complete_counts: dict[str, int | None] = {}
    pending_row_counts: dict[str, int] = {}
    partial_dates: dict[str, list[str]] = {}
    partial_row_counts: dict[str, dict[str, int]] = {}
    stale_horizons: list[str] = []

    def date_statuses(column: str) -> tuple[list[dict[str, Any]], int]:
        numeric = (
            pd.to_numeric(work[column], errors="coerce")
            if column in work.columns
            else pd.Series(pd.NA, index=work.index, dtype="Float64")
        )
        rows: list[dict[str, Any]] = []
        for date_text in date_values:
            group = work.loc[work["_maturity_date"].eq(date_text)]
            complete_count = int(numeric.loc[group.index].notna().sum())
            symbols = set(group["_maturity_symbol"].dropna())

            (
                effective_expected_set,
                effective_expected_count,
                legitimate_non_trading,
            ) = _effective_daily_universe_contract(
                date_text,
                expected_set,
                expected_symbol_count,
                confirmed_non_trading_by_date,
            )

            if effective_expected_set is None:
                completed_eligible_count = complete_count
                unknown_missing_symbols: list[str] = []
                unknown_missing_count = max(
                    0,
                    effective_expected_count - len(symbols),
                )
                universe_complete = (
                    len(group) == effective_expected_count
                    and len(symbols) == effective_expected_count
                )
            else:
                eligible_mask = group["_maturity_symbol"].isin(
                    effective_expected_set
                )
                completed_eligible_count = int(
                    numeric.loc[group.index]
                    .loc[eligible_mask]
                    .notna()
                    .sum()
                )
                unknown_missing_symbols = sorted(
                    effective_expected_set.difference(symbols)
                )
                unknown_missing_count = len(unknown_missing_symbols)
                unexpected_symbols = symbols.difference(expected_set or set())
                universe_complete = bool(
                    not unknown_missing_symbols and not unexpected_symbols
                )

            state = (
                "fully_complete"
                if (
                    universe_complete
                    and completed_eligible_count == effective_expected_count
                )
                else "partial"
                if completed_eligible_count
                else "pending"
            )
            rows.append({
                "as_of_date": date_text,
                "row_count": int(len(group)),
                "completed_label_count": completed_eligible_count,
                "pending_label_count": int(
                    max(0, effective_expected_count - completed_eligible_count)
                ),
                "original_expected_symbol_count": expected_symbol_count,
                "eligible_expected_symbol_count": effective_expected_count,
                "excluded_non_trading_count": len(legitimate_non_trading),
                "excluded_non_trading_symbols": sorted(legitimate_non_trading),
                "unknown_missing_symbol_count": unknown_missing_count,
                "unknown_missing_symbols": unknown_missing_symbols,
                "completed_eligible_label_count": completed_eligible_count,
                "maturity_basis": "eligible_trading_universe",
                "status": state,
            })
        return rows, int(sum(item["pending_label_count"] for item in rows))

    for horizon in LABEL_MATURITY_HORIZONS:
        key = str(horizon)
        statuses, pending = date_statuses(f"future_return_{horizon}d")
        by_date = {item["as_of_date"]: item for item in statuses}
        complete_dates = [
            item["as_of_date"] for item in statuses
            if item["status"] == "fully_complete"
        ]
        expected = expected_frontiers[key]
        at_frontier = by_date.get(expected) if expected else None
        status_by_horizon[key] = statuses
        actual_frontiers[key] = max(complete_dates) if complete_dates else None
        if expected:
            (
                _,
                expected_count_at_frontier,
                _,
            ) = _effective_daily_universe_contract(
                expected,
                expected_set,
                expected_symbol_count,
                confirmed_non_trading_by_date,
            )
            expected_complete_counts[key] = (
                expected_count_at_frontier
            )
        else:
            expected_complete_counts[key] = None
        actual_complete_counts[key] = (
            int(at_frontier["completed_label_count"]) if at_frontier else 0
        ) if expected else None
        pending_row_counts[key] = pending
        partial_dates[key] = [
            item["as_of_date"] for item in statuses if item["status"] == "partial"
        ]
        partial_row_counts[key] = {
            item["as_of_date"]: int(item["completed_label_count"])
            for item in statuses if item["status"] == "partial"
        }
        if expected and (at_frontier is None or at_frontier["status"] != "fully_complete"):
            stale_horizons.append(key)

    target_statuses, _ = date_statuses("future_top30_5d")
    target_by_date = {item["as_of_date"]: item for item in target_statuses}
    target_complete_dates = [
        item["as_of_date"] for item in target_statuses
        if item["status"] == "fully_complete"
    ]
    expected_5d = expected_frontiers["5"]
    target_at_frontier = target_by_date.get(expected_5d) if expected_5d else None
    target_ready = (
        expected_5d is None
        or (target_at_frontier is not None and target_at_frontier["status"] == "fully_complete")
    )
    if not target_ready and "5" not in stale_horizons:
        stale_horizons.append("5")

    relevant_frontiers = [
        pd.Timestamp(value) for value in expected_frontiers.values() if value
    ]
    recent_start = min(relevant_frontiers) if relevant_frontiers else target
    cache_recent_dates = {
        value.date().isoformat()
        for value in calendar if recent_start <= value <= target
    }
    dataset_recent_dates = {
        value for value in date_values
        if recent_start.date().isoformat() <= value <= target.date().isoformat()
    }
    missing_dataset_dates = sorted(cache_recent_dates.difference(dataset_recent_dates))
    unexpected_dataset_dates = sorted(dataset_recent_dates.difference(cache_recent_dates))

    return {
        "label_maturity_checked": True,
        "label_maturity_calendar_error": calendar_error,
        "expected_frontier_by_horizon": expected_frontiers,
        "actual_frontier_by_horizon": actual_frontiers,
        "expected_complete_row_count_at_frontier": expected_complete_counts,
        "actual_complete_row_count_at_frontier": actual_complete_counts,
        "pending_row_count_by_horizon": pending_row_counts,
        "partial_dates": partial_dates,
        "partial_row_counts": partial_row_counts,
        "date_status_by_horizon": status_by_horizon,
        "maturity_basis": "eligible_trading_universe",
        "confirmed_non_trading_by_date": {
            str(date_text): sorted(
                str(symbol).strip().upper()
                for symbol in symbols
                if str(symbol).strip()
            )
            for date_text, symbols in sorted(
                (confirmed_non_trading_by_date or {}).items()
            )
        },
        "future_top30_5d_actual_frontier": (
            max(target_complete_dates) if target_complete_dates else None
        ),
        "future_top30_5d_complete_count": (
            int(target_at_frontier["completed_label_count"])
            if target_at_frontier is not None else 0
        ),
        "future_top30_5d_ready": target_ready,
        "recent_dataset_calendar_start": recent_start.date().isoformat(),
        "recent_dataset_dates": sorted(dataset_recent_dates),
        "recent_cache_dates": sorted(cache_recent_dates),
        "missing_dataset_trading_dates": missing_dataset_dates,
        "unexpected_dataset_dates": unexpected_dataset_dates,
        "recent_dataset_calendar_ready": not missing_dataset_dates and not unexpected_dataset_dates,
        "stale_horizons": sorted(set(stale_horizons), key=int),
        "label_maturity_ready": bool(
            calendar_error is None and not stale_horizons and target_ready
        ),
    }


def _normalized_dates(frame: pd.DataFrame, *, label: str) -> pd.Series:
    dates = pd.to_datetime(frame["as_of_date"], errors="coerce").dt.normalize()
    if dates.isna().any():
        raise DailyDatasetRefreshError(f"{label} contains invalid as_of_date values")
    return dates


def _normalized_dataset_frame(frame: pd.DataFrame, *, label: str) -> pd.DataFrame:
    required = set(DATASET_KEY_COLUMNS)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise DailyDatasetRefreshError(f"{label} missing dataset key columns: {missing}")
    result = frame.copy()
    result["as_of_date"] = _normalized_dates(result, label=label).dt.strftime(
        "%Y-%m-%d"
    )
    result["symbol"] = result["symbol"].astype("string").str.strip().str.upper()
    if result["symbol"].isna().any() or result["symbol"].eq("").any():
        raise DailyDatasetRefreshError(f"{label} contains blank symbol values")
    return result


def _values_equal(left: pd.Series, right: pd.Series) -> np.ndarray:
    """Compare values without coercing nullable numeric inputs to text.

    The label merge accepts pandas nullable ``Int64``/``Float64`` columns.
    Missingness must be compared before the textual fallback: assigning an
    empty string to an ``Int64`` Series via ``fillna(\"\")`` is invalid.
    """

    left_numeric = pd.to_numeric(left, errors="coerce")
    right_numeric = pd.to_numeric(right, errors="coerce")
    left_missing = left.isna().to_numpy()
    right_missing = right.isna().to_numpy()
    both_missing = left_missing & right_missing
    one_missing = left_missing ^ right_missing
    numeric = (
        ~left_missing
        & ~right_missing
        & left_numeric.notna().to_numpy()
        & right_numeric.notna().to_numpy()
    )
    result = np.zeros(len(left), dtype=bool)
    result[both_missing] = True
    left_numeric_values = left_numeric.to_numpy(dtype=float, na_value=np.nan)
    right_numeric_values = right_numeric.to_numpy(dtype=float, na_value=np.nan)
    result[numeric] = np.isclose(
        left_numeric_values[numeric],
        right_numeric_values[numeric],
        rtol=0.0,
        atol=LABEL_NUMERIC_ABSOLUTE_TOLERANCE,
        equal_nan=True,
    )
    text = ~(both_missing | one_missing | numeric)
    if text.any():
        left_text = left.astype("string").to_numpy(dtype=object, na_value=None)
        right_text = right.astype("string").to_numpy(dtype=object, na_value=None)
        result[text] = left_text[text] == right_text[text]
    return result


def _normalize_pending_label_blanks(frame: pd.DataFrame) -> pd.DataFrame:
    """Treat blank schema label values as pending without changing input dtypes."""

    result = frame.copy()
    for column in LABEL_VALUE_COLUMNS:
        if column not in result.columns:
            continue
        values = result[column]
        blanks = values.astype("string").str.strip().eq("").fillna(False)
        if bool(blanks.any()):
            result.loc[blanks, column] = pd.NA
    return result


def _label_replacement_values(
    replacement: pd.Series,
    target_dtype: Any,
) -> np.ndarray:
    """Return label values that can be assigned without widening target dtype."""

    def values_for_target(values: pd.Series) -> np.ndarray:
        if pd.api.types.is_extension_array_dtype(target_dtype):
            return values.to_numpy(dtype=object, na_value=pd.NA)
        return values.to_numpy()

    if pd.api.types.is_integer_dtype(target_dtype):
        numeric = pd.to_numeric(replacement, errors="raise").astype(target_dtype)
        return values_for_target(numeric)
    if pd.api.types.is_float_dtype(target_dtype):
        numeric = pd.to_numeric(replacement, errors="raise").astype(target_dtype)
        return values_for_target(numeric)
    if pd.api.types.is_bool_dtype(target_dtype):
        typed = replacement.astype(target_dtype)
        return values_for_target(typed)
    return replacement.to_numpy(dtype=object, na_value=pd.NA)


def _assert_unique_dataset_keys(frame: pd.DataFrame, *, label: str) -> None:
    duplicate_count = int(frame.duplicated(list(DATASET_KEY_COLUMNS)).sum())
    if duplicate_count:
        raise DailyDatasetRefreshError(
            f"{label} contains duplicate as_of_date + symbol keys: {duplicate_count}"
        )


def combine_daily_dataset_segments(
    seed: pd.DataFrame,
    refreshed: pd.DataFrame,
    refresh_start: pd.Timestamp,
) -> pd.DataFrame:
    """Merge a rebuilt label tail without replacing historical signal-time data."""

    combined, _ = merge_daily_dataset_segments(seed, refreshed, refresh_start)
    return combined


def repair_historical_features(
    immutable_reference: pd.DataFrame,
    working: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Restore only historical signal-time fields without recomputing labels."""

    reference = _normalized_dataset_frame(
        immutable_reference,
        label="immutable feature reference",
    )
    working_copy = _normalized_dataset_frame(working, label="working dataset")
    _assert_unique_dataset_keys(reference, label="immutable feature reference")
    _assert_unique_dataset_keys(working_copy, label="working dataset")
    before = inspect_historical_feature_stability(working_copy, reference)
    columns = [
        *working_copy.columns,
        *(column for column in reference.columns if column not in working_copy.columns),
    ]
    result = working_copy.reindex(columns=columns).set_index(
        list(DATASET_KEY_COLUMNS),
        drop=False,
    )
    reference_indexed = reference.reindex(columns=columns).set_index(
        list(DATASET_KEY_COLUMNS),
        drop=False,
    )
    common_keys = result.index.intersection(reference_indexed.index)
    non_label_columns = [
        column
        for column in reference.columns
        if column not in {*DATASET_KEY_COLUMNS, *LABEL_CONTRACT_COLUMNS}
    ]
    for column in non_label_columns:
        result.loc[common_keys, column] = reference_indexed.loc[
            common_keys,
            column,
        ].to_numpy()
    repaired = result.reset_index(drop=True).sort_values(
        list(DATASET_KEY_COLUMNS),
        kind="stable",
    ).reset_index(drop=True)
    after = inspect_historical_feature_stability(repaired, reference)
    return repaired, {
        "historical_feature_repair_only": True,
        "historical_feature_repair_input_mismatch_rows": before[
            "historical_feature_mismatch_rows"
        ],
        "historical_feature_repair_columns": before[
            "historical_feature_mismatch_columns"
        ],
        "historical_feature_repair_output_mismatch_rows": after[
            "historical_feature_mismatch_rows"
        ],
        "historical_feature_repair_output_columns": after[
            "historical_feature_mismatch_columns"
        ],
    }


def merge_daily_dataset_segments(
    seed: pd.DataFrame,
    refreshed: pd.DataFrame,
    refresh_start: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep seed features authoritative and refresh only declared label columns.

    ``refresh_start`` remains part of the API for provenance, but key overlap is
    resolved by the immutable-feature/mutable-label contract rather than by
    replacing an entire date tail.
    """

    seed_copy = _normalize_pending_label_blanks(
        _normalized_dataset_frame(seed, label="seed dataset")
    )
    refreshed_copy = _normalize_pending_label_blanks(
        _normalized_dataset_frame(refreshed, label="refreshed dataset")
    )
    _assert_unique_dataset_keys(seed_copy, label="seed dataset")
    _assert_unique_dataset_keys(refreshed_copy, label="refreshed dataset")
    label_columns = [
        column
        for column in LABEL_CONTRACT_COLUMNS
        if column in seed_copy.columns or column in refreshed_copy.columns
    ]
    candidate_audit = candidate_label_recompute_audit(
        seed_copy,
        refreshed_copy,
        label_columns,
    )

    columns = [
        *seed_copy.columns,
        *(column for column in refreshed_copy.columns if column not in seed_copy.columns),
    ]
    result = seed_copy.reindex(columns=columns).set_index(
        list(DATASET_KEY_COLUMNS),
        drop=False,
    )
    refreshed_indexed = refreshed_copy.reindex(columns=columns).set_index(
        list(DATASET_KEY_COLUMNS),
        drop=False,
    )
    shared_keys = result.index.intersection(refreshed_indexed.index)
    newly_matured_by_key = np.zeros(len(shared_keys), dtype=bool)
    for column in (
        value for value in label_columns if value in LABEL_VALUE_COLUMNS
    ):
        if column in refreshed_indexed.columns:
            old = result.loc[shared_keys, column]
            replacement = refreshed_indexed.loc[
                shared_keys,
                column,
            ]
            update = old.isna().to_numpy() & replacement.notna().to_numpy()
            newly_matured_by_key |= update
            if update.any():
                update_keys = shared_keys[update]
                values = _label_replacement_values(
                    refreshed_indexed.loc[update_keys, column],
                    result[column].dtype,
                )
                result.loc[update_keys, column] = values
    # Metadata follows a real pending->mature update, but candidates may never
    # rewrite metadata for already committed mature values.  A narrow metadata-
    # only frame is still useful for schema handling tests and callers that
    # independently carry label_error; it has no mature label value to protect.
    metadata_update_mask = newly_matured_by_key
    if not any(column in LABEL_VALUE_COLUMNS for column in label_columns):
        metadata_update_mask = np.ones(len(shared_keys), dtype=bool)
    if metadata_update_mask.any():
        update_keys = shared_keys[metadata_update_mask]
        for column in (
            value for value in label_columns if value in LABEL_METADATA_COLUMNS
        ):
            if column not in refreshed_indexed.columns:
                continue
            replacement = refreshed_indexed.loc[update_keys, column]
            if isinstance(result[column].dtype, pd.StringDtype):
                values = replacement.astype("string").to_numpy(
                    dtype=object,
                    na_value=pd.NA,
                )
            else:
                values = replacement.to_numpy()
            result.loc[update_keys, column] = values
    new_keys = refreshed_indexed.index.difference(result.index)
    if not new_keys.empty:
        result = pd.concat([result, refreshed_indexed.loc[new_keys]], axis=0)
    result = result.reset_index(drop=True)
    _assert_unique_dataset_keys(result, label="combined daily dataset")
    committed_audit = label_transition_audit(seed_copy, result, label_columns)
    if not committed_audit["label_transition_ready"]:
        raise DailyDatasetRefreshError(
            "committed label transition contract failed: "
            + ", ".join(committed_audit["hard_blocking_reasons"])
        )
    audit = {
        **candidate_audit,
        "candidate_label_recompute_audit": candidate_audit,
        "committed_label_transition_audit": committed_audit,
    }
    audit["refresh_start"] = (
        None if refresh_start is None else pd.Timestamp(refresh_start).date().isoformat()
    )
    audit["new_fresh_row_count"] = int(len(new_keys))
    return (
        result.sort_values(list(DATASET_KEY_COLUMNS), kind="stable").reset_index(
            drop=True
        ),
        audit,
    )


def label_transition_audit(
    seed: pd.DataFrame,
    refreshed: pd.DataFrame,
    label_columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Validate that mature label values never change or regress to pending."""

    seed_copy = _normalize_pending_label_blanks(
        _normalized_dataset_frame(seed, label="seed dataset")
    )
    refreshed_copy = _normalize_pending_label_blanks(
        _normalized_dataset_frame(refreshed, label="refreshed dataset")
    )
    _assert_unique_dataset_keys(seed_copy, label="seed dataset")
    _assert_unique_dataset_keys(refreshed_copy, label="refreshed dataset")
    columns = list(label_columns or label_columns_for_frame(
        pd.concat([seed_copy, refreshed_copy], ignore_index=True, sort=False)
    ))
    value_columns = [column for column in columns if column in LABEL_VALUE_COLUMNS]
    seed_indexed = seed_copy.set_index(list(DATASET_KEY_COLUMNS), drop=False)
    refreshed_indexed = refreshed_copy.set_index(list(DATASET_KEY_COLUMNS), drop=False)
    shared_keys = seed_indexed.index.intersection(refreshed_indexed.index)
    newly_matured = np.zeros(len(shared_keys), dtype=bool)
    unchanged_mature = np.zeros(len(shared_keys), dtype=bool)
    mature_changed = np.zeros(len(shared_keys), dtype=bool)
    regressed_pending = np.zeros(len(shared_keys), dtype=bool)
    changed_columns: list[str] = []
    regressed_columns: list[str] = []
    changed_column_counts: dict[str, int] = {}
    regressed_column_counts: dict[str, int] = {}
    drift_dates: list[str] = []
    changed_dates: list[str] = []
    regressed_dates: list[str] = []
    numeric_differences: list[float] = []
    for column in value_columns:
        old = (
            seed_indexed.loc[shared_keys, column]
            if column in seed_indexed.columns
            else pd.Series(pd.NA, index=shared_keys)
        )
        new = (
            refreshed_indexed.loc[shared_keys, column]
            if column in refreshed_indexed.columns
            else pd.Series(pd.NA, index=shared_keys)
        )
        old_mature = old.notna().to_numpy()
        new_mature = new.notna().to_numpy()
        equal = _values_equal(old, new)
        current_newly_matured = ~old_mature & new_mature
        current_unchanged = old_mature & new_mature & equal
        current_changed = old_mature & new_mature & ~equal
        current_regressed = old_mature & ~new_mature
        newly_matured |= current_newly_matured
        unchanged_mature |= current_unchanged
        mature_changed |= current_changed
        regressed_pending |= current_regressed
        if current_changed.any():
            changed_columns.append(column)
            changed_column_counts[column] = int(current_changed.sum())
            changed_dates.extend(
                str(value)
                for value in shared_keys.get_level_values("as_of_date")[
                    current_changed
                ]
            )
        if current_regressed.any():
            regressed_columns.append(column)
            regressed_column_counts[column] = int(current_regressed.sum())
            regressed_dates.extend(
                str(value)
                for value in shared_keys.get_level_values("as_of_date")[
                    current_regressed
                ]
            )
        drift_mask = current_changed | current_regressed
        if drift_mask.any():
            drift_dates.extend(
                str(value)
                for value in shared_keys.get_level_values("as_of_date")[drift_mask]
            )
        if current_changed.any():
            old_numeric = pd.to_numeric(old, errors="coerce").to_numpy(
                dtype=float,
                na_value=np.nan,
            )
            new_numeric = pd.to_numeric(new, errors="coerce").to_numpy(
                dtype=float,
                na_value=np.nan,
            )
            numeric_changed = current_changed & np.isfinite(old_numeric) & np.isfinite(
                new_numeric
            )
            numeric_differences.extend(
                np.abs(old_numeric[numeric_changed] - new_numeric[numeric_changed]).tolist()
            )
    reasons: list[str] = []
    if mature_changed.any():
        reasons.append("mature_value_changed_rows")
    if regressed_pending.any():
        reasons.append("regressed_to_pending_rows")
    return {
        "label_contract_columns": columns,
        "label_value_columns": value_columns,
        "overlap_row_count": int(len(shared_keys)),
        "newly_matured_rows": int(newly_matured.sum()),
        "unchanged_mature_rows": int(unchanged_mature.sum()),
        "mature_value_changed_rows": int(mature_changed.sum()),
        "regressed_to_pending_rows": int(regressed_pending.sum()),
        "mature_value_changed_columns": sorted(set(changed_columns)),
        "regressed_to_pending_columns": sorted(set(regressed_columns)),
        "mature_value_changed_column_counts": dict(sorted(changed_column_counts.items())),
        "regressed_to_pending_column_counts": dict(
            sorted(regressed_column_counts.items())
        ),
        "mature_label_drift_first_date": min(drift_dates) if drift_dates else None,
        "mature_label_drift_last_date": max(drift_dates) if drift_dates else None,
        "mature_value_changed_first_date": (
            min(changed_dates) if changed_dates else None
        ),
        "mature_value_changed_last_date": (
            max(changed_dates) if changed_dates else None
        ),
        "regressed_to_pending_first_date": (
            min(regressed_dates) if regressed_dates else None
        ),
        "regressed_to_pending_last_date": (
            max(regressed_dates) if regressed_dates else None
        ),
        "mature_value_changed_max_abs_diff": (
            float(max(numeric_differences)) if numeric_differences else None
        ),
        "mature_value_changed_median_abs_diff": (
            float(np.median(numeric_differences)) if numeric_differences else None
        ),
        "label_transition_ready": not reasons,
        "hard_blocking_reasons": reasons,
    }


def candidate_label_recompute_audit(
    seed: pd.DataFrame,
    refreshed: pd.DataFrame,
    label_columns: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Record recomputation drift without granting it overwrite authority."""

    audit = label_transition_audit(seed, refreshed, label_columns)
    drift_detected = bool(
        audit["mature_value_changed_rows"]
        or audit["regressed_to_pending_rows"]
    )
    return {
        **audit,
        "candidate_label_source_drift_detected": drift_detected,
        "candidate_mature_disagreement_rows": audit[
            "mature_value_changed_rows"
        ],
        "candidate_mature_disagreement_columns": audit[
            "mature_value_changed_columns"
        ],
        "candidate_mature_disagreement_column_counts": audit[
            "mature_value_changed_column_counts"
        ],
        "candidate_mature_disagreement_first_date": audit[
            "mature_value_changed_first_date"
        ],
        "candidate_mature_disagreement_last_date": audit[
            "mature_value_changed_last_date"
        ],
        "candidate_mature_disagreement_max_abs_diff": audit[
            "mature_value_changed_max_abs_diff"
        ],
        "candidate_mature_disagreement_median_abs_diff": audit[
            "mature_value_changed_median_abs_diff"
        ],
        "candidate_regressed_to_pending_rows": audit[
            "regressed_to_pending_rows"
        ],
        "candidate_regressed_columns": audit["regressed_to_pending_columns"],
        "candidate_regressed_column_counts": audit[
            "regressed_to_pending_column_counts"
        ],
        "candidate_regressed_to_pending_first_date": audit[
            "regressed_to_pending_first_date"
        ],
        "candidate_regressed_to_pending_last_date": audit[
            "regressed_to_pending_last_date"
        ],
        "candidate_recompute_first_date": audit["mature_label_drift_first_date"],
        "candidate_recompute_last_date": audit["mature_label_drift_last_date"],
        "candidate_recompute_per_column_counts": {
            "mature_disagreement": audit["mature_value_changed_column_counts"],
            "regressed_to_pending": audit["regressed_to_pending_column_counts"],
        },
        "warnings": (
            ["mature_label_recompute_disagreement"] if drift_detected else []
        ),
    }


class DailyDatasetRefreshService:
    """Extend a verified seed with cache-backed daily samples through one date."""

    def __init__(
        self,
        config: DailyDatasetRefreshConfig,
        *,
        builder_factory: Callable[..., Any] | None = None,
        settings_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.config = config
        self._builder_factory = builder_factory
        self._settings_loader = settings_loader

    def run(self) -> dict[str, Any]:
        output = self.config.output_path
        # The frozen source, never a prior dated refresh, defines the fixed
        # liquid500 membership for every seed and every new target row.
        source_path = Path(self.config.source_dataset)
        immutable_reference_path = Path(
            self.config.immutable_feature_reference or source_path
        )
        if immutable_reference_path.resolve() != source_path.resolve():
            raise DailyDatasetRefreshError(
                "immutable_feature_reference must be the frozen source_dataset"
            )
        frozen_source = read_dataset(immutable_reference_path)
        frozen_symbols = {
            str(value).strip().upper() for value in frozen_source["symbol"].dropna()
        }
        if len(frozen_symbols) != self.config.expected_symbol_count:
            raise DailyDatasetRefreshError(
                "frozen source dataset does not contain the expected fixed universe: "
                f"{len(frozen_symbols)} != {self.config.expected_symbol_count}"
            )
        source = self._select_seed(output, frozen_symbols)
        seed = read_dataset(source)
        seed_symbols = {
            str(value).strip().upper() for value in seed["symbol"].dropna()
        }
        if seed_symbols != frozen_symbols:
            raise DailyDatasetRefreshError(
                "seed dataset universe differs from the frozen source universe"
            )
        expected_symbols = frozen_symbols

        support = (
            inspect_label_support(self.config.maturity_calendar, self.config.target_date)
            if self.config.maturity_calendar is not None else None
        )
        if support is not None and not support["label_support_ready"]:
            raise DailyDatasetRefreshError(
                "label_cache_support_incomplete: "
                + ", ".join(support["label_support_blockers"])
            )

        existing_output_status: str | None = None
        if output.exists():
            existing = read_dataset(output)
            status = validate_daily_dataset(
                existing,
                self.config.target_date,
                expected_symbols,
                self.config.expected_symbol_count,
                maturity_calendar=self.config.maturity_calendar,
                immutable_feature_reference=frozen_source,
                confirmed_non_trading_by_date=(
                    self.config.confirmed_non_trading_by_date
                ),
            )
            if status["valid"]:
                return {
                    "status": "already_valid",
                    "output_path": str(output),
                    "seed_path": str(source),
                    **status,
                }
            if status["historical_feature_stability_ready"] is False:
                existing_output_status = "historical_feature_drift"
            elif status["structural_valid"] and not status["label_maturity_ready"]:
                existing_output_status = "stale_labels"
            feature_repair_only = bool(
                status["structural_valid"]
                and status["label_maturity_ready"]
                and status["recent_dataset_calendar_ready"]
                and (support is None or support["label_support_ready"])
                and status["historical_feature_stability_ready"] is False
            )
            if feature_repair_only:
                repaired, repair_audit = repair_historical_features(
                    frozen_source,
                    existing,
                )
                committed_audit = label_transition_audit(existing, repaired)
                if not committed_audit["label_transition_ready"]:
                    raise DailyDatasetRefreshError(
                        "feature-only repair changed committed labels: "
                        + ", ".join(committed_audit["hard_blocking_reasons"])
                    )
                status = validate_daily_dataset(
                    repaired,
                    self.config.target_date,
                    expected_symbols,
                    self.config.expected_symbol_count,
                    maturity_calendar=self.config.maturity_calendar,
                    immutable_feature_reference=frozen_source,
                    confirmed_non_trading_by_date=(
                        self.config.confirmed_non_trading_by_date
                    ),
                )
                if not status["valid"]:
                    raise DailyDatasetRefreshError(
                        "feature-only repair did not satisfy the target contract: "
                        f"{status}"
                    )
                atomic_write_csv(output, repaired)
                return {
                    "status": "feature_repair_only",
                    "output_path": str(output),
                    "seed_path": str(source),
                    "immutable_feature_reference_path": str(
                        immutable_reference_path
                    ),
                    "existing_output_status": existing_output_status,
                    "feature_repair_audit": repair_audit,
                    "candidate_label_recompute_audit": {
                        "candidate_label_source_drift_detected": False,
                        "warnings": [],
                    },
                    "committed_label_transition_audit": committed_audit,
                    "label_update_policy": "pending_only_first_maturity",
                    "mature_label_policy": "immutable_after_first_commit",
                    "candidate_recompute_policy": "audit_only_no_overwrite",
                    "label_columns": label_columns_for_frame(repaired),
                    **status,
                }

        # A dated seed can already contain a previous bounded-tail rebuild.  Its
        # matured labels remain useful, but all historical signal-time columns
        # are restored from the frozen source before another tail is rebuilt.
        repaired_seed, seed_transition_audit = merge_daily_dataset_segments(
            frozen_source,
            seed,
        )
        seed_dates = _normalized_dates(repaired_seed, label="repaired seed dataset")
        target = pd.Timestamp(self.config.target_date).normalize()
        seed_max = seed_dates.max()
        if seed_max > target:
            raise DailyDatasetRefreshError(
                f"seed dataset is newer than target: {seed_max.date()} > {target.date()}"
            )

        from src.ml.ml_dataset_store import MLDatasetStore
        from src.ml.ml_schema import MLDatasetRequest

        # Rebuild a bounded tail so labels that matured since the previous daily
        # file are refreshed rather than remaining permanently pending.
        refresh_start = max(
            seed_dates.min().normalize(),
            target - timedelta(days=self.config.label_refresh_calendar_days),
        )
        request = MLDatasetRequest(
            start_date=refresh_start.to_pydatetime(),
            end_date=target.to_pydatetime(),
            symbols=sorted(expected_symbols),
            sample_interval_days=1,
            lookback_days=self.config.lookback_days,
            horizons=[1, 2, 3, 5, 10, 20],
            include_context_features=True,
            output_path=str(output),
        )
        # Explicitly retain the existing MLDatasetBuilder API with use_cache=True.
        builder_factory = self._builder_factory
        if builder_factory is None:
            from src.ml.ml_dataset_builder import MLDatasetBuilder
            builder_factory = MLDatasetBuilder
        settings_loader = self._settings_loader
        if settings_loader is None:
            from src.config.settings import load_settings
            settings_loader = load_settings
        builder = builder_factory(
            settings_loader(),
            use_cache=True,
            cache_dir=str(self.config.cache_dir),
        )
        samples = builder.build(request)
        refreshed = MLDatasetStore().to_frame(samples)
        refreshed_symbols = {
            str(value).strip().upper() for value in refreshed["symbol"].dropna()
        }
        unexpected_symbols = sorted(refreshed_symbols.difference(frozen_symbols))
        if unexpected_symbols:
            raise DailyDatasetRefreshError(
                "refreshed dataset contains symbols outside the frozen universe: "
                f"{unexpected_symbols[:5]}"
            )

        combined, bounded_transition_audit = merge_daily_dataset_segments(
            repaired_seed,
            refreshed,
            refresh_start,
        )
        transition_audit = bounded_transition_audit[
            "committed_label_transition_audit"
        ]
        if not transition_audit["label_transition_ready"]:
            raise DailyDatasetRefreshError(
                "final committed label transition contract failed: "
                + ", ".join(transition_audit["hard_blocking_reasons"])
            )

        status = validate_daily_dataset(
            combined,
            self.config.target_date,
            expected_symbols,
            self.config.expected_symbol_count,
            maturity_calendar=self.config.maturity_calendar,
            immutable_feature_reference=frozen_source,
            confirmed_non_trading_by_date=(
                self.config.confirmed_non_trading_by_date
            ),
        )
        if not status["valid"]:
            raise DailyDatasetRefreshError(
                "cache-backed daily dataset did not satisfy the target contract: "
                f"{status}"
            )
        atomic_write_csv(output, combined)
        return {
            "status": "built",
            "output_path": str(output),
            "seed_path": str(source),
            "immutable_feature_reference_path": str(immutable_reference_path),
            "existing_output_status": existing_output_status,
            "label_transition_audit": transition_audit,
            "candidate_label_recompute_audit": bounded_transition_audit[
                "candidate_label_recompute_audit"
            ],
            "committed_label_transition_audit": transition_audit,
            "seed_label_transition_audit": seed_transition_audit,
            "bounded_label_transition_audit": bounded_transition_audit,
            "label_update_policy": "pending_only_first_maturity",
            "mature_label_policy": "immutable_after_first_commit",
            "candidate_recompute_policy": "audit_only_no_overwrite",
            "label_columns": label_columns_for_frame(combined),
            **status,
        }

    def _select_seed(self, output: Path, frozen_symbols: set[str]) -> Path:
        directory = Path(self.config.daily_dataset_dir)
        candidates = sorted(
            path for path in directory.glob("ml_research_dataset_liquid500_context_relative_daily_*.csv")
            if path != output
        ) if directory.exists() else []
        target = pd.Timestamp(self.config.target_date).normalize()
        dated: list[tuple[pd.Timestamp, Path]] = []
        for path in candidates:
            suffix = path.stem.rsplit("_", 1)[-1]
            parsed = pd.to_datetime(suffix, format="%Y%m%d", errors="coerce")
            if not pd.isna(parsed) and parsed.normalize() <= target:
                dated.append((parsed.normalize(), path))
        for date, path in sorted(dated, key=lambda item: item[0], reverse=True):
            try:
                candidate = read_dataset(path)
                candidate_symbols = {
                    str(value).strip().upper() for value in candidate["symbol"].dropna()
                }
                if candidate_symbols != frozen_symbols:
                    continue
                status = validate_daily_dataset(
                    candidate,
                    date.date().isoformat(),
                    frozen_symbols,
                    self.config.expected_symbol_count,
                    confirmed_non_trading_by_date=(
                        self.config.confirmed_non_trading_by_date
                    ),
                )
            except Exception:
                continue
            if status["valid"]:
                return path
        return Path(self.config.source_dataset)
