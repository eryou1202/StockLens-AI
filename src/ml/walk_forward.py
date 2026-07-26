from __future__ import annotations

import re

import pandas as pd


def target_horizon(target: str) -> int:
    match = re.search(r"_(\d+)d$", target)
    if not match:
        raise ValueError(f"target does not contain a trailing horizon: {target}")
    return int(match.group(1))


def normalized_trading_dates(values: pd.Series | pd.Index) -> pd.DatetimeIndex:
    dates = pd.to_datetime(values, errors="coerce")
    if isinstance(dates, pd.Series):
        dates = dates.dropna().dt.normalize().unique()
    else:
        dates = dates.dropna().normalize().unique()
    return pd.DatetimeIndex(dates).sort_values()


def label_maturity_dates(
    sample_dates: pd.Series,
    target: str,
    trading_dates: pd.Series | pd.Index | None = None,
) -> pd.Series:
    horizon = target_horizon(target)
    calendar = normalized_trading_dates(
        sample_dates if trading_dates is None else trading_dates
    )
    maturity_by_date = {
        calendar[index]: calendar[index + horizon]
        for index in range(max(0, len(calendar) - horizon))
    }
    normalized = pd.to_datetime(sample_dates, errors="coerce").dt.normalize()
    return normalized.map(maturity_by_date)


def mature_training_mask(
    sample_dates: pd.Series,
    target_values: pd.Series,
    target: str,
    label_maturity_cutoff: pd.Timestamp,
    *,
    max_sample_date: pd.Timestamp | None = None,
    trading_dates: pd.Series | pd.Index | None = None,
) -> pd.Series:
    dates = pd.to_datetime(sample_dates, errors="coerce").dt.normalize()
    cutoff = pd.Timestamp(label_maturity_cutoff).normalize()
    sample_cutoff = cutoff if max_sample_date is None else pd.Timestamp(max_sample_date).normalize()
    maturity = label_maturity_dates(dates, target, trading_dates)
    numeric_target = pd.to_numeric(target_values, errors="coerce")
    return (
        dates.notna()
        & dates.le(sample_cutoff)
        & maturity.notna()
        & maturity.le(cutoff)
        & numeric_target.notna()
    )
