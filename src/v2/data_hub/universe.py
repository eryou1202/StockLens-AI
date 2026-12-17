"""End-of-day membership. Today's Registry.status is never a historical signal."""
from datetime import date, timedelta

import pandas as pd

from .parquet_store import ROOT, Store, iso
from .symbol_registry import Registry


def can_trade(bar):
    """Execution guard for both buys and sells. Unknown status fails closed."""
    return (pd.notna(bar.is_suspended) and not bar.is_suspended
            and pd.notna(bar.close) and bar.close > 0)


def get_tradable_universe(as_of_date, min_list_days=60, min_avg_amount_20d=5e7,
                          exclude_st=True, exclude_delisted=True, exclude_bj=True,
                          *, root=ROOT, live=False):
    day = iso(as_of_date)
    registry = Registry(root)
    bars = Store(root).read(day, columns=["symbol", "date", "amount", "is_st",
                                           "is_suspended", "close"])
    if bars.empty:
        return []
    dates = sorted(bars.date.unique())[-20:]
    if len(dates) < 20 or dates[-1] != day:
        return []
    first = bars.groupby("symbol").date.min().to_dict()
    window = bars.loc[bars.date.isin(dates)].copy()
    window.loc[window.is_suspended.eq(True), "amount"] = 0.0
    amounts = window.groupby("symbol").amount.agg(["count", "mean"])
    liquid = set(amounts.index[(amounts["count"] == 20) & (amounts["mean"] >= min_avg_amount_20d)])
    oldest = (date.fromisoformat(day) - timedelta(days=min_list_days)).isoformat()
    result = []
    for bar in window.loc[window.date == day].itertuples():
        symbol = bar.symbol
        if symbol not in liquid or not can_trade(bar) or (exclude_bj and symbol.endswith(".BJ")):
            continue
        if exclude_st and (pd.isna(bar.is_st) or bar.is_st):
            continue
        row = registry.rows.get(symbol, {})
        if (row.get("list_date") or first[symbol]) > oldest:
            continue
        if exclude_delisted and row.get("delist_date") and row["delist_date"] <= day:
            continue
        if live and (not row or registry.skipped(symbol) or row["status"] == "suspended"
                     or (exclude_st and row["status"] == "st")):
            continue
        result.append(symbol)
    return sorted(result)
