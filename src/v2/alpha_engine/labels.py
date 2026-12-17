"""Theoretical cross-sectional labels. Execution frictions belong to the ledger."""
import numpy as np
import pandas as pd

HORIZONS = (5, 10)


def labels(p):
    entry = p.open.where(~p.suspended & p.open.gt(0)).shift(-1)
    out = {}
    for h in HORIZONS:
        exit_price = p.close.where(~p.suspended & p.close.gt(0)).shift(-h)
        raw = (exit_price / entry - 1).where(p.active)
        excess = raw.sub(raw.median(axis=1), axis=0)
        out[f"excess{h}"] = p.take(excess)
        out[f"rank{h}"] = p.take(excess.rank(axis=1, pct=True))
    y = pd.DataFrame(out, index=p.keys)
    y["target"] = .5 * (y.rank5 + y.rank10) - .5
    return y


def mature(index, calendar, boundary, horizon=max(HORIZONS)):
    """Boundary is the exclusive validation start position. Exit must precede it."""
    positions = calendar.get_indexer(index.get_level_values("date"))
    if np.any(positions < 0) or not 0 <= boundary <= len(calendar) or horizon < 1:
        raise ValueError("invalid maturity calendar")
    return positions + horizon < boundary


def folds(calendar):
    # 60 warm-up sessions, at least 35 train signals, 10 purged sessions.
    end = len(calendar) - max(HORIZONS)
    width = min(20, (end - 105) // 3)
    if width < 10:
        raise ValueError("DEV 至少需要 145 个基准交易日")
    for start in range(end - 3 * width, end, width):
        yield start, start + width

