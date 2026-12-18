"""Shared data contracts, symbols, and provider exceptions."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

import pandas as pd

INDICES: tuple[str, ...] = ("000300.SH", "000905.SH", "000001.SH")
INDEX_NAMES: dict[str, str] = {
    "000300.SH": "沪深300",
    "000905.SH": "中证500",
    "000001.SH": "上证指数",
}

NUMERIC_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "pre_close", "volume", "amount",
    "pct_chg", "turn", "pe_ttm", "pb_mrq", "adj_factor",
)
FLAG_COLUMNS: tuple[str, ...] = ("is_st", "is_suspended")
KEY_COLUMNS: tuple[str, ...] = ("date", "symbol")
SCHEMA_COLUMNS: tuple[str, ...] = (
    "date", "symbol", "open", "high", "low", "close", "pre_close",
    "volume", "amount", "pct_chg", "turn", "pe_ttm", "pb_mrq",
    "is_st", "is_suspended", "adj_factor",
)


class ProviderError(RuntimeError):
    """Base runtime provider failure."""


class ProviderTimeout(ProviderError, TimeoutError):
    """A provider call exceeded its request deadline."""


class ProviderUnavailable(ProviderError):
    """Provider is unreachable, malformed, or returned no usable rows."""


class MalformedPayload(ProviderError):
    """Provider payload failed contract parsing."""


class BlacklistCircuitOpen(ProviderError):
    """BaoStock blacklist/ban or repeated login failures opened the circuit."""


class ValidationError(ValueError):
    """Row-level or batch-level schema / semantic contract violation."""


class ExDividendDetected(ProviderError):
    """A snapshot's pre_close differs from the local prior close basis."""

    def __init__(self, symbol: str, date: str, local_close: float, pre_close: float,
                 deviation: float, threshold: float):
        self.symbol = symbol
        self.date = date
        self.local_close = float(local_close)
        self.pre_close = float(pre_close)
        self.deviation = float(deviation)
        self.threshold = float(threshold)
        super().__init__(
            f"ex_dividend_detected {symbol} {date}: local_close={local_close:.4f}, "
            f"pre_close={pre_close:.4f}, deviation={deviation:.4%} > {threshold:.4%}"
        )


@dataclass(frozen=True)
class FetchResult:
    """Normalized provider result with explicit source and traceability."""
    frame: pd.DataFrame
    source: str
    elapsed_ms: float = 0.0
    fallback_used: bool = False
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuoteSnapshot:
    """Structured intraday quote; NEVER persisted into historical parquet bars."""
    symbol: str
    name: str
    latest_price: float | None
    prev_close: float | None
    open: float | None
    high: float | None
    low: float | None
    pct_chg: float | None
    volume: float | None
    amount: float | None
    turnover_rate: float | None
    quote_time: str | None
    is_realtime: bool
    is_stale: bool
    source: str
    warning: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "latest_price": self.latest_price,
            "prev_close": self.prev_close,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "pct_chg": self.pct_chg,
            "volume": self.volume,
            "amount": self.amount,
            "turnover_rate": self.turnover_rate,
            "quote_time": self.quote_time,
            "is_realtime": self.is_realtime,
            "is_stale": self.is_stale,
            "source": self.source,
            "warning": self.warning,
        }


@dataclass
class SyncStats:
    requested: int = 0
    received: int = 0
    written: int = 0
    skipped_existing: int = 0
    ex_dividend_detected: list[str] = field(default_factory=list)
    ex_dividend_retried: list[str] = field(default_factory=list)
    ex_dividend_unresolved: list[str] = field(default_factory=list)
    ex_dividend_refresh: dict[str, Any] = field(default_factory=dict)
    suspended_written: int = 0
    index_rows: int = 0
    stock_rows: int = 0
    provider: str = ""
    elapsed_ms: float = 0.0
    fallback_used: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "received": self.received,
            "written": self.written,
            "skipped_existing": self.skipped_existing,
            "ex_dividend_detected": self.ex_dividend_detected,
            "ex_dividend_retried": self.ex_dividend_retried,
            "ex_dividend_unresolved": self.ex_dividend_unresolved,
            "ex_dividend_refresh": self.ex_dividend_refresh,
            "suspended_written": self.suspended_written,
            "index_rows": self.index_rows,
            "stock_rows": self.stock_rows,
            "provider": self.provider,
            "elapsed_ms": self.elapsed_ms,
            "fallback_used": self.fallback_used,
            "warnings": self.warnings,
        }


@dataclass(frozen=True)
class ConnectivityState:
    """Cached all-index availability status used by UI/risk, never by history store."""
    as_of: datetime
    quotes: Mapping[str, QuoteSnapshot]
