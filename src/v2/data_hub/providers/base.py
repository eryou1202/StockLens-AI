"""Provider interfaces (daily batch, history backfill, realtime quote)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import pandas as pd

from .models import FetchResult, QuoteSnapshot


class DailyBatchProvider(ABC):
    """Fetch one trading day (or small date window) for a symbol universe."""

    name: str = "base"

    def set_universe(self, symbols: Sequence[str] | None) -> None:
        """Optional hook: tell the provider the symbol universe for the current
        call (so a ``fetch_daily(day, None)`` can still pull only the wanted
        stocks instead of a fixed small default pool). Default: no-op."""
        return None

    @abstractmethod
    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 15.0) -> FetchResult:
        raise NotImplementedError


class HistoryProvider(ABC):
    """Backfill / refresh full adjusted history for one symbol."""
    name: str = "base"

    @abstractmethod
    def fetch_history(self, symbol: str, start_date: str, end_date: str, *,
                      timeout: float = 20.0) -> FetchResult:
        raise NotImplementedError


class RealtimeQuoteProvider(ABC):
    """Intraday quote snapshot for a small candidate/holding universe."""
    name: str = "base"

    @abstractmethod
    def fetch_quotes(self, symbols: Sequence[str], *, timeout: float = 2.5) -> dict[str, QuoteSnapshot]:
        raise NotImplementedError
