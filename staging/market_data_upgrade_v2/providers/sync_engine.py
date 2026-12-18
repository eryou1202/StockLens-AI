"""Fast daily provider with failover chain, ex-dividend interception and
isolated (staging) storage. Contains no production writes.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

try:  # optional dependency; absent in offline test env
    from ..models import FetchResult, QuoteSnapshot, SyncStats
    from ..normalizer import (
        normalize_daily_frame, merge_and_detect_ex_dividend, is_index_symbol,
    )
    from .base import DailyBatchProvider, HistoryProvider
    from .daily_fast import (
        AKShareEastMoneyDailyProvider, SinaQuoteBulkDailyProvider,
        TencentQuoteBulkDailyProvider, TencentSinaBulkDailyProvider,
        TushareProDailyProvider, DEFAULT_REALTIME_POOL,
    )
    from .baostock_safe import BaoStockHistoryProvider
    from .realtime import TencentQuoteProvider
    PACKAGE_MODE = "package"
except ImportError:  # direct script import via sys.path of staging dir
    from providers.models import FetchResult, QuoteSnapshot, SyncStats
    from providers.normalizer import (
        normalize_daily_frame, merge_and_detect_ex_dividend, is_index_symbol,
    )
    from providers.base import DailyBatchProvider, HistoryProvider
    from providers.daily_fast import (
        AKShareEastMoneyDailyProvider, SinaQuoteBulkDailyProvider,
        TencentQuoteBulkDailyProvider, TencentSinaBulkDailyProvider,
        TushareProDailyProvider, DEFAULT_REALTIME_POOL,
    )
    from providers.baostock_safe import BaoStockHistoryProvider
    from providers.realtime import TencentQuoteProvider
    PACKAGE_MODE = "direct"

INDICES = ("000300.SH", "000905.SH", "000001.SH")

_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "pre_close",
            "volume", "amount", "pct_chg", "turn", "pe_ttm", "pb_mrq",
            "is_st", "is_suspended", "adj_factor"]


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in _COLUMNS})


class TencentSinaBatchDailyBackup(DailyBatchProvider):
    """Backup daily batch provider: Tencent primary -> Sina fallback.

    Reads only symbol quote snapshots that carry trade_date; never fabricates
    valuation fields (left NaN).
    """
    name = "tencent_sina_daily_backup"

    def __init__(self, tencent: TencentQuoteProvider | None = None,
                 sina=None,
                 kline_provider: "TencentSinaBulkDailyProvider | None" = None):
        self.tencent = tencent or TencentQuoteProvider()
        self.sina = sina
        self.kline_provider = kline_provider or TencentSinaBulkDailyProvider()
        if self.sina is None:
            try:
                from .realtime import SinaQuoteProvider
                self.sina = SinaQuoteProvider()
            except Exception:
                self.sina = None

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 3.0) -> FetchResult:
        from .normalizer import normalize_symbol, normalize_date
        day = normalize_date(trade_date)
        syms = [normalize_symbol(s) for s in (symbols or [])]
        if not syms:
            syms = list(DEFAULT_REALTIME_POOL)
        rows = []
        used = self.tencent.name
        quotes: dict[str, QuoteSnapshot] = {}
        try:
            quotes = self.tencent.fetch_raw(syms, timeout=timeout)
        except Exception:
            quotes = {}
        if not quotes and self.sina is not None:
            try:
                quotes = self.sina.fetch_quotes(syms, timeout=timeout)
                used = self.sina.name
            except Exception:
                quotes = {}
        for sym in syms:
            q = quotes.get(sym)
            if q is None or not q.quote_time or not q.quote_time.startswith(day):
                continue
            if q.latest_price is None or q.latest_price <= 0:
                continue
            rows.append({
                "date": day, "symbol": sym, "open": q.open, "high": q.high,
                "low": q.low, "close": q.latest_price, "pre_close": q.prev_close,
                "volume": q.volume, "amount": q.amount, "pct_chg": q.pct_chg,
                "turn": q.turnover_rate, "pe_ttm": float("nan"), "pb_mrq": float("nan"),
                "is_st": None, "is_suspended": False, "adj_factor": 1.0,
            })
        frame = normalize_daily_frame(rows, source=used, strict=False) if rows else _empty_frame()
        return FetchResult(frame=frame, source=used)


class DailyFastChainProvider(DailyBatchProvider):
    """Ordered provider chain.

    Default free chain (no token):
      1. ``TencentQuoteBulkDailyProvider`` -- batch qt.gtimg.cn snapshot
         (50 stocks/request, bounded concurrency+throttle; all 16 columns,
         percentage-point pct_chg/turn, real is_st/is_suspended).
      2. ``SinaQuoteBulkDailyProvider`` -- batch hq.sinajs.cn snapshot backup.
      3. ``TencentSinaBulkDailyProvider`` -- per-symbol qfq K-line fallback.
      4. ``AKShareEastMoneyDailyProvider`` -- EastMoney spot last resort.
    If ``TUSHARE_TOKEN`` is set, ``TushareProDailyProvider`` is pinned first.
    """
    name = "daily_chain"

    def __init__(self, providers: Sequence[DailyBatchProvider] | None = None,
                 *, enable_tushare: bool | None = None):
        if providers is None:
            chain: list[DailyBatchProvider] = []
            tok = os.environ.get("TUSHARE_TOKEN", "").strip()
            if (enable_tushare or tok) and tok:
                chain.append(TushareProDailyProvider(tok))
            chain.append(TencentQuoteBulkDailyProvider())
            chain.append(SinaQuoteBulkDailyProvider())
            chain.append(TencentSinaBulkDailyProvider())
            chain.append(AKShareEastMoneyDailyProvider())
            providers = chain
        self.providers = list(providers)
        self.last_errors: list[str] = []
        self._universe: Sequence[str] | None = None

    def set_universe(self, symbols: Sequence[str] | None) -> None:
        self._universe = list(symbols) if symbols is not None else None
        for p in self.providers:
            setter = getattr(p, "set_universe", None)
            if callable(setter):
                setter(self._universe)

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 15.0) -> FetchResult:
        self.last_errors = []
        effective = list(symbols) if symbols is not None else self._universe
        if effective is not None:
            self.set_universe(effective)
        t0 = time.monotonic()
        for prov in self.providers:
            try:
                res = prov.fetch_daily(trade_date, effective, timeout=timeout)
                if res is not None and res.frame is not None and not res.frame.empty:
                    fallback = bool(self.last_errors)
                    return FetchResult(
                        frame=res.frame, source=f"{prov.name}",
                        elapsed_ms=(time.monotonic() - t0) * 1000.0,
                        fallback_used=fallback,
                        warnings=tuple(self.last_errors),
                        metadata={**res.metadata, "chain": [p.name for p in self.providers]},
                    )
                self.last_errors.append(f"{prov.name}: empty")
            except Exception as exc:
                self.last_errors.append(f"{prov.name}: {type(exc).__name__}: {exc}")
        return FetchResult(frame=_empty_frame(), source="none",
                           elapsed_ms=(time.monotonic() - t0) * 1000.0,
                           fallback_used=True, warnings=tuple(self.last_errors))


class _MemoryLocalStore:
    """Minimal local store for isolated writes (never touches data/v2)."""

    def __init__(self):
        self._lock = threading.RLock()
        self.data: pd.DataFrame = _empty_frame()

    def read(self, end_date: str | None = None, start_date: str | None = None) -> pd.DataFrame:
        with self._lock:
            df = self.data.copy()
        if end_date and not df.empty:
            df = df.loc[df["date"] <= end_date]
        if start_date and not df.empty:
            df = df.loc[df["date"] >= start_date]
        return df.reset_index(drop=True)

    def upsert(self, batch: pd.DataFrame) -> tuple[int, list[tuple[str, str]]]:
        """Insert rows; identical keys skipped/changed keys reported as
        conflicts (caller already excluded ex-dividend rows). Returns
        (written, conflicts)."""
        if batch.empty:
            return 0, []
        with self._lock:
            key = ["symbol", "date"]
            existing_keys = set() if self.data.empty else set(
                zip(self.data["symbol"].astype(str), self.data["date"].astype(str))
            )
            written = 0
            conflicts: list[tuple[str, str]] = []
            frames = []
            for _, row in batch.iterrows():
                k = (str(row["symbol"]), str(row["date"]))
                if k in existing_keys:
                    conflicts.append(k)
                    continue
                frames.append(row.to_frame().T)
                written += 1
            if frames:
                add = pd.concat(frames, ignore_index=True)
                self.data = pd.concat([self.data, add], ignore_index=True)
            return written, conflicts

    def replace(self, batch: pd.DataFrame, *, symbols: Sequence[str] | None = None) -> int:
        """Atomically replace an entire stock's stored history.

        When ``symbols`` is provided, every existing row for those symbols is
        removed before writing ``batch`` (used for ex-dividend full-history
        refresh so no stale or same-day unadjusted row survives). Without
        ``symbols``, rows are replaced by (symbol, date) key.
        """
        if batch is None or batch.empty:
            return 0
        with self._lock:
            if symbols is not None:
                drop_syms = {str(s) for s in symbols}
            else:
                drop_syms = set(batch["symbol"].astype(str).unique())
            keep_mask = pd.Series(True, index=self.data.index) if not self.data.empty else pd.Series(dtype=bool)
            if not self.data.empty:
                keep_mask = ~self.data["symbol"].astype(str).isin(drop_syms)
            existing = self.data.loc[keep_mask].reset_index(drop=True) if not self.data.empty else self.data
            self.data = pd.concat([existing, batch], ignore_index=True)
            return len(batch)


class SyncEngine:
    """Fast after-close incremental sync engine in isolated staging mode.

    - fast chain: Tushare (optional) -> Tencent bulk snapshot -> Sina bulk
      snapshot backup -> Tencent/Sina K-line -> AKShare EastMoney last resort
    - ex-dividend interception before any write
    - full-history refresh (local_min_date .. day) with whole-symbol atomic
      replacement for detected ex-dividend stocks
    - indexes synchronized in a separate partition
    """

    def __init__(self, provider: DailyBatchProvider | None = None,
                 history_provider: HistoryProvider | None = None,
                 *, ex_dividend_threshold: float = 0.005,
                 store_factory: Callable[[], object] | None = None,
                 index_store_factory: Callable[[], object] | None = None):
        self.provider = provider or DailyFastChainProvider()
        self.history_provider = history_provider
        self.ex_dividend_threshold = ex_dividend_threshold
        self.stock_store = store_factory() if store_factory else _MemoryLocalStore()
        self.index_store = index_store_factory() if index_store_factory else _MemoryLocalStore()

    def latest_completed_trade_date(self, now: datetime | None = None) -> str:
        """Replacement for hardcoded `hour < 18`.

        A-share sessions close at 15:00; snapshot is considered complete from
        15:15 local time on trading days. Weekends/future dates roll back to
        Friday. (Holiday calendar is validated by provider response/calendar.)
        """
        now = now or datetime.now()
        d = now.date()
        if now.hour < 15 or (now.hour == 15 and now.minute < 15):
            d -= timedelta(days=1)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        return d.isoformat()

    def get_local_history(self, symbol: str) -> pd.DataFrame:
        df = self.stock_store.read()
        if df.empty:
            return df
        return df.loc[df["symbol"] == symbol].sort_values("date")

    def local_min_date(self, symbol: str) -> str | None:
        """Earliest local stored trade date for a symbol (None if absent)."""
        hist = self.get_local_history(symbol)
        if hist.empty:
            return None
        return str(hist["date"].min())

    def sync(self, trade_date: str | None = None, symbols: Sequence[str] | None = None,
             *, index_symbols: Sequence[str] = INDICES, timeout: float = 20.0) -> SyncStats:
        t0 = time.monotonic()
        day = trade_date or self.latest_completed_trade_date()
        stats = SyncStats(provider="daily_fast_chain")
        wanted: list[str] | None = list(symbols) if symbols else None
        stock_syms = [s for s in (wanted or []) if not is_index_symbol(s)]
        # Pass the requested stock universe to the chain so batch providers can
        # pull the right stocks (universe set BEFORE fetch; fetch_daily still
        # receives the explicit list for custom providers).
        setter = getattr(self.provider, "set_universe", None)
        if callable(setter):
            setter(stock_syms if wanted is not None else None)
        try:
            result = self.provider.fetch_daily(day, stock_syms or None, timeout=timeout)
        except Exception as exc:
            stats.warnings.append(f"daily provider failure: {exc}")
            stats.elapsed_ms = (time.monotonic() - t0) * 1000.0
            return stats
        stats.provider = result.source
        stats.fallback_used = result.fallback_used
        stats.warnings.extend(result.warnings)
        frame = result.frame
        if wanted is not None and not frame.empty:
            frame = frame.loc[frame["symbol"].isin(wanted)].reset_index(drop=True)
        elif not frame.empty:
            frame = frame.loc[~frame["symbol"].isin(index_symbols)].reset_index(drop=True)
        stats.requested = len(stock_syms) if wanted is not None else len(frame)
        stats.received = len(frame)
        if frame.empty:
            stats.elapsed_ms = (time.monotonic() - t0) * 1000.0
            return stats

        local = self.stock_store.read(end_date=day)
        clean, candidates, excluded = merge_and_detect_ex_dividend(
            frame, local, threshold=self.ex_dividend_threshold
        )
        detected_symbols = sorted({c["symbol"] for c in candidates})
        stats.ex_dividend_detected = detected_symbols

        written, conflicts = self.stock_store.upsert(clean)
        stats.written = written
        stats.skipped_existing = len(conflicts)
        if not clean.empty:
            stats.suspended_written = int(clean["is_suspended"].fillna(False).astype(bool).sum())

        # Targeted FULL-HISTORY refresh only for flagged stocks:
        # pull adjusted history from the symbol's local_min_date through day and
        # atomically replace that symbol's whole stored history. If the history
        # source is unavailable the flagged stock is recorded in
        # ex_dividend_unresolved and its unadjusted same-day row is never mixed
        # into the clean batch.
        if detected_symbols:
            if self.history_provider is None:
                stats.ex_dividend_unresolved.extend(detected_symbols)
                stats.warnings.append(
                    "ex-dividend symbols detected but no history provider configured: "
                    + ",".join(detected_symbols)
                )
            else:
                for sym in detected_symbols:
                    lmin = self.local_min_date(sym) or day
                    try:
                        hist = self.history_provider.fetch_history(
                            sym, start_date=lmin, end_date=day, timeout=timeout
                        )
                        hframe = hist.frame
                        if hframe is not None and not hframe.empty:
                            hframe = hframe.loc[(hframe["symbol"] == sym) & (hframe["date"] <= day)]
                        if hframe is not None and not hframe.empty and (
                            hframe["date"] == day
                        ).any():
                            if hasattr(self.stock_store, "replace"):
                                self.stock_store.replace(hframe, symbols=[sym])
                            else:
                                self.stock_store.upsert(hframe)
                            stats.ex_dividend_retried.append(sym)
                            stats.ex_dividend_refresh[sym] = {
                                "requested_start": lmin,
                                "requested_end": day,
                                "rows": int(len(hframe)),
                                "range": f"{hframe['date'].min()}..{hframe['date'].max()}",
                                "whole_symbol_replaced": True,
                            }
                            continue
                        stats.ex_dividend_unresolved.append(sym)
                        stats.warnings.append(
                            f"history refresh {sym}: no row for {day} "
                            f"(requested {lmin}..{day})"
                        )
                    except Exception as exc:
                        stats.ex_dividend_unresolved.append(sym)
                        stats.warnings.append(
                            f"history refresh {sym} ({lmin}..{day}): {exc}"
                        )

        # Index rows.
        idx_frame = pd.DataFrame()
        try:
            idx_result = self.provider.fetch_daily(day, list(index_symbols), timeout=timeout)
            idx_frame = idx_result.frame
        except Exception:
            idx_frame = _empty_frame()
        if idx_frame is not None and not idx_frame.empty:
            idx_frame = idx_frame.loc[idx_frame["symbol"].isin(index_symbols)]
            if not idx_frame.empty:
                self.index_store.upsert(idx_frame)
                stats.index_rows = len(idx_frame)

        stats.stock_rows = stats.written
        stats.elapsed_ms = (time.monotonic() - t0) * 1000.0
        return stats
