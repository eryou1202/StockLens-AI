"""Intraday realtime quotes with primary->backup failover and TTL cache.

Hard rule: quote results are NEVER written to historical daily parquet stores.
"""
from __future__ import annotations

import math
import re
import threading
import time
from datetime import datetime, timedelta
from typing import Callable, Sequence

import requests

from .base import RealtimeQuoteProvider
from .models import QuoteSnapshot
from .normalizer import normalize_symbol

_QT_RE = re.compile(r'v_([a-zA-Z0-9_]+)="([^"]*)"')
_GTIMG_BATCH = 50
_CACHE_DEFAULT_TTL = 20.0


def _to_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text in ("", "-", "--", "None", "nan"):
        return None
    try:
        out = float(text)
    except ValueError:
        return None
    return out if math.isfinite(out) else None


def _gtimg_symbol(symbol: str) -> str:
    code, exchange = symbol.split(".")
    if symbol == "000001.SH":
        return "sh000001"
    return f"{exchange.lower()}{code}"


def _parse_gtimg_time(text: str) -> str | None:
    text = (text or "").strip()
    if len(text) == 14 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]} {text[8:10]}:{text[10:12]}:{text[12:14]}"
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return text or None


def _is_realtime_now(quote_time: str | None, now: datetime | None = None) -> bool:
    if not quote_time:
        return False
    now = now or datetime.now()
    try:
        stamp = datetime.strptime(quote_time, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return False
    if stamp.date() != now.date():
        return False
    # Only during A-share continuous/auction windows; outside -> closing snapshot.
    if now.weekday() >= 5:
        return False
    minutes = now.hour * 60 + now.minute
    return (9 * 60 + 15 <= minutes <= 11 * 60 + 32) or (12 * 60 + 58 <= minutes <= 15 * 60 + 5)


class _TTLCache:
    def __init__(self):
        self._lock = threading.RLock()
        self._store: dict[str, tuple[float, dict[str, QuoteSnapshot]]] = {}

    def get(self, key: str, ttl: float, now: float | None = None) -> dict[str, QuoteSnapshot] | None:
        now = time.monotonic() if now is None else now
        with self._lock:
            item = self._store.get(key)
            if not item:
                return None
            ts, value = item
            if now - ts <= ttl:
                return dict(value)
            self._store.pop(key, None)
            return None

    def put(self, key: str, value: dict[str, QuoteSnapshot], now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._store[key] = (now, dict(value))

    def invalidate(self) -> None:
        with self._lock:
            self._store.clear()


class TencentQuoteProvider(RealtimeQuoteProvider):
    name = "tencent_qt"
    endpoint = "https://qt.gtimg.cn/q="
    batch_size = _GTIMG_BATCH

    def __init__(self, session: requests.Session | None = None,
                 clock: Callable[[], datetime] | None = None):
        self.session = session or requests.Session()
        self.clock = clock or datetime.now

    def fetch_raw(self, symbols: Sequence[str], *, timeout: float = 2.5) -> dict[str, QuoteSnapshot]:
        cleaned = [normalize_symbol(s) for s in symbols]
        now = self.clock()
        result: dict[str, QuoteSnapshot] = {}
        for start in range(0, len(cleaned), self.batch_size):
            chunk = cleaned[start:start + self.batch_size]
            query = ",".join(_gtimg_symbol(s) for s in chunk)
            response = self.session.get(self.endpoint + query, timeout=timeout)
            response.raise_for_status()
            text = response.content.decode("gbk", errors="replace")
            for match in _QT_RE.finditer(text):
                raw = match.group(2)
                fields = raw.split("~")
                if len(fields) < 50:
                    continue
                code = fields[2].strip()
                if not code:
                    continue
                # Disambiguate SZ 000001 (Ping An Bank) vs SH 000001 (SSE
                # Composite): Tencent key carries the market prefix v_sh000001.
                if code == "000001":
                    key = match.group(1).lower()
                    symbol = "000001.SH" if key == "sh000001" else ("000001.SZ" if key == "sz000001" else None)
                else:
                    symbol = next((s for s in chunk if s.startswith(code + ".")), None)
                if symbol is None or symbol not in chunk:
                    continue
                quote_time = _parse_gtimg_time(fields[30])
                name = fields[1].strip()
                latest = _to_float(fields[3])
                result[symbol] = QuoteSnapshot(
                    symbol=symbol, name=name, latest_price=latest,
                    prev_close=_to_float(fields[4]), open=_to_float(fields[5]),
                    high=_to_float(fields[33]), low=_to_float(fields[34]),
                    pct_chg=_to_float(fields[32]),
                    # Keep Tencent raw units for realtime display; daily_fast
                    # bulk snapshot applies the share/lot conversion per
                    # instrument type for historical bar rows.
                    volume=_to_float(fields[36]), amount=_to_float(fields[37]),
                    turnover_rate=_to_float(fields[38]),
                    quote_time=quote_time, is_realtime=_is_realtime_now(quote_time, now),
                    is_stale=not _is_realtime_now(quote_time, now),
                    source=self.name,
                    warning=None if latest and latest > 0 else "missing latest price",
                )
        return result

    def fetch_quotes(self, symbols: Sequence[str], *, timeout: float = 2.5) -> dict[str, QuoteSnapshot]:
        return self.fetch_raw(symbols, timeout=timeout)


class TencentBatchDailyProvider:
    """Free daily fallback: synthesize OHLCV from Tencent quote endpoint.

    Only used after close (or for non-realtime snapshots). Valuation fields
    pe/pb/turn are deliberately left NaN unless provider supplies them, so
    historical parquet never receives fabricated zeros.
    """
    name = "tencent_qt_daily_fallback"

    def __init__(self, session: requests.Session | None = None,
                 batch_size: int = _GTIMG_BATCH):
        self.session = session or requests.Session()
        self.batch_size = batch_size

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 3.0):
        from .models import FetchResult
        from .normalizer import normalize_daily_frame
        syms = [normalize_symbol(s) for s in (symbols or [])]
        rows = []
        for start in range(0, len(syms), self.batch_size):
            chunk = syms[start:start + self.batch_size]
            quotes = TencentQuoteProvider(self.session).fetch_raw(chunk, timeout=timeout)
            for sym, q in quotes.items():
                if q.is_stale or not q.quote_time or not q.quote_time.startswith(trade_date):
                    continue
                close = q.latest_price
                if close is None or close <= 0:
                    continue
                rows.append({
                    "date": trade_date, "symbol": sym, "open": q.open, "high": q.high,
                    "low": q.low, "close": close, "pre_close": q.prev_close,
                    "volume": q.volume, "amount": q.amount, "pct_chg": q.pct_chg,
                    "turn": q.turnover_rate, "pe_ttm": math.nan, "pb_mrq": math.nan,
                    "is_st": None, "is_suspended": False, "adj_factor": 1.0,
                })
        frame = normalize_daily_frame(rows, source=self.name, strict=False) if rows else normalize_daily_frame(pd.DataFrame(), source=self.name)
        return FetchResult(frame=frame, source=self.name)


import pandas as pd  # noqa: E402  (kept after optional path helpers for smoke)


class SinaQuoteProvider(RealtimeQuoteProvider):
    """Backup realtime provider using Sina hq batch endpoint."""
    name = "sina_hq"
    endpoint = "https://hq.sinajs.cn/list="
    batch_size = 50

    def __init__(self, session: requests.Session | None = None,
                 clock: Callable[[], datetime] | None = None):
        self.session = session or requests.Session()
        self.clock = clock or datetime.now

    def _get(self, query: str, timeout: float):
        headers = {
            "Referer": "https://finance.sina.com.cn/",
            "User-Agent": "Mozilla/5.0 (StockLens data updater)",
        }
        response = self.session.get(self.endpoint + query, timeout=timeout, headers=headers)
        response.raise_for_status()
        return response.content.decode("gbk", errors="replace")

    def fetch_quotes(self, symbols: Sequence[str], *, timeout: float = 2.5) -> dict[str, QuoteSnapshot]:
        cleaned = [normalize_symbol(s) for s in symbols]

        now = self.clock()
        out: dict[str, QuoteSnapshot] = {}
        for start in range(0, len(cleaned), self.batch_size):
            chunk = cleaned[start:start + self.batch_size]
            query = ",".join((s.split(".")[1].lower() + s.split(".")[0]) for s in chunk)
            text = self._get(query, timeout)
            for match in re.finditer(r'hq_str_([a-zA-Z0-9_]+)="([^"]*)"', text):
                symbol = next((s for s in chunk
                               if (s.split(".")[1] + s.split(".")[0]).lower() == match.group(1).lower()), None)
                if symbol is None:
                    continue
                fields = match.group(2).split(",")
                if len(fields) < 32:
                    continue
                name = fields[0].strip()
                latest = _to_float(fields[3])
                if latest is None:
                    continue
                qtime = fields[30].strip()
                if fields[31].strip():
                    try:
                        stamp = datetime.strptime(f"{fields[30]} {fields[31]}", "%Y-%m-%d %H:%M:%S")
                        qtime = stamp.strftime("%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        pass
                prev = _to_float(fields[2])
                pct = ((latest - prev) / prev * 100.0) if prev and prev > 0 else None
                out[symbol] = QuoteSnapshot(
                    symbol=symbol, name=name, latest_price=latest,
                    prev_close=prev, open=_to_float(fields[1]),
                    high=_to_float(fields[4]), low=_to_float(fields[5]),
                    pct_chg=round(pct, 4) if pct is not None else None,
                    # Sina volume is already shares and amount already CNY.
                    volume=_to_float(fields[8]), amount=_to_float(fields[9]),
                    turnover_rate=None, quote_time=qtime,
                    is_realtime=_is_realtime_now(qtime, now),
                    is_stale=not _is_realtime_now(qtime, now),
                    source=self.name,
                    warning=None if _is_realtime_now(qtime, now) else "outside trading session snapshot",
                )
        return out


class RealtimeQuoteService:
    """Thread-safe TTL cache + primary/backup failover quote service."""

    def __init__(self, primary: RealtimeQuoteProvider | None = None,
                 backup: RealtimeQuoteProvider | None = None,
                 ttl: float = _CACHE_DEFAULT_TTL):
        self.primary = primary or TencentQuoteProvider()
        self.backup = backup or SinaQuoteProvider()
        self.ttl = ttl
        self._cache = _TTLCache()
        self._lock = threading.RLock()

    def get(self, symbols: Sequence[str], *, timeout: float = 2.5) -> dict[str, QuoteSnapshot]:
        cleaned = sorted({normalize_symbol(s) for s in symbols})
        if not cleaned:
            return {}
        key = ",".join(cleaned)
        cached = self._cache.get(key, self.ttl)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._cache.get(key, self.ttl)
            if cached is not None:
                return cached
            quotes, errors = self._fetch_with_fallback(cleaned, timeout)
            for sym in cleaned:
                if sym not in quotes:
                    quotes[sym] = QuoteSnapshot(
                        symbol=sym, name=sym, latest_price=None, prev_close=None,
                        open=None, high=None, low=None, pct_chg=None, volume=None,
                        amount=None, turnover_rate=None, quote_time=None,
                        is_realtime=False, is_stale=True, source="none",
                        warning="; ".join(errors) or "no quote returned",
                    )
            self._cache.put(key, quotes)
            return quotes

    def _fetch_with_fallback(self, symbols: Sequence[str], timeout: float):
        errors: list[str] = []
        combined = {}
        for provider in (self.primary, self.backup):
            try:
                missing = [s for s in symbols if s not in combined or not combined[s].latest_price]
                if not missing:
                    break
                data = provider.fetch_quotes(missing, timeout=timeout)
                if data:
                    combined.update(data)
                    continue
                errors.append(f"{provider.name}: empty")
            except Exception as exc:  # network / malformed / timeout
                errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
        return combined, errors

    def invalidate(self) -> None:
        self._cache.invalidate()
