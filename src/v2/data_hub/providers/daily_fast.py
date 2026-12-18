"""Fast daily providers.

Free after-close primary chain (no token):
  1. ``TencentQuoteBulkDailyProvider`` -- BATCH quote snapshot from
     ``qt.gtimg.cn`` (50 symbols per request, bounded concurrency + throttle).
     Pulls all 16 schema columns for the whole market (~105 requests for
     5,200 stocks; ~15-30 s wall time with concurrency, 2-4 s if connected).
     Field mapping (Tencent ``~``-separated):
       [1] name, [3] latest, [4] prev_close, [5] open, [30] quote_time,
       [32] pct_chg (percentage points), [33] high, [34] low,
       [36] volume (LOTS -> x100 shares), [37] amount (10k CNY -> x10000 CNY),
       [38] turn (percentage points), [39] pe_ttm, [46] pb_mrq.
     ``is_st`` is derived from the stock name (ST / *ST / 退 -> True; all
     other active stocks explicitly False, never null so features.Panel never
     drops them via its ``fillna(True)`` ST filter). ``is_suspended`` is
     derived from volume/open (True when no trade).
  2. ``SinaQuoteBulkDailyProvider`` -- BATCH snapshot from ``hq.sinajs.cn``
     (50 symbols per request), volume already shares, amount already CNY,
     pct_chg computed as percentage points; ``turn``/``pe_ttm``/``pb_mrq``
     unavailable -> NaN.
  3. ``TencentSinaBulkDailyProvider`` -- per-symbol K-line history helper
     (``fqkline/get`` qfq / Sina KLineData); used for history backfill,
     ex-dividend full-range refresh and last-resort daily fallback.
  4. ``AKShareEastMoneyDailyProvider`` -- EastMoney spot last resort (in this
     environment EastMoney hosts are unreachable; kept for other networks).
  5. ``TushareProDailyProvider`` -- optional, pinned first when
     ``TUSHARE_TOKEN`` is set.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

import pandas as pd

from .base import DailyBatchProvider
from .models import FetchResult, ProviderError, ProviderUnavailable
from .normalizer import normalize_daily_frame, normalize_date, normalize_symbol

INDEX_AK_MAP = {
    "000300.SH": "sh000300", "000905.SH": "sh000905", "000001.SH": "sh000001",
}
DEFAULT_REALTIME_POOL = (
    "000001.SZ", "000002.SZ", "000333.SZ", "000858.SZ", "002594.SZ",
    "300750.SZ", "600000.SH", "600036.SH", "600519.SH", "601318.SH",
)
# Free snapshot batch size (Tencent qt.gtimg.cn and Sina hq both accept 50).
SNAPSHOT_BATCH_SIZE = 50
SNAPSHOT_DEFAULT_CONCURRENCY = 4
SNAPSHOT_DEFAULT_THROTTLE = 0.05


def _empty_frame() -> pd.DataFrame:
    return normalize_daily_frame(pd.DataFrame(), source="empty")


def _direct_opener():
    import urllib.request
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _float_or_nan(value) -> float:
    if value is None:
        return math.nan
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def _get_json(opener, url: str, *, timeout: float, referer: str = "https://quote.eastmoney.com/"):
    import json
    import urllib.request
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": referer,
    })
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _get_text(opener, url: str, *, timeout: float, referer: str = "https://gu.qq.com/",
              encoding: str = "gbk") -> str:
    import urllib.request
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": referer,
    })
    with opener.open(req, timeout=timeout) as resp:
        return resp.read().decode(encoding, errors="replace")


def _is_index(symbol: str) -> bool:
    return symbol in INDEX_AK_MAP


def _has_real_open_auction(quote_time: str) -> bool:
    """qt.gtimg.cn f[30] is YYYYMMDDhhmmss. A fully settled close snapshot
    carries a 15:00+ timestamp; a pre-open request returns 09:15-09:30 time
    (or empty) with 0 volume and must not be recorded as a completed daily bar."""
    text = (quote_time or "").strip()
    if len(text) >= 12 and text[:12].isdigit():
        hh, mm = int(text[8:10]), int(text[10:12])
        return (hh * 60 + mm) >= 15 * 60
    return False


def is_st_from_name(name: str | None) -> bool:
    """Derive ``is_st`` from the stock display name.

    Any ``ST`` / ``*ST`` / delisting ``退`` name is True; every other active
    stock is explicitly False (never None) so ``features.Panel`` (which does
    ``wide("is_st", True).fillna(True)``) never mistakes a normal stock for ST.
    """
    text = str(name or "").strip().upper()
    if not text:
        return False
    return ("ST" in text) or ("退" in text)


class TushareProDailyProvider(DailyBatchProvider):
    """Optional high-speed provisional provider (requires TUSHARE_TOKEN)."""
    name = "tushare_pro"
    endpoint = "https://api.tushare.pro"

    def __init__(self, token: str | None = None, *, session=None):
        import os
        self.token = token or os.environ.get("TUSHARE_TOKEN", "").strip()
        if not self.token:
            raise ProviderUnavailable("TUSHARE_TOKEN not set; Tushare Pro disabled")
        self.session = session

    @staticmethod
    def _ts_code(symbol: str) -> str:
        return symbol  # canonical is already 600519.SH style

    @staticmethod
    def _api_name_for(trade_date: str) -> str:
        return "daily"

    def _call(self, api_name: str, params: dict, fields: str, *, timeout: float) -> list[dict]:
        import requests
        body = {
            "api_name": api_name, "token": self.token, "params": params, "fields": fields,
        }
        if self.session is not None:
            response = self.session.post(self.endpoint, json=body, timeout=timeout)
        else:
            response = requests.post(self.endpoint, json=body, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        if payload.get("code") != 0:
            raise ProviderError(f"tushare {api_name}: code={payload.get('code')} msg={payload.get('msg')}")
        data = payload.get("data") or {}
        cols = data.get("fields") or []
        items = data.get("items") or []
        return [dict(zip(cols, row)) for row in items]

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 20.0) -> FetchResult:
        day = normalize_date(trade_date)
        compact = day.replace("-", "")
        daily_fields = "ts_code,trade_date,open,high,low,close,pre_close,vol,amount,pct_chg"
        basic_fields = "ts_code,trade_date,turnover_rate,pe_ttm,pb,is_st"
        daily = self._call("daily", {"trade_date": compact}, daily_fields, timeout=timeout)
        basics = self._call("daily_basic", {"trade_date": compact}, basic_fields, timeout=timeout)
        adj = self._call("adj_factor", {"trade_date": compact}, "ts_code,trade_date,adj_factor", timeout=timeout)
        adj_map = {r["ts_code"]: r.get("adj_factor") for r in adj}
        basic_map = {r["ts_code"]: r for r in basics}
        wanted = set(symbols) if symbols is not None else None
        rows = []
        for item in daily:
            ts_code = normalize_symbol(item.get("ts_code"))
            if wanted is not None and ts_code not in wanted:
                continue
            b = basic_map.get(ts_code, {})
            raw_st = str(b.get("is_st", "")).strip().lower()
            is_st = raw_st in {"1", "true", "yes"} if raw_st else False
            volume_lots = item.get("vol")  # Tushare vol is in lots (手)
            volume_shares = float(volume_lots) * 100.0 if volume_lots is not None else math.nan
            amount_kcny = item.get("amount")  # Tushare amount is in thousand CNY (千元)
            amount_cny = float(amount_kcny) * 1000.0 if amount_kcny is not None else math.nan
            rows.append({
                "date": normalize_date(item.get("trade_date")),
                "symbol": ts_code,
                "open": item.get("open"), "high": item.get("high"), "low": item.get("low"),
                "close": item.get("close"), "pre_close": item.get("pre_close"),
                "volume": volume_shares, "amount": amount_cny,
                # pct_chg from Tushare daily is already percentage points.
                "pct_chg": item.get("pct_chg"),
                "turn": b.get("turnover_rate"),
                "pe_ttm": b.get("pe_ttm"), "pb_mrq": b.get("pb"),
                "is_st": is_st, "is_suspended": False,
                "adj_factor": adj_map.get(ts_code, 1.0),
            })
        if not rows:
            return FetchResult(frame=_empty_frame(), source=self.name)
        return FetchResult(frame=normalize_daily_frame(rows, source=self.name, strict=False),
                           source=self.name, metadata={"rows": len(rows)})


class TencentQuoteBulkDailyProvider(DailyBatchProvider):
    """Primary free after-close daily source: Tencent batch quote snapshot.

    ``qt.gtimg.cn/q=sh600519,sz000001,...`` returns up to 50 symbols per
    request with all 16 schema fields (OHLCV, amount, pct_chg, turn, pe_ttm,
    pb_mrq, is_st, is_suspended). Batches are fetched with a bounded thread
    pool + per-request throttle so the full market (~5,200 stocks, ~105
    requests) completes in ~15-30 s on a slow link.
    """
    name = "tencent_qt_bulk"
    endpoint = "https://qt.gtimg.cn/q="

    def __init__(self, *, batch_size: int = SNAPSHOT_BATCH_SIZE,
                 concurrency: int = SNAPSHOT_DEFAULT_CONCURRENCY,
                 throttle: float = SNAPSHOT_DEFAULT_THROTTLE,
                 symbols: Sequence[str] | None = None,
                 opener=None, sleeper=None):
        if batch_size < 1 or concurrency < 1:
            raise ValueError("batch_size and concurrency must be >= 1")
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.throttle = max(0.0, float(throttle))
        self.symbols = list(symbols) if symbols else None
        self._opener = opener
        self._sleeper = sleeper or time.sleep

    def _resolve_symbols(self, symbols: Sequence[str] | None) -> list[str]:
        if symbols is None:
            raw = list(self.symbols or []) or list(DEFAULT_REALTIME_POOL)
        else:
            raw = list(symbols)
        out: list[str] = []
        for s in raw:
            try:
                out.append(normalize_symbol(s))
            except Exception:
                continue
        return out

    @staticmethod
    def _gtimg_symbol(symbol: str) -> str:
        code, exch = symbol.split(".")
        if symbol == "000001.SH":
            return "sh000001"
        return f"{exch.lower()}{code}"

    def _fetch_chunk(self, chunk: Sequence[str], timeout: float) -> list[dict]:
        import re
        opener = self._opener or _direct_opener()
        query = ",".join(self._gtimg_symbol(s) for s in chunk)
        text = _get_text(opener, self.endpoint + query, timeout=timeout,
                         referer="https://gu.qq.com/", encoding="gbk")
        chunk_set = set(chunk)
        rows: list[dict] = []
        for match in re.finditer(r'v_([a-zA-Z0-9_]+)="([^"]*)"', text):
            key = match.group(1).lower()
            fields = match.group(2).split("~")
            if len(fields) < 50:
                continue
            code = fields[2].strip()
            if not code:
                continue
            # Disambiguate 000001.SH (SSE index) vs 000001.SZ (Ping An Bank).
            if code == "000001":
                symbol = "000001.SH" if key == "sh000001" else (
                    "000001.SZ" if key == "sz000001" else None)
            else:
                symbol = next((s for s in chunk_set if s.startswith(code + ".")), None)
            if symbol is None or symbol not in chunk_set:
                continue
            name = fields[1].strip()
            latest = _float_or_nan(fields[3])
            prev = _float_or_nan(fields[4])
            open_ = _float_or_nan(fields[5])
            qtime = fields[30].strip()
            pct = _float_or_nan(fields[32])
            high = _float_or_nan(fields[33])
            low = _float_or_nan(fields[34])
            volume_raw = _float_or_nan(fields[36])
            amount_10k = _float_or_nan(fields[37])
            turn_pct = _float_or_nan(fields[38])
            pe_ttm = _float_or_nan(fields[39])
            pb_mrq = _float_or_nan(fields[46])
            # Instrument-specific units: stock volume is in LOTS (x100). Index
            # fields[36] is already the Tencent share-based figure and must
            # NOT be multiplied by 100.
            volume_shares = volume_raw * 100.0 if (
                not _is_index(symbol) and math.isfinite(volume_raw)) else volume_raw
            amount_cny = amount_10k * 10000.0 if math.isfinite(amount_10k) else math.nan
            is_suspended = bool(
                (math.isfinite(volume_shares) and volume_shares <= 0)
                or (math.isfinite(open_) and open_ <= 0)
            )
            rows.append({
                "date": qtime[:8],  # overwritten by the caller with the target trade date
                "symbol": symbol,
                "quote_time": qtime,
                "open": open_, "high": high, "low": low,
                "close": latest, "pre_close": prev,
                "volume": volume_shares, "amount": amount_cny,
                # pct_chg and turn are kept as percentage points (local contract).
                "pct_chg": pct, "turn": turn_pct,
                "pe_ttm": pe_ttm, "pb_mrq": pb_mrq,
                "is_st": is_st_from_name(name),
                "is_suspended": is_suspended,
                "adj_factor": 1.0,
            })
        return rows

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 15.0) -> FetchResult:
        day = normalize_date(trade_date)
        syms = self._resolve_symbols(symbols)
        if not syms:
            return FetchResult(frame=_empty_frame(), source=self.name)
        chunks = [syms[i:i + self.batch_size] for i in range(0, len(syms), self.batch_size)]
        t0 = time.monotonic()
        all_rows: list[dict] = []
        errors: list[str] = []
        stale_dropped = 0
        incomplete_dropped = 0

        def _worker(chunk: Sequence[str]) -> list[dict]:
            if self.throttle > 0:
                self._sleeper(self.throttle)
            return self._fetch_chunk(chunk, timeout)

        if self.concurrency <= 1 or len(chunks) == 1:
            for chunk in chunks:
                try:
                    all_rows.extend(_worker(chunk))
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
        else:
            with ThreadPoolExecutor(max_workers=min(self.concurrency, len(chunks))) as pool:
                futures = [pool.submit(_worker, chunk) for chunk in chunks]
                for fut in futures:
                    try:
                        all_rows.extend(fut.result())
                    except Exception as exc:
                        errors.append(f"{type(exc).__name__}: {exc}")

        # Keep only rows whose snapshot date matches the requested trade date
        # and that show a completed after-close timestamp (>= 15:00). A
        # pre-open quote (09:15-09:30) or another date is rejected so 0-volume
        # auction snapshots are never written as suspended daily bars.
        matched: list[dict] = []
        incomplete_dropped = 0
        for row in all_rows:
            qdate = str(row["date"])
            if qdate != day.replace("-", ""):
                incomplete_dropped += 1
                continue
            if not _has_real_open_auction(str(row.get("quote_time", ""))):
                incomplete_dropped += 1
                continue
            row = {k: v for k, v in row.items() if k != "quote_time"}
            row["date"] = day
            matched.append(row)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if not matched:
            return FetchResult(
                frame=_empty_frame(), source=self.name, elapsed_ms=elapsed_ms,
                warnings=tuple(errors + (
                    [f"stale/incomplete rows dropped: {incomplete_dropped}"] if incomplete_dropped else [])),
                metadata={"requested": len(syms), "chunks": len(chunks),
                          "stale_dropped": incomplete_dropped},
            )
        frame = normalize_daily_frame(matched, source=self.name, strict=False)
        return FetchResult(
            frame=frame, source=self.name, elapsed_ms=elapsed_ms,
            warnings=tuple(errors),
            metadata={
                "requested": len(syms), "received": len(matched),
                "chunks": len(chunks), "stale_dropped": stale_dropped,
                "incomplete_dropped": incomplete_dropped,
                "throttle_s": self.throttle, "concurrency": self.concurrency,
            },
        )


class SinaQuoteBulkDailyProvider(DailyBatchProvider):
    """Backup free daily source: Sina ``hq.sinajs.cn`` batch snapshot (50/req).

    Sina fields: [0] name, [1] open, [2] prev_close, [3] latest, [4] high,
    [5] low, [8] volume (SHARES), [9] amount (CNY), [30] date, [31] time.
    ``turn``/``pe_ttm``/``pb_mrq`` are not provided -> NaN (never fabricated).
    ``pct_chg`` computed as percentage points from latest / prev_close.
    """
    name = "sina_hq_bulk"
    endpoint = "https://hq.sinajs.cn/list="

    def __init__(self, *, batch_size: int = SNAPSHOT_BATCH_SIZE,
                 concurrency: int = SNAPSHOT_DEFAULT_CONCURRENCY,
                 throttle: float = SNAPSHOT_DEFAULT_THROTTLE,
                 symbols: Sequence[str] | None = None,
                 opener=None, sleeper=None):
        if batch_size < 1 or concurrency < 1:
            raise ValueError("batch_size and concurrency must be >= 1")
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.throttle = max(0.0, float(throttle))
        self.symbols = list(symbols) if symbols else None
        self._opener = opener
        self._sleeper = sleeper or time.sleep

    def _resolve_symbols(self, symbols: Sequence[str] | None) -> list[str]:
        raw = list(symbols) if symbols is not None else (list(self.symbols or []) or list(DEFAULT_REALTIME_POOL))
        out: list[str] = []
        for s in raw:
            try:
                out.append(normalize_symbol(s))
            except Exception:
                continue
        return out

    @staticmethod
    def _sina_symbol(symbol: str) -> str:
        code, exch = symbol.split(".")
        return f"{exch.lower()}{code}"

    def _fetch_chunk(self, chunk: Sequence[str], timeout: float) -> list[dict]:
        import re
        opener = self._opener or _direct_opener()
        query = ",".join(self._sina_symbol(s) for s in chunk)
        text = _get_text(opener, self.endpoint + query, timeout=timeout,
                         referer="https://finance.sina.com.cn/", encoding="gbk")
        key_map = {self._sina_symbol(s): s for s in chunk}
        rows: list[dict] = []
        for match in re.finditer(r'hq_str_([a-zA-Z0-9_]+)="([^"]*)"', text):
            symbol = key_map.get(match.group(1).lower())
            if symbol is None:
                continue
            fields = match.group(2).split(",")
            if len(fields) < 32:
                continue
            name = fields[0].strip()
            open_ = _float_or_nan(fields[1])
            prev = _float_or_nan(fields[2])
            latest = _float_or_nan(fields[3])
            high = _float_or_nan(fields[4])
            low = _float_or_nan(fields[5])
            volume = _float_or_nan(fields[8])
            amount = _float_or_nan(fields[9])
            qdate = fields[30].strip()
            pct = ((latest - prev) / prev * 100.0) if (
                math.isfinite(latest) and math.isfinite(prev) and prev > 0) else math.nan
            if not qdate or len(fields) < 32 or fields[31].strip() < "15:00:00":
                continue
            rows.append({
                "date": qdate,
                "symbol": symbol, "open": open_, "high": high, "low": low,
                "close": latest, "pre_close": prev,
                "volume": volume, "amount": amount,
                "pct_chg": pct, "turn": math.nan,
                "pe_ttm": math.nan, "pb_mrq": math.nan,
                "is_st": is_st_from_name(name),
                "is_suspended": bool((math.isfinite(volume) and volume <= 0)
                                     or (math.isfinite(open_) and open_ <= 0)),
                "adj_factor": 1.0,
            })
        return rows

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 15.0) -> FetchResult:
        day = normalize_date(trade_date)
        syms = self._resolve_symbols(symbols)
        if not syms:
            return FetchResult(frame=_empty_frame(), source=self.name)
        chunks = [syms[i:i + self.batch_size] for i in range(0, len(syms), self.batch_size)]
        t0 = time.monotonic()
        all_rows: list[dict] = []
        errors: list[str] = []

        def _worker(chunk: Sequence[str]) -> list[dict]:
            if self.throttle > 0:
                self._sleeper(self.throttle)
            return self._fetch_chunk(chunk, timeout)

        if self.concurrency <= 1 or len(chunks) == 1:
            for chunk in chunks:
                try:
                    all_rows.extend(_worker(chunk))
                except Exception as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
        else:
            with ThreadPoolExecutor(max_workers=min(self.concurrency, len(chunks))) as pool:
                futures = [pool.submit(_worker, chunk) for chunk in chunks]
                for fut in futures:
                    try:
                        all_rows.extend(fut.result())
                    except Exception as exc:
                        errors.append(f"{type(exc).__name__}: {exc}")
        matched = [r for r in all_rows if str(r["date"]) == day]
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if not matched:
            return FetchResult(frame=_empty_frame(), source=self.name, elapsed_ms=elapsed_ms,
                               warnings=tuple(errors), metadata={"requested": len(syms), "chunks": len(chunks)})
        frame = normalize_daily_frame(matched, source=self.name, strict=False)
        return FetchResult(frame=frame, source=self.name, elapsed_ms=elapsed_ms,
                           warnings=tuple(errors),
                           metadata={"requested": len(syms), "received": len(matched),
                                     "chunks": len(chunks)})


class AKShareEastMoneyDailyProvider(DailyBatchProvider):
    """Free all-market snapshot via AKShare EastMoney (last resort; may be
    unreachable behind proxies). Values are kept in percentage-point units."""
    name = "akshare_eastmoney"

    def __init__(self, ak_module: Any | None = None,
                 spot_fn: Any | None = None,
                 index_fn: Any | None = None,
                 hist_fn: Any | None = None,
                 symbols: Sequence[str] | None = None):
        self._ak = ak_module
        self._spot_fn = spot_fn
        self._index_fn = index_fn
        self._hist_fn = hist_fn
        self.symbols = list(symbols) if symbols else None
        self._direct_get = None

    def _ak_module(self):
        if self._ak is None:
            import akshare as ak
            self._ak = ak
        return self._ak

    def _get_spot(self) -> pd.DataFrame:
        if self._spot_fn is not None:
            return self._spot_fn()
        return self._ak_module().stock_zh_a_spot_em()

    def _get_index_spot(self) -> pd.DataFrame:
        if self._index_fn is not None:
            return self._index_fn()
        return self._ak_module().stock_zh_index_spot_em()

    def _get_stock_hist(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        if self._hist_fn is not None:
            return self._hist_fn(symbol, start, end)
        ak = self._ak_module()
        code = symbol.split(".")[0]
        return ak.stock_zh_a_hist(symbol=code, period="daily", start_date=start.replace("-", ""),
                                  end_date=end.replace("-", ""), adjust="")

    def _get_index_hist(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        ak = self._ak_module()
        fn = getattr(ak, "stock_zh_index_daily_em", None) or getattr(ak, "stock_zh_index_daily", None)
        if fn is None:
            return pd.DataFrame()
        try:
            return fn(symbol=INDEX_AK_MAP[symbol])
        except Exception:
            return pd.DataFrame()

    @staticmethod
    def _em_symbol(code: str) -> str:
        code = str(code).strip().zfill(6)
        if code.startswith(("60", "68")):
            return f"{code}.SH"
        if code.startswith(("00", "30")):
            return f"{code}.SZ"
        if code.startswith(("4", "8", "920", "92")):
            return f"{code}.BJ"
        return f"{code}.SZ"

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 15.0) -> FetchResult:
        """AKShare EastMoney spot snapshot; values kept in percentage points."""
        day = normalize_date(trade_date)
        try:
            spot = self._get_spot()
        except Exception as exc:
            raise ProviderUnavailable(f"AKShare EastMoney spot unavailable: {exc}") from exc
        if spot is None or spot.empty:
            raise ProviderUnavailable("AKShare EastMoney spot empty")
        wanted = {normalize_symbol(s) for s in symbols} if symbols else None
        rows = []
        for _, r in spot.iterrows():
            raw_code = r.get("代码") if "代码" in spot.columns else r.get("f12", r.get("symbol"))
            if raw_code is None:
                continue
            symbol = self._em_symbol(raw_code)
            if wanted is not None and symbol not in wanted:
                continue
            name = str(r.get("名称", r.get("f14", "")) or "")
            is_st = is_st_from_name(name)
            price = r.get("最新价", r.get("f2"))
            pre_close = r.get("昨收", r.get("f18"))
            if price is None:
                continue
            try:
                if pd.isna(price):
                    continue
            except Exception:
                pass
            vol = r.get("成交量", r.get("f5"))      # AKShare spot: lots (手)
            amount = r.get("成交额", r.get("f6"))   # AKShare spot: CNY
            try:
                if vol is not None and not pd.isna(vol):
                    vol = float(vol) * 100.0
            except Exception:
                pass
            vol_s = _float_or_nan(vol)
            open_s = _float_or_nan(r.get("今开", r.get("f17")))
            rows.append({
                "date": day, "symbol": symbol,
                "open": r.get("今开", r.get("f17")),
                "high": r.get("最高", r.get("f15")),
                "low": r.get("最低", r.get("f16")),
                "close": price, "pre_close": pre_close,
                "volume": vol_s, "amount": amount,
                # Already percentage points; do NOT divide by 100.
                "pct_chg": _float_or_nan(r.get("涨跌幅", r.get("f3"))),
                "turn": _float_or_nan(r.get("换手率", r.get("f8"))),
                "pe_ttm": _float_or_nan(r.get("市盈率-动态", r.get("f9"))),
                "pb_mrq": _float_or_nan(r.get("市净率", r.get("f23"))),
                "is_st": is_st,
                "is_suspended": bool((math.isfinite(vol_s) and vol_s <= 0)
                                     or (math.isfinite(open_s) and open_s <= 0)),
                "adj_factor": 1.0,
            })
        if not rows:
            raise ProviderUnavailable("AKShare EastMoney spot produced no matching rows")
        frame = normalize_daily_frame(rows, source=self.name, strict=False)
        return FetchResult(frame=frame, source=self.name,
                           metadata={"snapshot_rows": len(spot), "matched": len(rows)})

    def fetch_history(self, symbol: str, start_date: str, end_date: str, *,
                      timeout: float = 20.0) -> FetchResult:
        symbol = normalize_symbol(symbol)
        start = normalize_date(start_date)
        end = normalize_date(end_date)
        if symbol in INDEX_AK_MAP:
            try:
                df = self._get_index_hist(symbol, start, end)
            except Exception:
                df = pd.DataFrame()
            if df is None or df.empty:
                raise ProviderUnavailable(f"AKShare index history empty for {symbol}")
            rows = []
            for _, r in df.iterrows():
                day = normalize_date(r.get("date"))
                if not (start <= day <= end):
                    continue
                rows.append({
                    "date": day, "symbol": symbol,
                    "open": r.get("open"), "high": r.get("high"), "low": r.get("low"),
                    "close": r.get("close"), "pre_close": float("nan"),
                    "volume": r.get("volume", float("nan")), "amount": float("nan"),
                    "pct_chg": float("nan"), "turn": float("nan"),
                    "pe_ttm": float("nan"), "pb_mrq": float("nan"),
                    "is_st": False, "is_suspended": False, "adj_factor": 1.0,
                })
            if not rows:
                raise ProviderUnavailable(f"AKShare index history empty for {symbol}")
            return FetchResult(frame=normalize_daily_frame(rows, source=self.name, strict=False),
                               source=self.name)
        df = self._get_stock_hist(symbol, start, end)
        if df is None or df.empty:
            raise ProviderUnavailable(f"AKShare history empty for {symbol}")
        rows = []
        for _, r in df.iterrows():
            day = normalize_date(r.get("日期", r.get("date")))
            if not (start <= day <= end):
                continue
            rows.append({
                "date": day, "symbol": symbol,
                "open": r.get("开盘", r.get("open")),
                "high": r.get("最高", r.get("high")),
                "low": r.get("最低", r.get("low")),
                "close": r.get("收盘", r.get("close")),
                "pre_close": float("nan"),
                "volume": r.get("成交量", r.get("volume")),
                "amount": r.get("成交额", r.get("amount")),
                # AKShare hist returns percentage points already.
                "pct_chg": _float_or_nan(r.get("涨跌幅", r.get("pct_chg"))),
                "turn": _float_or_nan(r.get("换手率", r.get("turn"))),
                "pe_ttm": float("nan"), "pb_mrq": float("nan"),
                "is_st": False, "is_suspended": False, "adj_factor": 1.0,
            })
        if not rows:
            raise ProviderUnavailable(f"AKShare history no rows for {symbol} in range")
        return FetchResult(frame=normalize_daily_frame(rows, source=self.name, strict=False),
                           source=self.name)


def _tx_prefix(symbol: str) -> str:
    code, exch = symbol.split(".")
    return f"{exch.lower()}{code}"


class TencentSinaBulkDailyProvider(DailyBatchProvider):
    """History / backfill K-line provider (per-symbol ``fqkline/get`` qfq +
    Sina KLineData). Used for history backfill and ex-dividend full-range
    refresh, plus last-resort daily fallback. ``pct_chg`` is emitted in
    percentage points to match the local contract."""
    name = "tencent_bulk_kline"

    def __init__(self, symbols: Sequence[str] | None = None, *,
                 prefer_sina: bool = False):
        self.symbols = list(symbols) if symbols else None
        self.prefer_sina = prefer_sina
        self._history_offset_days = 25

    def _resolve_symbols(self, symbols: Sequence[str] | None) -> list[str]:
        if symbols is None:
            raw = list(self.symbols or []) or list(DEFAULT_REALTIME_POOL)
        else:
            raw = list(symbols)
        out: list[str] = []
        for s in raw:
            try:
                out.append(normalize_symbol(s))
            except Exception:
                continue
        return out

    def _tencent_kline_payload(self, symbol: str, start: str, end: str, count: int,
                               adjust: str = "qfq", timeout: float = 6.0):
        """Return ``(bars, is_st_or_None)`` from Tencent fqkline (also carries
        an embedded ``qt`` quote whose [1] is the live display name, e.g.
        ``*ST美丽`` for 000010.SZ, so history rows get a truthful is_st)."""
        tx = _tx_prefix(symbol)
        url = (
            f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?"
            f"param={tx},day,{start},{end},{count},{adjust}"
        )
        payload = _get_json(_direct_opener(), url, timeout=timeout,
                            referer="https://gu.qq.com/")
        block = (payload.get("data") or {}).get(tx) or {}
        bars = block.get(f"{adjust}day") or block.get("day") or []
        is_st = None
        qt = block.get("qt")
        if isinstance(qt, dict):
            quote = qt.get(tx)
            if isinstance(quote, list) and len(quote) > 1:
                is_st = is_st_from_name(str(quote[1]))
        return bars, is_st

    def _tencent_kline(self, symbol: str, start: str, end: str, count: int,
                       adjust: str = "qfq", timeout: float = 6.0) -> list[list]:
        bars, _ = self._tencent_kline_payload(symbol, start, end, count, adjust, timeout)
        return bars

    @staticmethod
    def _tencent_bars_to_rows(symbol: str, bars: list, start: str, end: str,
                             *, is_st: bool | None = None) -> list[dict]:
        """Convert raw ``[date, open, close, high, low, volume(lots), ...]``
        tuples into canonical rows whose ``date`` falls inside [start, end].
        """
        parsed: list[tuple[str, float, float, float, float, float]] = []
        for bar in bars:
            if not isinstance(bar, (list, tuple)) or len(bar) < 6:
                continue
            try:
                bday = normalize_date(bar[0])
            except Exception:
                continue
            try:
                o, c, h, l = float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4])
                vol_lots = float(bar[5])
            except (TypeError, ValueError):
                continue
            parsed.append((bday, o, c, h, l, vol_lots))
        rows: list[dict] = []
        for i, (bday, o, c, h, l, vol_lots) in enumerate(parsed):
            prev = parsed[i - 1][2] if i > 0 else math.nan
            pct = ((c - prev) / prev * 100.0) if (math.isfinite(prev) and prev > 0) else math.nan
            if not (start <= bday <= end):
                continue
            rows.append({
                "date": bday, "symbol": symbol,
                "open": o, "high": h, "low": l, "close": c,
                "pre_close": prev,
                "volume": vol_lots * 100.0 if math.isfinite(vol_lots) else math.nan,
                "amount": math.nan,
                "pct_chg": pct, "turn": math.nan,
                "pe_ttm": math.nan, "pb_mrq": math.nan,
                "is_st": bool(is_st) if is_st is not None else False,
                "is_suspended": bool(not math.isfinite(vol_lots) or vol_lots <= 0),
                "adj_factor": 1.0,
            })
        return rows

    def _sina_kline(self, symbol: str, end: str, lookback: int,
                    timeout: float = 6.0) -> list[dict]:
        tx = _tx_prefix(symbol)
        url = (
            "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            f"CN_MarketData.getKLineData?symbol={tx}&scale=240&ma=no&datalen={lookback}"
        )
        payload = _get_json(_direct_opener(), url, timeout=timeout,
                            referer="https://finance.sina.com.cn/")
        return payload if isinstance(payload, list) else []

    def fetch_history(self, symbol: str, start_date: str, end_date: str, *,
                      timeout: float = 20.0) -> FetchResult:
        """Pull qfq daily K-line for one symbol over [start_date, end_date].

        Returns bars converted to the local percentage-point contract; volume
        is shares (lots x100), amount/valuation fields are NaN when unavailable.
        ``pre_close`` / ``pct_chg`` need the previous bar, so the K-line window
        is widened backwards by ``count`` extra bars before the [start, end]
        filter is applied (a 1-day range still gets its prior close).
        """
        symbol = normalize_symbol(symbol)
        start = normalize_date(start_date)
        end = normalize_date(end_date)
        days_span = max(1, (pd.Timestamp(end) - pd.Timestamp(start)).days + 10)
        count = min(max(days_span + 30, 60), 800)
        buffer_days = max(days_span, 40)
        window_start = (
            pd.Timestamp(start) - pd.Timedelta(days=buffer_days)
        ).date().isoformat()
        attempts = [("tencent_bulk_kline", True),
                    ("sina_bulk_kline", False)]
        if self.prefer_sina:
            attempts.reverse()
        for name, use_tencent in attempts:
            try:
                if use_tencent:
                    bars, is_st = self._tencent_kline_payload(
                        symbol, window_start, end, count, "qfq", timeout=timeout)
                    raw = self._tencent_bars_to_rows(symbol, bars, start, end, is_st=is_st)
                else:
                    bars = self._sina_kline(symbol, end, count + 5, timeout=timeout)
                    raw = self._parse_sina_bars(symbol, bars, start, end)
            except Exception:
                raw = []
            if raw:
                return FetchResult(frame=normalize_daily_frame(raw, source=name, strict=False),
                                   source=name, metadata={"rows": len(raw)})
        raise ProviderUnavailable(f"no qfq history for {symbol} in {start}..{end}")

    def _tencent_bulk_frame_for(self, symbols: Sequence[str], trade_date: str,
                                timeout: float = 5.0) -> pd.DataFrame:
        day = normalize_date(trade_date)
        start = (pd.Timestamp(day) - pd.Timedelta(days=self._history_offset_days)).date().isoformat()
        rows: list[dict] = []
        for sym in symbols:
            try:
                bars, is_st = self._tencent_kline_payload(
                    sym, start, day, 30, "qfq", timeout=timeout)
                raw = self._tencent_bars_to_rows(sym, bars, day, day, is_st=is_st)
            except Exception:
                raw = []
            if raw:
                rows.append(raw[-1])
        if not rows:
            return pd.DataFrame()
        return normalize_daily_frame(rows, source="tencent_bulk_kline", strict=False)

    @staticmethod
    def _parse_sina_bars(symbol: str, bars: list, start: str, end: str) -> list[dict]:
        parsed: list[tuple[str, float, float, float, float, float]] = []
        for bar in bars:
            if not isinstance(bar, dict):
                continue
            try:
                bday = normalize_date(bar.get("day"))
            except Exception:
                continue
            if not (start <= bday <= end):
                continue
            try:
                o = float(bar.get("open")); h = float(bar.get("high"))
                l = float(bar.get("low")); c = float(bar.get("close"))
                vol = float(bar.get("volume"))
            except (TypeError, ValueError):
                continue
            parsed.append((bday, o, h, l, c, vol))
        rows: list[dict] = []
        for i, (bday, o, h, l, c, vol) in enumerate(parsed):
            prev = parsed[i - 1][4] if i > 0 else math.nan
            pct = ((c - prev) / prev * 100.0) if (math.isfinite(prev) and prev > 0) else math.nan
            rows.append({
                "date": bday, "symbol": symbol,
                "open": o, "high": h, "low": l, "close": c,
                "pre_close": prev,
                "volume": vol, "amount": math.nan,
                "pct_chg": pct, "turn": math.nan,
                "pe_ttm": math.nan, "pb_mrq": math.nan,
                "is_st": False, "is_suspended": bool(not math.isfinite(vol) or vol <= 0),
                "adj_factor": 1.0,
            })
        return rows

    def _tencent_bulk_frame_for(self, symbols: Sequence[str], trade_date: str,
                                timeout: float = 5.0) -> pd.DataFrame:
        day = normalize_date(trade_date)
        start = (pd.Timestamp(day) - pd.Timedelta(days=self._history_offset_days)).date().isoformat()
        rows: list[dict] = []
        for sym in symbols:
            try:
                bars = self._tencent_kline(sym, start, day, 30, "qfq", timeout=timeout)
                raw = self._tencent_bars_to_rows(sym, bars, day, day)
            except Exception:
                raw = []
            if raw:
                rows.append(raw[-1])
        if not rows:
            return pd.DataFrame()
        return normalize_daily_frame(rows, source="tencent_bulk_kline", strict=False)

    def _tencent_bulk_frame(self, symbols: Sequence[str] | None = None,
                            trade_date: str | None = None) -> pd.DataFrame:
        syms = self._resolve_symbols(symbols)
        day = normalize_date(trade_date) if trade_date else "9999-12-31"
        return self._tencent_bulk_frame_for(syms, day)

    def _sina_bulk_frame_for(self, symbols: Sequence[str], trade_date: str,
                             timeout: float = 5.0) -> pd.DataFrame:
        day = normalize_date(trade_date)
        rows: list[dict] = []
        for sym in symbols:
            try:
                bars = self._sina_kline(sym, day, 30, timeout=timeout)
                raw = self._parse_sina_bars(sym, bars, day, day)
            except Exception:
                raw = []
            if raw:
                rows.append(raw[-1])
        if not rows:
            return pd.DataFrame()
        return normalize_daily_frame(rows, source="sina_bulk_kline", strict=False)

    def fetch_daily(self, trade_date: str, symbols: Sequence[str] | None = None,
                    *, timeout: float = 10.0) -> FetchResult:
        day = normalize_date(trade_date)
        syms = self._resolve_symbols(symbols)
        warnings: list[str] = []
        attempts = (
            [("sina_bulk_kline", self._sina_bulk_frame_for),
             ("tencent_bulk_kline", lambda s, d: self._tencent_bulk_frame_for(s, d, timeout=timeout))]
            if self.prefer_sina
            else [("tencent_bulk_kline", lambda s, d: self._tencent_bulk_frame_for(s, d, timeout=timeout)),
                  ("sina_bulk_kline", self._sina_bulk_frame_for)]
        )
        for name, fn in attempts:
            try:
                df = fn(syms, day)
            except Exception as exc:
                warnings.append(f"{name}: {type(exc).__name__}: {exc}")
                continue
            if df is not None and not df.empty:
                return FetchResult(frame=df, source=name,
                                   warnings=tuple(warnings),
                                   metadata={"rows": len(df)})
            warnings.append(f"{name}: empty")
        return FetchResult(frame=_empty_frame(), source="none",
                           warnings=tuple(warnings))
