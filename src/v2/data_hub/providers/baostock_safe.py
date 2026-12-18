"""BaoStock safe adapter: low-frequency fallback only, workers=1 default.

Contains blacklist fast-circuit:
- detect blacklist / ban messages in any Baostock error;
- detect repeated login failures;
- open circuit immediately, stop retrying, surface a structured diagnostic;
- never spin retry against a banned IP.
"""
from __future__ import annotations

import random
import re
import threading
import time
from typing import Callable

import pandas as pd

from .base import DailyBatchProvider, HistoryProvider
from .models import (
    BlacklistCircuitOpen, FetchResult, ProviderError, ProviderTimeout,
)
from .normalizer import (
    normalize_daily_frame, normalize_date, normalize_symbol,
)

BLACKLIST_PATTERNS = (
    re.compile(r"黑名单", re.I),
    re.compile(r"blacklist", re.I),
    re.compile(r"请与管理员联系", re.I),
    re.compile(r"IP.*(?:封|禁|限制|block)", re.I),
    re.compile(r"访问频繁|频率过高|too\s+many\s+requests", re.I),
)
LOGIN_FAILURE_PATTERNS = (
    re.compile(r"login.*fail|登录失败|用户不存在|密码", re.I),
)

# Canonical 16-col mapping from BaoStock fields.
_BAO_NUMERIC = {
    "open": "open", "high": "high", "low": "low", "close": "close",
    "preclose": "pre_close", "volume": "volume", "amount": "amount",
    "pctChg": "pct_chg", "turn": "turn", "peTTM": "pe_ttm", "pbMRQ": "pb_mrq",
}
_BAO_STOCK_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg,turn,peTTM,pbMRQ,isST,tradestatus"


def _is_blacklist_error(message: str) -> bool:
    return any(p.search(message or "") for p in BLACKLIST_PATTERNS)


def _is_login_failure(message: str) -> bool:
    return any(p.search(message or "") for p in LOGIN_FAILURE_PATTERNS)


class BaoStockSafeClient:
    """Thin wrapper around baostock with strict single-worker + circuit breaker."""

    def __init__(
        self,
        *,
        workers: int = 1,
        max_failures: int = 2,
        login_fail_threshold: int = 2,
        throttle_sleep: float = 0.35,
        jitter: float = 0.1,
        login_fn: Callable | None = None,
        query_fn: Callable | None = None,
        logout_fn: Callable | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ):
        if workers != 1:
            raise ValueError("BaoStockSafeClient mandates workers=1 (no default concurrency)")
        if max_failures < 1 or login_fail_threshold < 1:
            raise ValueError("thresholds must be >= 1")
        if throttle_sleep < 0 or jitter < 0:
            raise ValueError("throttle parameters must be non-negative")
        self.workers = 1
        self.max_failures = max_failures
        self.login_fail_threshold = login_fail_threshold
        self.throttle_sleep = throttle_sleep
        self.jitter = jitter
        self._login_fn = login_fn
        self._query_fn = query_fn
        self._logout_fn = logout_fn
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._lock = threading.RLock()
        self._consecutive_failures = 0
        self._login_failures = 0
        self._circuit_open = False
        self._circuit_reason = ""
        self._last_request_at: float | None = None
        self._logged_in = False

        if query_fn is None:
            import baostock as bs
            self._bs = bs
            self._login_fn = self._login_fn or self._default_login
            self._query_fn = self._query_fn or self._default_query
            self._logout_fn = self._logout_fn or self._default_logout
        else:
            self._bs = None

    @property
    def circuit_open(self) -> bool:
        with self._lock:
            return self._circuit_open

    @property
    def diagnosis(self) -> dict:
        with self._lock:
            return {
                "circuit_open": self._circuit_open,
                "reason": self._circuit_reason,
                "consecutive_failures": self._consecutive_failures,
                "login_failures": self._login_failures,
            }

    def reset_circuit(self) -> None:
        with self._lock:
            self._circuit_open = False
            self._circuit_reason = ""
            self._consecutive_failures = 0
            self._login_failures = 0
            self._last_request_at = None
            self._logged_in = False

    def _open_circuit(self, reason: str) -> None:
        with self._lock:
            self._circuit_open = True
            self._circuit_reason = reason
        raise BlacklistCircuitOpen(f"BaoStock circuit opened: {reason}")

    @staticmethod
    def _default_login():
        import baostock as bs
        return bs.login()

    @staticmethod
    def _default_logout():
        import baostock as bs
        return bs.logout()

    @staticmethod
    def _default_query(**kwargs):
        import baostock as bs
        return bs.query_history_k_data_plus(**kwargs)

    def _throttle(self) -> None:
        if self.throttle_sleep <= 0:
            return
        now = self._clock()
        wait = self.throttle_sleep
        if self._last_request_at is not None:
            elapsed = now - self._last_request_at
            wait = max(0.0, self.throttle_sleep - elapsed)
        if self.jitter > 0:
            wait += random.uniform(0.0, self.jitter)
        if wait > 0:
            self._sleeper(wait)
        self._last_request_at = self._clock()

    def _ensure_login(self) -> None:
        with self._lock:
            if self._circuit_open:
                raise BlacklistCircuitOpen(f"BaoStock circuit opened: {self._circuit_reason}")
            if self._logged_in:
                return
        try:
            result = self._login_fn()
            code = str(getattr(result, "error_code", "0"))
            msg = str(getattr(result, "error_msg", "") or "")
        except Exception as exc:
            result, code, msg = None, "exception", str(exc)
        if code != "0":
            with self._lock:
                self._login_failures += 1
                self._consecutive_failures += 1
                reason = f"login failed: {code}: {msg}"
                if _is_blacklist_error(msg) or self._login_failures >= self.login_fail_threshold:
                    self._circuit_open = True
                    self._circuit_reason = reason
                    raise BlacklistCircuitOpen(f"BaoStock circuit opened: {reason}")
            raise ProviderError(reason)
        with self._lock:
            self._logged_in = True
            self._login_failures = 0
            self._consecutive_failures = 0

    def _record_response_error(self, msg: str) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if _is_blacklist_error(msg):
                self._circuit_open = True
                self._circuit_reason = msg
                raise BlacklistCircuitOpen(f"BaoStock blacklist circuit opened: {msg}")
            if self._consecutive_failures >= self.max_failures:
                self._circuit_open = True
                self._circuit_reason = f"{self._consecutive_failures} consecutive failures: {msg}"
                raise BlacklistCircuitOpen(f"BaoStock circuit opened: {self._circuit_reason}")
        raise ProviderError(msg or "BaoStock query failed")

    def query_history(
        self, symbol: str, start_date: str, end_date: str,
        *, is_index: bool = False, adjustflag: str = "3",
        timeout: float = 30.0,
    ) -> FetchResult:
        """Single symbol request. Always respects workers=1 & throttle."""
        symbol = normalize_symbol(symbol)
        start = normalize_date(start_date)
        end = normalize_date(end_date)
        if self.circuit_open:
            raise BlacklistCircuitOpen(f"BaoStock circuit opened: {self._circuit_reason}")
        self._ensure_login()
        self._throttle()
        if is_index:
            fields = _BAO_STOCK_FIELDS.split(",turn")[0]
        else:
            fields = _BAO_STOCK_FIELDS
        code = f"{symbol.split('.')[1].lower()}.{symbol.split('.')[0]}"
        t0 = self._clock()
        try:
            rs = self._query_fn(
                code=code, fields=fields, start_date=start, end_date=end,
                frequency="d", adjustflag=adjustflag,
            )
            rows = self._extract_rows(rs)
        except BlacklistCircuitOpen:
            raise
        except Exception as exc:
            self._record_response_error(str(exc))
            rows = []  # pragma: no cover
        elapsed_ms = (self._clock() - t0) * 1000.0
        if not rows:
            frame = normalize_daily_frame(pd.DataFrame(), source="baostock")
            return FetchResult(frame=frame, source="baostock", elapsed_ms=elapsed_ms)
        # Map baostock raw field names to canonical names.
        mapped = []
        for row in rows:
            item = {
                "date": row.get("date"), "symbol": symbol,
                "open": row.get("open"), "high": row.get("high"),
                "low": row.get("low"), "close": row.get("close"),
                "pre_close": row.get("preclose"), "volume": row.get("volume"),
                "amount": row.get("amount"), "pct_chg": row.get("pctChg"),
                "turn": row.get("turn"), "pe_ttm": row.get("peTTM"),
                "pb_mrq": row.get("pbMRQ"),
            }
            status = row.get("tradestatus")
            if status is not None and str(status).strip() != "":
                item["is_suspended"] = str(status).strip() == "0"
            else:
                item["is_suspended"] = None
            st = row.get("isST")
            if st is not None and str(st).strip() != "":
                item["is_st"] = str(st).strip() == "1"
            else:
                item["is_st"] = None
            item["adj_factor"] = 1.0 if not is_index and adjustflag in ("1", "2") else 1.0
            mapped.append(item)
        try:
            frame = normalize_daily_frame(mapped, source="baostock", strict=False)
        except Exception as exc:
            raise ProviderError(f"BaoStock payload invalid: {exc}") from exc
        with self._lock:
            self._consecutive_failures = 0
        return FetchResult(frame=frame, source="baostock", elapsed_ms=elapsed_ms)

    @staticmethod
    def _extract_rows(rs) -> list[dict]:
        code = str(getattr(rs, "error_code", "0"))
        msg = str(getattr(rs, "error_msg", "") or "")
        if code != "0":
            raise ProviderError(f"{code}: {msg}")
        rows: list[dict] = []
        if hasattr(rs, "next") and hasattr(rs, "get_row_data"):
            fields = list(getattr(rs, "fields", []))
            while True:
                has_more = rs.next()
                if not has_more:
                    break
                data = rs.get_row_data()
                rows.append(dict(zip(fields, data)))
            code = str(getattr(rs, "error_code", "0"))
            msg = str(getattr(rs, "error_msg", "") or "")
            if code != "0":
                raise ProviderError(f"{code}: {msg}")
        elif isinstance(rs, list):
            rows = [r for r in rs if isinstance(r, dict)]
        else:
            raise ProviderError(f"unrecognized BaoStock result object: {type(rs)}")
        return rows

    def logout(self) -> None:
        with self._lock:
            if not self._logged_in:
                return
            self._logged_in = False
        try:
            if self._logout_fn is not None:
                self._logout_fn()
        except Exception:
            pass


class BaoStockHistoryProvider(HistoryProvider):
    name = "baostock_safe"

    def __init__(self, client: BaoStockSafeClient | None = None, *, fallback_provider: HistoryProvider | None = None):
        self.client = client or BaoStockSafeClient(workers=1)
        self.fallback_provider = fallback_provider

    def fetch_history(self, symbol: str, start_date: str, end_date: str, *,
                      timeout: float = 20.0) -> FetchResult:
        symbol = normalize_symbol(symbol)
        is_index = symbol.startswith(("000300.", "000905.", "000001."))
        try:
            return self.client.query_history(symbol, start_date, end_date, is_index=is_index,
                                             timeout=timeout)
        except BlacklistCircuitOpen:
            if self.fallback_provider is not None:
                return self.fallback_provider.fetch_history(symbol, start_date, end_date, timeout=timeout)
            raise
        except ProviderError:
            if self.fallback_provider is not None:
                return self.fallback_provider.fetch_history(symbol, start_date, end_date, timeout=timeout)
            raise


class BaoStockDailyProvider(DailyBatchProvider):
    """Daily batch facade; still internally single-worker sequential.

    Exists for historical date backfill only, never for realtime quotes.
    """
    name = "baostock_safe"

    def __init__(self, client: BaoStockSafeClient | None = None):
        self.client = client or BaoStockSafeClient(workers=1)

    def fetch_daily(self, trade_date: str, symbols=None, *, timeout: float = 15.0) -> FetchResult:
        day = normalize_date(trade_date)
        syms = [normalize_symbol(s) for s in (symbols or [])]
        frames = []
        errors = []
        for sym in syms:
            try:
                res = self.client.query_history(sym, day, day, timeout=timeout)
                if not res.frame.empty:
                    frames.append(res.frame)
            except BlacklistCircuitOpen:
                raise
            except ProviderError as exc:
                errors.append(f"{sym}: {exc}")
        if not frames:
            return FetchResult(frame=normalize_daily_frame(pd.DataFrame(), source=self.name),
                               source=self.name, warnings=tuple(errors))
        frame = pd.concat(frames, ignore_index=True)
        return FetchResult(frame=frame, source=self.name, warnings=tuple(errors))
