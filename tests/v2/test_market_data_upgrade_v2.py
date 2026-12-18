"""Offline unit tests for the isolated market data upgrade v2 package.

All network paths are mocked; no test touches data/v2.
"""
from __future__ import annotations

import math
import sys
from datetime import datetime
from pathlib import Path

import pytest
import pandas as pd

from src.v2.data_hub.providers.models import (  # noqa: E402
    BlacklistCircuitOpen, ExDividendDetected, QuoteSnapshot, ProviderError,
    ProviderTimeout,
)
from src.v2.data_hub.providers.normalizer import (  # noqa: E402
    SCHEMA_COLUMNS, normalize_daily_frame, validate_daily_frame,
    merge_and_detect_ex_dividend, normalize_symbol,
)
from src.v2.data_hub.providers.realtime import (  # noqa: E402
    RealtimeQuoteService, TencentQuoteProvider, SinaQuoteProvider,
)
from src.v2.data_hub.providers.daily_fast import AKShareEastMoneyDailyProvider  # noqa: E402
from src.v2.data_hub.providers.baostock_safe import BaoStockSafeClient  # noqa: E402
from src.v2.data_hub.providers.sync_engine import SyncEngine, _MemoryLocalStore  # noqa: E402


def _bar(symbol="600519.SH", date="2026-12-17", close=10.0, pre_close=9.9,
         is_suspended=False, is_st=False, **kw):
    row = {
        "date": date, "symbol": symbol, "open": 10.0, "high": 10.5,
        "low": 9.8, "close": close, "pre_close": pre_close,
        "volume": 1000.0, "amount": 10000.0, "pct_chg": 1.01,
        "turn": 0.5, "pe_ttm": 12.0, "pb_mrq": 1.2,
        "is_st": is_st, "is_suspended": is_suspended, "adj_factor": 1.0,
    }
    row.update(kw)
    return row


class _FakeProvider:
    name = "fake"

    def __init__(self, frame=None, exc=None):
        self.frame = frame
        self.exc = exc
        self.calls = 0

    def fetch_daily(self, trade_date, symbols=None, *, timeout=15.0):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        from src.v2.data_hub.providers.models import FetchResult
        return FetchResult(frame=self.frame, source=self.name)


# ---------------- Schema tests ----------------

def test_schema_exactly_16_columns_in_order():
    frame = normalize_daily_frame([_bar()], source="unit")
    assert list(frame.columns) == list(SCHEMA_COLUMNS)
    assert len(frame.columns) == 16
    validate_daily_frame(frame, source="unit")
    assert str(frame["date"].dtype) in ("string", "str")
    assert str(frame["symbol"].dtype) == "string"
    for col in ("open", "high", "low", "close", "pre_close", "volume", "amount",
                "pct_chg", "turn", "pe_ttm", "pb_mrq", "adj_factor"):
        assert str(frame[col].dtype) == "float64", col
    for col in ("is_st", "is_suspended"):
        assert str(frame[col].dtype) == "boolean", col


def test_schema_rejects_invalid_symbol_and_negative_numbers():
    bad = pd.DataFrame([_bar(symbol="12345.SH")])
    with pytest.raises(Exception):
        normalize_daily_frame(bad, source="unit")
    bad2 = pd.DataFrame([_bar(volume=-1.0)])
    with pytest.raises(Exception):
        validate_daily_frame(normalize_daily_frame([_bar(volume=-1.0)], strict=False), source="unit")


def test_unknown_missing_valuation_is_nan_not_zero():
    row = _bar(pe_ttm=float("nan"), pb_mrq=float("nan"))
    frame = normalize_daily_frame([row], source="unit")
    assert math.isnan(frame.at[0, "pe_ttm"])
    assert math.isnan(frame.at[0, "pb_mrq"])


# ---------------- Failover tests ----------------

def test_daily_chain_failover_on_timeout_disconnect():
    from src.v2.data_hub.providers.sync_engine import DailyFastChainProvider
    primary = _FakeProvider(exc=ProviderTimeout("primary timeout"))
    backup = _FakeProvider(frame=normalize_daily_frame([_bar()], source="backup"))
    chain = DailyFastChainProvider([primary, backup])
    res = chain.fetch_daily("2026-12-17", ["600519.SH"])
    assert res.fallback_used is True
    assert res.source == "fake"
    assert primary.calls == 1 and backup.calls == 1
    assert len(res.frame) == 1


def test_daily_chain_all_fail_returns_empty_with_warnings():
    from src.v2.data_hub.providers.sync_engine import DailyFastChainProvider
    p1 = _FakeProvider(exc=RuntimeError("RemoteDisconnected"))
    p2 = _FakeProvider(exc=ConnectionError("backup down"))
    chain = DailyFastChainProvider([p1, p2])
    res = chain.fetch_daily("2026-12-17", ["600519.SH"])
    assert res.frame.empty
    assert res.source == "none"
    assert any("RemoteDisconnected" in w for w in res.warnings)


def test_realtime_primary_failover_to_backup():
    class BadPrimary:
        name = "bad"
        def fetch_quotes(self, symbols, *, timeout=2.5):
            raise ProviderTimeout("primary timeout")

    class GoodBackup:
        name = "good"
        def fetch_quotes(self, symbols, *, timeout=2.5):
            return {s: QuoteSnapshot(symbol=s, name=s, latest_price=10.0, prev_close=9.8,
                                     open=9.9, high=10.2, low=9.7, pct_chg=2.04, volume=1.0,
                                     amount=10.0, turnover_rate=0.5, quote_time="2026-12-17 10:00:00",
                                     is_realtime=True, is_stale=False, source="good")
                    for s in symbols}

    svc = RealtimeQuoteService(primary=BadPrimary(), backup=GoodBackup(), ttl=60)
    quotes = svc.get(["600519.SH", "000001.SZ"])
    assert set(quotes) == {"600519.SH", "000001.SZ"}
    assert quotes["600519.SH"].source == "good"
    assert quotes["600519.SH"].is_realtime is True


# ---------------- Real-time cache & isolation tests ----------------

def test_realtime_ttl_cache_and_fields():
    calls = {"n": 0}

    class CountingProvider:
        name = "count"
        def fetch_quotes(self, symbols, *, timeout=2.5):
            calls["n"] += 1
            return {s: QuoteSnapshot(symbol=s, name="X", latest_price=10.0, prev_close=9.0,
                                     open=9.5, high=10.1, low=9.4, pct_chg=11.1, volume=100.0,
                                     amount=1000.0, turnover_rate=1.0,
                                     quote_time="2026-12-17 10:00:00", is_realtime=True,
                                     is_stale=False, source="count") for s in symbols}

    svc = RealtimeQuoteService(primary=CountingProvider(), backup=CountingProvider(), ttl=30)
    a = svc.get(["600519.SH"])
    b = svc.get(["600519.SH"])
    assert calls["n"] == 1
    assert a["600519.SH"].latest_price == b["600519.SH"].latest_price == 10.0
    field_names = set(a["600519.SH"].as_dict().keys())
    assert {"symbol", "name", "latest_price", "prev_close", "open", "high", "low",
            "pct_chg", "volume", "amount", "turnover_rate", "quote_time",
            "is_realtime", "is_stale", "source", "warning"} <= field_names


def test_realtime_never_touches_historical_store(tmp_path, monkeypatch):
    # Monkeypatch Store.write to explode if realtime path ever tried to persist.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.v2.data_hub import parquet_store
    def _forbidden(*args, **kwargs):
        raise AssertionError("realtime must never write history store")
    monkeypatch.setattr(parquet_store.Store, "write", _forbidden, raising=True)
    class P:
        name = "count"
        def fetch_quotes(self, symbols, *, timeout=2.5):
            return {s: QuoteSnapshot(symbol=s, name="X", latest_price=10.0, prev_close=9.8,
                                     open=9.9, high=10.1, low=9.7, pct_chg=2.0, volume=1.0,
                                     amount=2.0, turnover_rate=1.0,
                                     quote_time="2026-12-17 10:00:00", is_realtime=True,
                                     is_stale=False, source="count") for s in symbols}
    svc = RealtimeQuoteService(primary=P(), backup=P(), ttl=30)
    out = svc.get(["600519.SH"])
    assert out["600519.SH"].latest_price == 10.0
    # Contract-level: no persistent file was created by the service.
    assert not list(tmp_path.iterdir())


# ---------------- Ex-dividend interception tests ----------------

def test_ex_dividend_detected_and_prevented_from_clean_batch():
    local = normalize_daily_frame([_bar(date="2026-12-16", close=100.0, pre_close=99.0)], source="local")
    incoming = normalize_daily_frame([
        _bar(symbol="600519.SH", date="2026-12-17", open=10.0, high=10.2, low=9.9,
             close=10.1, pre_close=50.0),   # 50% deviation -> ex-dividend/split
        _bar(symbol="000001.SZ", date="2026-12-17", open=10.0, high=10.1, low=9.9,
             close=10.0, pre_close=10.0, volume=1000.0),    # normal
    ], source="incoming")
    clean, candidates, excluded = merge_and_detect_ex_dividend(incoming, local, threshold=0.005)
    assert [c["symbol"] for c in candidates] == ["600519.SH"]
    assert set(clean["symbol"]) == {"000001.SZ"}
    assert set(excluded["symbol"]) == {"600519.SH"}


def test_sync_engine_ex_dividend_targeted_retry_no_fake_crash():
    day = "2026-12-17"
    local = _MemoryLocalStore()
    local.upsert(normalize_daily_frame(
        [_bar(symbol="600519.SH", date="2026-12-16", close=100.0, pre_close=99.5)], source="local"))
    incoming = normalize_daily_frame([
        _bar(symbol="600519.SH", date=day, open=10.0, high=10.2, low=9.9, close=10.1, pre_close=50.0),
        _bar(symbol="000001.SZ", date=day, open=10.0, high=10.1, low=9.9, close=10.0, pre_close=10.0),
    ], source="primary")

    class HistProvider:
        name = "hist"
        def __init__(self): self.calls = 0
        def fetch_history(self, symbol, start_date, end_date, *, timeout=20.0):
            self.calls += 1
            from src.v2.data_hub.providers.models import FetchResult
            frame = normalize_daily_frame([
                _bar(symbol=symbol, date=day, open=10.0, high=10.1, low=9.9,
                     close=10.0, pre_close=10.0, adj_factor=1.0)
            ], source="hist")
            return FetchResult(frame=frame, source="hist")

    hist = HistProvider()
    provider = _FakeProvider(frame=incoming)
    engine = SyncEngine(provider=provider, history_provider=hist,
                        store_factory=lambda: local, index_store_factory=lambda: _MemoryLocalStore())
    stats = engine.sync(day, symbols=["600519.SH", "000001.SZ"])
    assert stats.ex_dividend_detected == ["600519.SH"]
    assert stats.ex_dividend_retried == ["600519.SH"]
    assert hist.calls == 1
    stored = local.read(end_date=day)
    # No fake crash row written: final close is refreshed 10.0, pre_close 10.0 -> pct 0
    row = stored.loc[stored["symbol"] == "600519.SH"].iloc[-1]
    assert row["close"] == 10.0 and row["pre_close"] == 10.0


# ---------------- BaoStock blacklist circuit tests ----------------

def test_baostock_blacklist_immediate_circuit_no_repeat_hammer():
    calls = {"login": 0, "query": 0}

    class Resp:
        error_code = "0"
        error_msg = ""

    def login():
        calls["login"] += 1
        r = Resp(); r.error_code = "0"; return r

    def query(**kwargs):
        calls["query"] += 1
        raise RuntimeError("黑名单用户，请与管理员联系")

    client = BaoStockSafeClient(workers=1, login_fn=login, query_fn=query,
                                logout_fn=lambda: None, throttle_sleep=0.0, jitter=0.0)
    with pytest.raises(BlacklistCircuitOpen):
        client.query_history("600519.SH", "2026-12-01", "2026-12-17")
    assert calls["query"] == 1
    assert client.circuit_open is True
    # Second call must fail fast without another query.
    with pytest.raises(BlacklistCircuitOpen):
        client.query_history("600519.SH", "2026-12-01", "2026-12-17")
    assert calls["query"] == 1
    assert "黑名单" in client.diagnosis["reason"]


def test_baostock_mandates_workers_one():
    with pytest.raises(ValueError):
        BaoStockSafeClient(workers=6)


def test_baostock_login_failures_open_circuit():
    calls = {"login": 0, "query": 0}

    class Resp:
        error_code = "1"
        error_msg = "login failed"

    def login():
        calls["login"] += 1
        return Resp()

    client = BaoStockSafeClient(workers=1, login_fn=login,
                                query_fn=lambda **k: (_ for _ in ()).throw(AssertionError("must not query")),
                                logout_fn=lambda: None, login_fail_threshold=2,
                                throttle_sleep=0.0, jitter=0.0)
    with pytest.raises(ProviderError):
        client.query_history("600519.SH", "2026-12-01", "2026-12-17")
    with pytest.raises(BlacklistCircuitOpen):
        client.query_history("600519.SH", "2026-12-01", "2026-12-17")
    assert calls["login"] == 2
    assert calls["query"] == 0


# ---------------- Guardian tests ----------------

def test_guardian_does_not_modify_src_or_data_v2():
    repo = Path(__file__).resolve().parents[2]
    for rel in ("src/v2/data_hub/fetcher.py", "scripts/v2_daily_pipeline.py"):
        assert (repo / rel).exists()
    # Guardian: staging package has no direct write open to data/v2 (only read-only
    # reference to src for test monkeypatch).
    from src.v2.data_hub import guardian as guard
    report = guard.check_providers(None)
    assert report["ok"] is True
    assert report["has_parallel_git_write"] is False


def test_latest_completed_trade_date_replaces_hour18_rule():
    engine = SyncEngine(provider=_FakeProvider(frame=normalize_daily_frame([], source="x")))
    # 2026-12-18 is Friday 02:40 -> before 15:15, should roll to Thursday 12-17.
    assert engine.latest_completed_trade_date(datetime(2026, 12, 18, 2, 40)) == "2026-12-17"
    # 15:14 still prior session; 15:15 -> same day.
    assert engine.latest_completed_trade_date(datetime(2026, 12, 17, 15, 14)) == "2026-12-16"
    assert engine.latest_completed_trade_date(datetime(2026, 12, 17, 15, 15)) == "2026-12-17"
    # Saturday rolls to Friday.
    assert engine.latest_completed_trade_date(datetime(2026, 12, 19, 10, 0)) == "2026-12-18"


def test_suspended_stock_never_marked_tradable():
    local = _MemoryLocalStore()
    frame = normalize_daily_frame([
        _bar(symbol="600519.SH", date="2026-12-17", close=10.0, volume=0.0,
             is_suspended=True),
    ], source="unit")
    engine = SyncEngine(provider=_FakeProvider(frame=frame),
                        store_factory=lambda: local, index_store_factory=lambda: _MemoryLocalStore())
    stats = engine.sync("2026-12-17", symbols=["600519.SH"])
    assert stats.suspended_written == 1
    row = local.read().iloc[0]
    assert bool(row["is_suspended"]) is True


# ---------------- Review round-2 regression tests ----------------

def _import_features_module():
    import importlib
    import sys
    repo_root = str(Path(__file__).resolve().parents[2])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import src.v2.alpha_engine.features as features
    return importlib.reload(features)


def test_tencent_bulk_snapshot_maps_all_16_columns():
    """qt.gtimg.cn raw field mapping: volume lots->shares, amount 10k->CNY,
    pct_chg/turn percentage points, pe_ttm f39, pb_mrq f46, is_st by name."""
    from src.v2.data_hub.providers.daily_fast import TencentQuoteBulkDailyProvider

    captured = {}

    def _mock_text(opener, url, *, timeout, referer="", encoding="gbk"):
        captured["url"] = url
        captured["referer"] = referer
        fields = ["0"] * 88
        fields[1] = "贵州茅台"
        fields[2] = "600519"
        fields[3] = "1512.00"
        fields[4] = "1514.02"
        fields[5] = "1508.00"
        fields[30] = "20261217161455"
        fields[32] = "-0.13"
        fields[33] = "1524.10"
        fields[34] = "1506.06"
        fields[35] = "x"
        fields[36] = "23910"       # lots
        fields[37] = "361660"      # 10k CNY
        fields[38] = "0.19"        # turn %
        fields[39] = "23.01"       # pe_ttm
        fields[46] = "6.97"        # pb_mrq
        return f'v_sh600519="{"~".join(fields)}";\n'

    import src.v2.data_hub.providers.daily_fast as df
    original = df._get_text
    df._get_text = _mock_text
    try:
        prov = TencentQuoteBulkDailyProvider(opener=object(), throttle=0.0, concurrency=1)
        res = prov.fetch_daily("2026-12-17", ["600519.SH"], timeout=3.0)
    finally:
        df._get_text = original
    assert "sh600519" in captured["url"]
    frame = res.frame
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["close"] == 1512.00
    assert row["volume"] == 23910 * 100.0
    assert row["amount"] == 361660 * 10000.0
    assert row["pct_chg"] == -0.13          # percentage points, not -0.0013
    assert row["turn"] == 0.19
    assert row["pe_ttm"] == 23.01
    assert row["pb_mrq"] == 6.97
    assert row["is_st"] is False or bool(row["is_st"]) is False
    assert row.isna().sum() == 0


def test_is_st_from_name_covers_st_starst_delist_and_normal():
    from src.v2.data_hub.providers.daily_fast import is_st_from_name
    assert is_st_from_name("ST康美") is True
    assert is_st_from_name("*ST华铁") is True
    assert is_st_from_name("退市海润") is True
    assert is_st_from_name("贵州茅台") is False
    assert is_st_from_name("") is False


def test_panel_active_not_zeroed_by_is_st_null_and_amount_nan():
    """Regression for blocking issue 1: features.Panel defaults missing is_st
    to True (drops as ST) and requires amount rolling 20d mean >= 5e7 (CNY).
    Our snapshot rows must keep is_st explicitly False, amount in CNY, and
    produce active=True."""
    features = _import_features_module()
    from src.v2.data_hub.providers.normalizer import normalize_daily_frame

    # features.Panel requires 60-session warm-up (close.shift(60)>0) plus the
    # 20-day rolling amount >= 5e7 CNY filter; build 67 real calendar dates.
    days = [f"2025-11-{d:02d}" for d in range(1, 31)] \
         + [f"2025-12-{d:02d}" for d in range(1, 32)] \
         + [f"2026-01-{d:02d}" for d in range(1, 7)]
    rows = []
    for i, day in enumerate(days):
        rows.append({
            "date": day, "symbol": "600519.SH",
            "open": 1500.0 + i, "high": 1520.0 + i, "low": 1490.0 + i,
            "close": 1510.0 + i, "pre_close": 1508.0 + i,
            "volume": 2_000_000.0, "amount": 3.6e9,   # 36亿 CNY
            "pct_chg": 0.13, "turn": 0.19,
            "pe_ttm": 23.01, "pb_mrq": 6.97,
            "is_st": False, "is_suspended": False, "adj_factor": 1.0,
        })
    bars = normalize_daily_frame(rows, source="unit")
    bench = pd.Series([4000.0 + i for i in range(len(days))],
                      index=pd.Index(days, dtype="string"), name="close")
    panel = features.Panel(bars, bench)
    # is_st must not be null-filled to True; amount must be positive CNY.
    assert bool(panel.st.loc[days[-1], "600519.SH"]) is False
    assert float(panel.amount.loc[days[-1], "600519.SH"]) == 3.6e9
    # After 20-day rolling + 60-session warm-up, last day must be active.
    assert bool(panel.active.loc[days[-1], "600519.SH"]) is True
    # Contrast: the OLD broken shape (is_st null) would drop the stock entirely.
    broken_rows = [dict(r, is_st=None) for r in rows]
    broken = normalize_daily_frame(broken_rows, source="unit")
    broken_panel = features.Panel(broken, bench)
    assert bool(broken_panel.active.to_numpy().any()) is False


def test_pct_chg_and_turn_percentage_point_contract():
    """Blocking issue 2: pct_chg/turn are percentage points everywhere and
    must NOT be divided by 100 (including |pct_chg| < 1%)."""
    frame = normalize_daily_frame([
        _bar(symbol="000001.SZ", pct_chg=0.71, turn=0.19, **{"_pct_in_percent": True}),
        _bar(symbol="000002.SZ", pct_chg=-2.795, turn=1.6673),
    ], source="unit")
    assert frame.loc[frame["symbol"] == "000001.SZ", "pct_chg"].iloc[0] == 0.71
    assert frame.loc[frame["symbol"] == "000002.SZ", "pct_chg"].iloc[0] == -2.795
    assert frame.loc[frame["symbol"] == "000001.SZ", "turn"].iloc[0] == 0.19
    # _pct_in_percent must be ignored (no /100), regardless of flag.
    assert frame.loc[frame["symbol"] == "000001.SZ", "pct_chg"].iloc[0] != 0.0071


def test_sync_engine_ex_dividend_refresh_full_history_range():
    """Blocking issue 3: ex-dividend refresh requests local_min_date..day
    (NOT day..day) and atomically replaces the whole symbol history."""
    day = "2026-12-17"
    local = _MemoryLocalStore()
    local.upsert(normalize_daily_frame([
        _bar(symbol="600519.SH", date="2026-12-15", close=100.0, pre_close=99.5),
        _bar(symbol="600519.SH", date="2026-12-16", close=100.5, pre_close=100.0),
    ], source="local"))
    local.upsert(normalize_daily_frame([
        _bar(symbol="000001.SZ", date="2026-12-16", close=10.0, pre_close=10.0),
    ], source="local"))
    incoming = normalize_daily_frame([
        _bar(symbol="600519.SH", date=day, open=10.0, high=10.2, low=9.9,
             close=10.1, pre_close=50.0),  # ex-dividend: 50% deviation
        _bar(symbol="000001.SZ", date=day, close=10.0, pre_close=10.0),
    ], source="primary")

    seen = {}

    class HistProvider:
        name = "hist"
        def fetch_history(self, symbol, start_date, end_date, *, timeout=20.0):
            seen["symbol"] = symbol
            seen["start_date"] = start_date
            seen["end_date"] = end_date
            from src.v2.data_hub.providers.models import FetchResult
            frame = normalize_daily_frame([
                _bar(symbol=symbol, date="2026-12-15", close=10.0, pre_close=10.0),
                _bar(symbol=symbol, date="2026-12-16", close=10.0, pre_close=10.0),
                _bar(symbol=symbol, date=day, close=10.0, pre_close=10.0),
            ], source="hist")
            return FetchResult(frame=frame, source="hist")

    hist = HistProvider()
    engine = SyncEngine(provider=_FakeProvider(frame=incoming), history_provider=hist,
                        store_factory=lambda: local, index_store_factory=lambda: _MemoryLocalStore())
    stats = engine.sync(day, symbols=["600519.SH", "000001.SZ"])
    assert stats.ex_dividend_detected == ["600519.SH"]
    assert stats.ex_dividend_retried == ["600519.SH"]
    assert stats.ex_dividend_unresolved == []
    # Full-history range request, not (day, day).
    assert seen["start_date"] == "2026-12-15" and seen["end_date"] == day
    assert stats.ex_dividend_refresh["600519.SH"]["requested_start"] == "2026-12-15"
    assert stats.ex_dividend_refresh["600519.SH"]["whole_symbol_replaced"] is True
    # Whole symbol history replaced atomically; old 100.0 rows gone, clean 3 rows.
    sym_rows = local.read()
    sym_rows = sym_rows.loc[sym_rows["symbol"] == "600519.SH"].sort_values("date")
    assert len(sym_rows) == 3
    assert set(sym_rows["close"]) == {10.0}


def test_sync_engine_ex_dividend_history_failure_never_writes_dirty_row():
    day = "2026-12-17"
    local = _MemoryLocalStore()
    local.upsert(normalize_daily_frame(
        [_bar(symbol="600519.SH", date="2026-12-16", close=100.0, pre_close=99.5)], source="local"))
    incoming = normalize_daily_frame([
        _bar(symbol="600519.SH", date=day, open=10.0, high=10.2, low=9.9,
             close=10.1, pre_close=50.0),
    ], source="primary")

    class FailingHist:
        name = "hist"
        def fetch_history(self, symbol, start_date, end_date, *, timeout=20.0):
            raise ProviderTimeout("history down")

    engine = SyncEngine(provider=_FakeProvider(frame=incoming), history_provider=FailingHist(),
                        store_factory=lambda: local, index_store_factory=lambda: _MemoryLocalStore())
    stats = engine.sync(day, symbols=["600519.SH"])
    assert stats.ex_dividend_detected == ["600519.SH"]
    assert stats.ex_dividend_unresolved == ["600519.SH"]
    assert stats.written == 0
    # The unadjusted same-day row must never be persisted.
    stored = local.read()
    assert len(stored) == 1 and stored["date"].iloc[0] == "2026-12-16"
