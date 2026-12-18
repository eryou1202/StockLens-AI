import sys
sys.path.insert(0, "staging/market_data_upgrade_v2")
from providers.normalizer import normalize_daily_frame
from providers.sync_engine import SyncEngine, _MemoryLocalStore
from providers.models import FetchResult

def _bar(symbol="600519.SH", date="2026-12-17", close=10.0, pre_close=9.9, is_suspended=False, is_st=False, **kw):
    row = {"date": date, "symbol": symbol, "open": 10.0, "high": 10.5, "low": 9.8,
           "close": close, "pre_close": pre_close, "volume": 1000.0, "amount": 10000.0,
           "pct_chg": 1.01, "turn": 0.5, "pe_ttm": 12.0, "pb_mrq": 1.2,
           "is_st": is_st, "is_suspended": is_suspended, "adj_factor": 1.0}
    row.update(kw)
    return row

class FakeProvider:
    name = "fake"
    def __init__(self, frame): self.frame = frame
    def fetch_daily(self, trade_date, symbols=None, *, timeout=15.0):
        return FetchResult(frame=self.frame, source=self.name)

class HistProvider:
    name = "hist"
    def __init__(self): self.calls = 0
    def fetch_history(self, symbol, start_date, end_date, *, timeout=20.0):
        self.calls += 1
        return FetchResult(frame=normalize_daily_frame([_bar(symbol=symbol, date=end_date, close=10.0, pre_close=10.0)], source="hist"), source="hist")

day = "2026-12-17"
local = _MemoryLocalStore()
local.upsert(normalize_daily_frame([_bar(symbol="600519.SH", date="2026-12-16", close=100.0, pre_close=99.5)], source="local"))
incoming = normalize_daily_frame([
    _bar(symbol="600519.SH", date=day, open=10.0, high=10.2, low=9.9, close=10.1, pre_close=50.0),
    _bar(symbol="000001.SZ", date=day, open=10.0, high=10.1, low=9.9, close=10.0, pre_close=10.0),
], source="primary")
eng = SyncEngine(provider=FakeProvider(incoming), history_provider=HistProvider(), store_factory=lambda: local, index_store_factory=lambda: _MemoryLocalStore())
stats = eng.sync(day, symbols=["600519.SH", "000001.SZ"])
print("STATS", stats.to_dict(), file=sys.stderr)
print("STORE", local.read().to_dict("records"), file=sys.stderr)
