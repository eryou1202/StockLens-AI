import sys
sys.path.insert(0, "staging/market_data_upgrade_v2")
from providers.normalizer import normalize_daily_frame, merge_and_detect_ex_dividend
from providers.sync_engine import _MemoryLocalStore

def _bar(symbol="600519.SH", date="2026-12-17", close=10.0, pre_close=9.9, is_suspended=False, is_st=False, **kw):
    row = {"date": date, "symbol": symbol, "open": 10.0, "high": 10.5, "low": 9.8,
           "close": close, "pre_close": pre_close, "volume": 1000.0, "amount": 10000.0,
           "pct_chg": 1.01, "turn": 0.5, "pe_ttm": 12.0, "pb_mrq": 1.2,
           "is_st": is_st, "is_suspended": is_suspended, "adj_factor": 1.0}
    row.update(kw)
    return row

day = "2026-12-17"
local = _MemoryLocalStore()
local.upsert(normalize_daily_frame([_bar(symbol="600519.SH", date="2026-12-16", close=100.0, pre_close=99.5)], source="local"))
print("LOCAL STORE", file=sys.stderr)
print(local.read(), file=sys.stderr)
incoming = normalize_daily_frame([
    _bar(symbol="600519.SH", date=day, open=10.0, high=10.2, low=9.9, close=10.1, pre_close=50.0),
    _bar(symbol="000001.SZ", date=day, open=10.0, high=10.1, low=9.9, close=10.0, pre_close=10.0),
], source="primary")
print("INCOMING", incoming[["symbol", "pre_close"]].to_dict("records"), file=sys.stderr)
l = local.read(end_date=day)
print("LEN", len(l), "TYPE", type(l), file=sys.stderr)
print("CALL", merge_and_detect_ex_dividend(incoming, l, threshold=0.005)[1], file=sys.stderr)
l2 = local.read(end_date=day)
if len(l2):
    print("DATES", l2["date"].tolist(), file=sys.stderr)
    print("CLOSE", l2["close"].tolist(), file=sys.stderr)
