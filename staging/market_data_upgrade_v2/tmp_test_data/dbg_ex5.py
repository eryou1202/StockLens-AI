import sys
sys.path.insert(0, "staging/market_data_upgrade_v2")
import providers.normalizer as n

def bar(symbol="600519.SH", date="2026-12-17", close=10.0, pre_close=9.9, **kw):
    row = dict(date=date, symbol=symbol, open=10.0, high=10.5, low=9.8, close=close,
               pre_close=pre_close, volume=1000.0, amount=10000.0, pct_chg=1.01,
               turn=0.5, pe_ttm=12.0, pb_mrq=1.2, is_st=False, is_suspended=False, adj_factor=1.0)
    row.update(kw)
    return row

local = n.normalize_daily_frame([bar(date="2026-12-16", close=100.0, pre_close=99.0)], source="local")
incoming = n.normalize_daily_frame([
    bar(date="2026-12-17", open=10.0, high=10.2, low=9.9, close=10.1, pre_close=100.0),
    bar(symbol="000001.SZ", date="2026-12-17", open=10.0, high=10.1, low=9.9, close=10.0, pre_close=10.0),
], source="incoming")
print("BEFORE", incoming[["symbol", "date", "pre_close"]].to_dict("records"))
res = n.merge_and_detect_ex_dividend(incoming, local, threshold=0.005)
print("CAND", res[1])
print("CLEAN", res[0][["symbol", "date"]].to_dict("records"))
