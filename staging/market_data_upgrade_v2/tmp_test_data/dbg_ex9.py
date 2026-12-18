import sys, math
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
loc = local.copy(); loc["date"] = loc["date"].astype(str); loc = loc.sort_values(["symbol", "date"])
cbs = {}
for sym, grp in loc.groupby("symbol"):
    pairs = []
    for d, c in zip(grp["date"].astype(str), grp["close"]):
        value = float(c)
        if math.isfinite(value) and value > 0:
            pairs.append((d, value))
    cbs[str(sym)] = pairs
print("CBS", cbs, file=sys.stderr)
row = incoming.iloc[0]
sym = str(row["symbol"]); day = str(row["date"])
prev = cbs.get(sym)[0][1]
pre = float(row.get("pre_close", math.nan))
print("ROW0", sym, day, "PREV", prev, "PRE", pre, "DEV", abs(pre - prev) / prev, file=sys.stderr)
print("ISINDEX", n.is_index_symbol(sym), file=sys.stderr)
