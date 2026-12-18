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
incoming = n.normalize_daily_frame([bar(date="2026-12-17", open=10.0, high=10.2, low=9.9, close=10.1, pre_close=100.0)], source="incoming")
loc = local.copy(); loc["date"] = loc["date"].astype(str); loc = loc.sort_values(["symbol", "date"])
prev_by_date = {}; last_close = {}
for sym, grp in loc.groupby("symbol"):
    dates = list(grp["date"].astype(str)); closes = list(grp["close"])
    for i, d in enumerate(dates):
        if i > 0: prev_by_date[(sym, d)] = float(closes[i - 1])
    last_close[sym] = float(closes[-1])
print("PREV", prev_by_date, "LAST", last_close)
for idx, row in incoming.iterrows():
    sym = str(row["symbol"]); day = str(row["date"])
    print("SYM", repr(sym), "DAY", repr(day), "ISINDEX", n.is_index_symbol(sym))
    pre = row.get("pre_close", math.nan)
    prev = prev_by_date.get((sym, day))
    print("prev1", prev)
    if prev is None: prev = last_close.get(sym)
    print("prev2", prev, "pre", pre, "types", type(prev), type(pre))
    if prev is None or not math.isfinite(float(prev)) or float(prev) <= 0: print("SKIP prev"); continue
    if pre is None or not math.isfinite(float(pre)) or float(pre) <= 0: print("SKIP pre", repr(pre)); continue
    print("DEV", abs(float(pre) - float(prev)) / float(prev))
