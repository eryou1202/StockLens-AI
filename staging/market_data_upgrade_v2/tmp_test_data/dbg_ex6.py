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
# manually step through exact logic
import math
import pandas as pd
loc = local.copy(); loc["date"] = loc["date"].astype(str); loc = loc.sort_values(["symbol", "date"])
cb = {}
for sym, grp in loc.groupby("symbol"):
    pairs = []
    for d, c in zip(grp["date"].astype(str), grp["close"]):
        try: v = float(c)
        except: continue
        if math.isfinite(v) and v > 0: pairs.append((d, v))
    cb[str(sym)] = pairs
print("CB", cb)
def base(sym, day):
    pairs = cb.get(sym)
    print("PAIRS", sym, pairs)
    if not pairs: return None
    earlier = [v for d, v in pairs if d < day]
    print("EARLIER", earlier)
    if earlier: return earlier[-1]
    same = [i for i, (d, _) in enumerate(pairs) if d == day]
    if same and same[0] > 0: return pairs[same[0] - 1][1]
    return pairs[-1][1]
for idx, row in incoming.iterrows():
    sym = str(row["symbol"]); day = str(row["date"])
    print("ITER", idx, repr(sym), repr(day), n.is_index_symbol(sym))
    pre_raw = row.get("pre_close", math.nan)
    prev = base(sym, day)
    print("PREV", prev, "PRE_RAW", pre_raw, type(pre_raw))
