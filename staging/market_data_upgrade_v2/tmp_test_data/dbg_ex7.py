import sys, math
sys.path.insert(0, "staging/market_data_upgrade_v2")
import providers.normalizer as n
from providers.normalizer import normalize_daily_frame

def bar(symbol="600519.SH", date="2026-12-17", close=10.0, pre_close=9.9, **kw):
    row = dict(date=date, symbol=symbol, open=10.0, high=10.5, low=9.8, close=close,
               pre_close=pre_close, volume=1000.0, amount=10000.0, pct_chg=1.01,
               turn=0.5, pe_ttm=12.0, pb_mrq=1.2, is_st=False, is_suspended=False, adj_factor=1.0)
    row.update(kw)
    return row

local = normalize_daily_frame([bar(date="2026-12-16", close=100.0, pre_close=99.0)], source="local")
incoming = normalize_daily_frame([
    bar(date="2026-12-17", open=10.0, high=10.2, low=9.9, close=10.1, pre_close=100.0),
    bar(symbol="000001.SZ", date="2026-12-17", open=10.0, high=10.1, low=9.9, close=10.0, pre_close=10.0),
], source="incoming")

# Execute exact function logic with traceback on each line
loc = local.copy()
loc["date"] = loc["date"].astype(str)
loc = loc.sort_values(["symbol", "date"])
closes_by_symbol = {}
for sym, grp in loc.groupby("symbol"):
    pairs = []
    for d, c in zip(grp["date"].astype(str), grp["close"]):
        try:
            value = float(c)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            pairs.append((d, value))
    closes_by_symbol[str(sym)] = pairs
print("CLOSES", closes_by_symbol, file=sys.stderr)
def _baseline_close(symbol_key, incoming_day):
    pairs = closes_by_symbol.get(symbol_key)
    print("PAIRS", symbol_key, pairs, file=sys.stderr)
    if not pairs: return None
    earlier = [value for d, value in pairs if d < incoming_day]
    print("EARLIER", earlier, file=sys.stderr)
    if earlier: return earlier[-1]
    same_day = [i for i, (d, _) in enumerate(pairs) if d == incoming_day]
    if same_day and same_day[0] > 0: return pairs[same_day[0] - 1][1]
    return pairs[-1][1]

threshold = 0.005
candidates = []
keep_mask = [True] * len(incoming)
for idx, row in incoming.iterrows():
    sym = str(row["symbol"]); day = str(row["date"])
    print("ROW", idx, sym, day, "index?", n.is_index_symbol(sym), file=sys.stderr)
    if n.is_index_symbol(sym): continue
    pre_raw = row.get("pre_close", math.nan)
    prev = _baseline_close(sym, day)
    print("PREV", prev, "PRE", pre_raw, file=sys.stderr)
    if prev is None: continue
    pre = float(pre_raw)
    if not math.isfinite(pre) or pre <= 0: continue
    dev = abs(pre - float(prev)) / float(prev)
    print("DEV", dev, file=sys.stderr)
    if dev > threshold:
        candidates.append({"symbol": sym})
        keep_mask[idx] = False
print("CAND", candidates, file=sys.stderr)
print("ACTUAL", n.merge_and_detect_ex_dividend(incoming, local, threshold=0.005)[1], file=sys.stderr)
