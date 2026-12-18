import json, sys, time
sys.path.insert(0, r"D:\StockLens AI\StockLens AI\staging\market_data_upgrade_v2")
sys.path.insert(0, r"D:\StockLens AI\StockLens AI\staging\market_data_upgrade_v2\providers")
import providers.daily_fast as dfm

sym = "000001.SZ"
t0 = time.monotonic()
try:
    p = dfm.TencentSinaBulkDailyProvider()
    print("symbols", p.symbols)
    print("resolved", p._resolve_symbols([sym]))
    rows = p._tencent_kline(sym, "2026-08-01", "2026-08-20", 30, "qfq", timeout=6.0)
    print("kline rows", len(rows), rows[:3])
    f = p._tencent_bulk_frame_for([sym], "2026-08-14", timeout=6.0)
    print("frame", f.shape, f.to_dict("records"))
    res = p.fetch_daily("2026-08-14", [sym], timeout=10.0)
    print("fetch_daily source", res.source, "rows", len(res.frame), "warn", res.warnings)
    print(res.frame.to_dict("records"))
except Exception as e:
    import traceback
    traceback.print_exc()
print("ms", round((time.monotonic() - t0) * 1000))
