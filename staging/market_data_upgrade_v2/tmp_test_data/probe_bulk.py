import sys, traceback
sys.path.insert(0, r"D:\StockLens AI\StockLens AI\staging\market_data_upgrade_v2")
from providers.daily_fast import TencentSinaBulkDailyProvider
p = TencentSinaBulkDailyProvider()
print("resolve", p._resolve_symbols(["000001.SZ", "000002.SZ"]))
try:
    df = p._tencent_bulk_frame_for(["000001.SZ", "000002.SZ"], "2026-08-14", timeout=10.0)
    print("df", df.shape, df.to_dict("records"))
except Exception:
    traceback.print_exc()
r = p.fetch_daily("2026-08-14", ["000001.SZ", "000002.SZ"], timeout=10.0)
print("fetch", r.source, len(r.frame), r.warnings)
print(r.frame.head().to_dict("records"))
