import sys, time
sys.path.insert(0, r"D:/StockLens AI/StockLens AI/staging/market_data_upgrade_v2")
from providers.daily_fast import TencentSinaBulkDailyProvider
p = TencentSinaBulkDailyProvider()
print("has _tencent_bars_to_rows", hasattr(p, "_tencent_bars_to_rows"))
print("has _parse_tencent_bars", hasattr(p, "_parse_tencent_bars"))
bars = p._tencent_kline("000001.SZ", "2026-08-11", "2026-08-14", 30, "qfq", timeout=6.0)
print("bars", bars)
try:
    rows = p._tencent_bars_to_rows("000001.SZ", bars, "2026-08-14", "2026-08-14")
    print("rows", rows)
except Exception as e:
    import traceback; traceback.print_exc()
