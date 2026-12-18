import sys
sys.path.insert(0, r"D:/StockLens AI/StockLens AI/staging/market_data_upgrade_v2")
from providers.daily_fast import TencentSinaBulkDailyProvider
p = TencentSinaBulkDailyProvider()
print("fetch_history sig source...")
import inspect
src = inspect.getsource(p.fetch_history)
print(src)
try:
    h = p.fetch_history("000001.SZ", "2026-08-14", "2026-08-14", timeout=10.0)
    print("hist rows", len(h.frame), "source", h.source, "warnings", h.warnings)
    if len(h.frame): print(h.frame.to_dict("records"))
except Exception as e:
    import traceback; traceback.print_exc()
