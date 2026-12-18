import json, sys, time, traceback
sys.path.insert(0, r"D:\StockLens AI\StockLens AI\staging\market_data_upgrade_v2")
from providers.sync_engine import DailyFastChainProvider, SyncEngine, INDICES
import pandas as pd

sys.path.insert(0, r"D:\StockLens AI\StockLens AI\staging\market_data_upgrade_v2\providers")
from providers.normalizer import normalize_daily_frame, validate_daily_frame, merge_and_detect_ex_dividend

chain = DailyFastChainProvider()
print("chain:", [type(p).__name__ for p in chain.providers])
for label, syms in [("full", None), ("index_3", list(INDICES))]:
    t0 = time.monotonic()
    res = chain.fetch_daily("2026-12-17", syms, timeout=15.0)
    elapsed = (time.monotonic() - t0) * 1000
    print("==", label, "elapsed_ms", round(elapsed, 1), "source", res.source, "rows", len(res.frame), "warn", list(res.warnings)[:2], "fallback", res.fallback_used)
    if not res.frame.empty:
        print("cols", list(res.frame.columns))
        print("dtypes", {c: str(res.frame[c].dtype) for c in res.frame.columns})
        print(res.frame.head(3).to_dict("records"))
        try:
            validate_daily_frame(res.frame, source=res.source)
            print("validate OK")
        except Exception:
            traceback.print_exc()
        print("symbols", res.frame["symbol"].tolist()[:15])
