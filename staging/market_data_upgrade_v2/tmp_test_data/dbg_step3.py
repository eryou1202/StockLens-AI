import sys
sys.path.insert(0, r"D:/StockLens AI/StockLens AI/staging/market_data_upgrade_v2")
import scripts.smoke_verify as sv
r = sv.step3_consistency()
print("source", r.get("new_source"), "err", r.get("new_error"), "warn", r.get("new_warnings"))
print("max_err", r.get("max_abs_error"))
print("bool", r.get("bool_match"))
print("nonnull", r.get("column_non_null_rate"))
for c in r.get("comparison", []):
    print(c["symbol"], c["abs_diff"])
