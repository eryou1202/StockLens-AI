import json
p = r"D:/StockLens AI/StockLens AI/staging/market_data_upgrade_v2/tmp_test_data/smoke_report.json"
d = json.load(open(p, encoding="utf-8"))
for s in d["steps"]:
    step = s.get("step")
    if step == "consistent": pass
    print("===", step, "===")
    if step in ("realtime_snapshot",):
        print({k: s.get(k) for k in ("elapsed_ms","requested","returned","complete")})
    elif step == "daily_batch":
        print({k: s.get(k) for k in ("trade_date","source","fallback_used","fetch_elapsed_ms","rows_total","stock_rows","index_rows","complete_16_rows","warnings","schema_validated_rows")})
        print("nonnull", s.get("column_non_null_rate"))
        print("index_snapshot", {k: s.get("index_snapshot", {}).get(k) for k in ("elapsed_ms","requested","returned")})
    elif step == "benchmark_200":
        print({k: s.get(k) for k in ("trade_date","weekday","requested","received","elapsed_ms","per_symbol_ms","requests_per_50","extrapolated_5200_ms","extrapolated_5200_s","complete_16_rows","warnings","error")})
        print("nonnull", s.get("column_non_null_rate"))
    elif step == "consistency_10_stocks":
        print("error", s.get("error"), "new_error", s.get("new_error"))
        print({k: s.get(k) for k in ("local_date_max","new_source","new_elapsed_ms","new_warnings","bool_match")})
        print("max_err", s.get("max_abs_error"))
        print("nonnull", s.get("column_non_null_rate"))
        for r in s.get("comparison", []):
            print(r["symbol"], "diff", r["abs_diff"])
