import json, sys
p = r"D:\StockLens AI\StockLens AI\staging\market_data_upgrade_v2\tmp_test_data\smoke_report.json"
rep = json.load(open(p, encoding="utf-8"))
print("started", rep["started_at"])
for st in rep["steps"]:
    name = st.get("step")
    if name == "realtime_snapshot":
        print("STEP", name, "elapsed_ms", st["elapsed_ms"], "returned", st["returned"], "/", st["requested"], "complete", st["complete"])
        for r in st["records"][:10]:
            print("  ", r["symbol"], r["name"], r["latest_price"], "src", r["source"], "stale", r["is_stale"], "t", r["quote_time"])
    elif name == "daily_batch":
        print("STEP", name, "source", st["source"], "fetch_elapsed_ms", st["fetch_elapsed_ms"], "total", st["rows_total"], "stock", st["stock_rows"], "index", st["index_rows"], "warnings", st["warnings"][:2])
        print("  sample", json.dumps(st["sample_rows"][:3], ensure_ascii=False))
        print("  validated", st.get("schema_validated_rows"))
        print("  index_snapshot", json.dumps(st.get("index_snapshot"), ensure_ascii=False)[:500])
    elif name == "consistency_10_stocks":
        print("STEP", name, "new_source", st.get("new_source"), "ms", st.get("new_elapsed_ms"), "new_warnings", st.get("new_warnings"), "error", st.get("new_error"))
        print("  max_err", st.get("max_abs_error"))
        for c in st.get("comparison", []):
            print("  ", c["symbol"], "local", c["local"], "new", c["new"])
