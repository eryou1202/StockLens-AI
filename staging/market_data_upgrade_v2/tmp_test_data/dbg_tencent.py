import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:/StockLens AI/StockLens AI/staging/market_data_upgrade_v2")
from providers.daily_fast import TencentQuoteBulkDailyProvider
import providers.daily_fast as df
fields = ["0"] * 88
fields[1] = "贵州茅台"; fields[2] = "600519"; fields[3] = "1512.00"; fields[4] = "1514.02"; fields[5] = "1508.00"
fields[30] = "20261217161455"; fields[32] = "-0.13"; fields[33] = "1524.10"; fields[34] = "1506.06"
fields[36] = "23910"; fields[37] = "361660"; fields[38] = "0.19"; fields[39] = "23.01"; fields[46] = "6.97"
text = "v_sh600519=\"" + "~".join(fields) + "\";\n"
df._get_text = lambda opener, url, **kw: text
prov = TencentQuoteBulkDailyProvider(opener=object(), throttle=0.0, concurrency=1)
res = prov.fetch_daily("2026-12-17", ["600519.SH"], timeout=3.0)
print("rows", len(res.frame), "warnings", res.warnings, "meta", res.metadata)
if len(res.frame): print(res.frame.iloc[0].to_dict())
