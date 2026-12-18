"""Archive display only, no dated industry evidence is inferred from these tags."""
import json
from .symbol_registry import Registry
from .parquet_store import ROOT

# Reviewed against the issuer name and business scope in Eastmoney F10.
BUSINESS = {
    "钢铁冶炼及压延":"600001 600102 600357 000569","石油化工":"600002 000618 000763 000866",
    "高速公路运营":"600003","农业化工":"600181","铝冶炼与加工":"600205 600296 600472",
    "土木工程":"600263","水泥制造":"600553","航空运输":"600591","医药投资":"600607",
    "输配电工程":"600627","商贸零售":"600631 600632","锅炉设备":"600786","产业投资":"600840",
    "医药制造":"600842","汽车及零部件":"600991 000549","油气开采":"000406 000817 000956",
    "综合农业开发":"000508","基础化工":"000515 000578","通信设备":"000542"
}


def apply():
    reg=Registry()
    records=json.loads((ROOT/"meta/archive_industry.json").read_text("utf8"))
    derived={code:name for name,codes in BUSINESS.items() for code in codes.split()}
    for sym,info in records.items():
        row=reg.rows[sym]
        if row["status"]!="delisted": continue
        raw=info.get("sszjhhy")
        if raw and raw!="--":
            row.update(industry=raw.split("-")[-1],industry_source="东方财富F10·证监会行业")
        elif info.get("jyfw") and sym[:6] in derived:
            row.update(industry=derived[sym[:6]],industry_source="东方财富F10·按经营范围归类（仅展示）")
    reg.save()
    print("Unknown",sum(r["industry"]=="Unknown" for r in reg.rows.values()))


if __name__=="__main__": apply()
