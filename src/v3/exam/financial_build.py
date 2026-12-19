"""Reproducible statement publication audit. Dates are ISO calendar dates."""
from collections import Counter,defaultdict
from datetime import date
from io import BytesIO
import json
import math

import pyarrow as pa
import pyarrow.parquet as pq

from . import pit
from .financial_sources import collect, ROOT, FIELDS, REFERENCE, save, safe, sha, encode
from .financials import next_day, track, QUARTERS, timeline
from .pit_sources import ROOT as PIT


def stamp(v):
    try:
        return date.fromisoformat(v[:10]).isoformat()
    except (ValueError,TypeError):
        return None


def number(v):
    return float(v) if isinstance(v,(int,float)) and math.isfinite(v) else None


def normalize(tables,calendar,listed):
    # Require identical publication dates in all three consolidated statements.
    concordance={}
    actual=defaultdict(set)
    for (s,d),bundle in tables.items():
        dates={stamp(row.get("NOTICE_DATE")) for row,_ in bundle.values()}
        if len(bundle)==3 and len(dates)==1 and None not in dates:
            ann=next(iter(dates))
            if ann>d and ann>=listed[s]["list_date"]:
                actual[s].add(ann)
                concordance[s,d]=ann
    for (s,d),bundle in sorted(tables.items()):
        if d[5:] not in QUARTERS:
            continue
        fields={k:v for row,_ in bundle.values() for k,v in row.items()}
        updates=[stamp(r.get("UPDATE_DATE")) for r,_ in bundle.values()]
        ann=concordance.get((s,d))
        version=max([ann,*updates]) if ann and all(updates) else None
        # A vendor update alone never serves as an announcement. Require a
        # corroborating same-issuer disclosure, even if that delays the factor.
        confirmed=version if version in actual[s] else None
        values={k:number(fields.get(k)) for k in ("TOTAL_ASSETS","TOTAL_EQUITY",
                "TOTAL_PARENT_EQUITY","PARENT_NETPROFIT","NETCASH_OPERATE")}
        yield dict(symbol=s,report_date=d,ann_date=ann,effective_date=next_day(calendar,ann),
            last_update=max(updates) if all(updates) else None,version_ann_date=confirmed,
            available_date=next_day(calendar,confirmed),complete=all(v is not None for v in values.values()),
            ocf=values["NETCASH_OPERATE"],total_assets=values["TOTAL_ASSETS"],
            net_assets=values["TOTAL_EQUITY"],parent_equity=values["TOTAL_PARENT_EQUITY"],
            parent_profit=values["PARENT_NETPROFIT"],
            **{k.lower()+"_sha256":bundle[k][1] if k in bundle else None for k in FIELDS})


def sectors(symbols,end,manifest):
    data=pit.safe(PIT/"industry_pit.parquet").read_bytes()
    if sha(data)!=manifest["files"]["industry_pit.parquet"]:
        raise ValueError("历史行业指纹不符")
    sectors={}
    for r in pq.ParquetFile(BytesIO(data)).read().to_pylist():
        if not r["is_static_fallback"] and r["published_date"]<r["effective_date"]<=end<=r["end_date"]:
            sectors[r["symbol"]]=track(r["industry"])
    return {s:sectors.get(s,"unknown") for s in symbols}


def audit(rows,symbols,start,end,listed,tracks):
    # Latest annual report is not due at December close. Q3 is the final
    # expected quarter for the sealed December snapshot.
    periods=[f"{y}-{q}" for y in range(int(start[:4])-4,int(end[:4])+1)
             for q in QUARTERS if f"{y}-{q}"<end]
    expected={(s,d) for s in symbols for d in periods
        if listed[s]["list_date"]<=d<=(listed[s]["delist_date"] or end)}
    received={(r["symbol"],r["report_date"]) for r in rows}
    scope=[r for r in rows if (r["symbol"],r["report_date"]) in expected]
    counts=Counter()
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["symbol"]].append(r)
    valid={s for s,rs in grouped.items() if any(d<=end and v for d,v in timeline(rs))}
    for r in scope:
        if not r["ann_date"]:
            counts["missing_or_disagree"]+=1
        elif not r["version_ann_date"]:
            counts["unverified_revision"]+=1
        elif not r["available_date"] or r["available_date"]>end:
            counts["outside_calendar"]+=1
        elif not r["complete"]:
            counts["missing_fields"]+=1
        else:
            counts["usable"]+=1
    verified=sum(bool(r["ann_date"]) for r in scope)
    return dict(start=start,end=end,universe=len(symbols),source_symbols=len(grouped),
        expected=len(expected),rows=len(rows),in_scope=len(scope),missing=sorted(expected-received),
        ann_verified=verified,ann_rate=verified/len(expected),version_status=counts,
        available_rate=counts["usable"]/len(expected),ttm_symbols=len(valid),
        without_ttm=sorted(set(symbols)-valid),tracks=Counter(tracks.values()),
        financial_symbols=[s for s in symbols if tracks[s]=="financial"],
        unverified=[[r["symbol"],r["report_date"]] for r in scope if not r["ann_date"]],
        method="公告日须三表一致，更新日期晚于公告时，还须对应同股另一份可核公告日期。两道门均推至次交易日，未核版本禁止用于打分。")


def render(a,manifest):
    tracks=a["tracks"]
    counts=a["version_status"]
    return f"""# PIT 财报质量与分轨核验

{a['start']} 至 {a['end']}，名单 {a['universe']} 只，收到 {a['source_symbols']} 只公司的历史报表。数据源为[东方财富数据中心](https://data.eastmoney.com/)合并资产负债表、利润表、现金流量表。{len(manifest['sources'])} 份原件的请求条件、时间与 SHA-256 见 financials_manifest.json。金额为人民币元。

|检查|结果|
|---|---:|
|期末动态行业，金融 / 非金融 / 未知|{tracks['financial']} / {tracks['nonfinancial']} / {tracks['unknown']}|
|在籍且报告期早于末日的公司季度格，含四年预热|{a['expected']}|
|实际收到 / 整格缺失|{a['in_scope']} / {len(a['missing'])}|
|三表公告日一致|{a['ann_verified']}，{a['ann_rate']:.2%}|
|公告缺失、分歧或缺表|{counts['missing_or_disagree']}|
|后续版本未获同日公告佐证|{counts['unverified_revision']}|
|版本可用日在窗口外或缺乏交易日历|{counts['outside_calendar']}|
|通过时间核验但字段不全|{counts['missing_fields']}|
|窗口末前已有完整可用版本|{counts['usable']}，{a['available_rate']:.2%}|
|窗口末前至少一次具备连续四季指标|{a['ttm_symbols']}|

{a['method']} ann_date 是原报告公告日，effective_date 是其后首个交易日。available_date 是当前数值版本通过复核后的最早可用交易日。只有后者进入计算。报告期截止日只用于季度归属。跨期修订可能造成约一年滞后，供应商未保留各次修订全文，三表日期同源，无法证明首发原值。未验证字段在原始层保留供审计。

按日使用动态行业。J 金融业免检，未知行业与资料不足保持原序。按累计值差分还原单季，以连续四季经营现金流之和除以期初期末总资产均值。单季归母净利润除以期初期末归母权益均值，四季标准差越小越稳定。按立项单变量约定，ROE 分位仅作诊断。只在净资产为正、报告期距当日不超过 550 天、同业至少 10 家时剔除现金流比率最低五分位。跨分位边界的并列值保留。只改变 A 防御排序，不评选冠军。

财报 Parquet SHA-256 为 `{manifest['parquet_sha256']}`。离线模式逐原件验证并重算四份文件，若与已封存文件不同则报错，绝不覆盖。
"""


def build(dataset,offline):
    ref,symbols,start,end,sources,tables=collect(dataset,offline)
    listed={v["symbol"]:v for v in ref["securities"]}
    rows=list(normalize(tables,ref["sessions"],listed))
    raw=pit.safe(PIT/"pit_manifest.json").read_bytes()
    manifest=json.loads(raw)
    if manifest["reference_sha256"]!=sha(REFERENCE.read_bytes()):
        raise ValueError("证券母表版本不一致")
    stats=audit(rows,symbols,start,end,listed,sectors(symbols,end,manifest))
    out=BytesIO()
    pq.write_table(pa.Table.from_pylist(rows),out,compression="zstd")
    data=out.getvalue()
    proof=dict(schema=1,dataset=dataset,symbols=symbols,reference_sha256=manifest["reference_sha256"],
               pit_sha256=sha(raw),parquet_sha256=sha(data),audit_sha256=sha(encode(stats)),sources=sources)
    root=ROOT if dataset=="pilot" else ROOT/"reference_universe"
    products={"pit_financials.parquet":data,"financials_audit.json":encode(stats),
              "financials_report.md":render(stats,proof).encode(),"financials_manifest.json":encode(proof)}
    for name,content in products.items():
        path=safe(root/name)
        if path.exists() and path.read_bytes()!=content:
            raise ValueError("已有版本不一致，拒绝覆盖 "+name)
    for name,content in products.items():
        if not (root/name).exists():
            save(root/name,content)
        print(name,sha(content))
