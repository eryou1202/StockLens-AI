"""Statement version timing, quarterly reconstruction and the opt-in defense filter."""
from bisect import bisect_right
from collections import Counter,defaultdict
from datetime import date
from io import BytesIO
import json
import statistics

import numpy as np
import pyarrow.parquet as pq

from .financial_sources import directory, safe, sha

QUARTERS=("03-31","06-30","09-30","12-31")


def quarter(d):
    return 4*int(d[:4])+QUARTERS.index(d[5:])


def next_day(calendar,ann):
    if not ann or ann<calendar[0]:
        return None
    i=bisect_right(calendar,ann)
    return calendar[i] if i<len(calendar) else None


def track(industry):
    code=(industry or "").split(" ")[0]
    if code=="J":
        return "financial"
    return "nonfinancial" if len(code)==1 and code in "ABCDEFGHIJKLMNOPQRS" else "unknown"


def metrics(visible):
    """Four consecutive single quarters. No skip-back when a required leg is absent."""
    if not visible:
        return None
    q=max(visible)
    rows=[visible.get(k) for k in range(q-4,q+1)]
    if any(r is None or not r["total_assets"] or r["total_assets"]<=0 for r in rows):
        return None
    if not rows[-1]["net_assets"] or rows[-1]["net_assets"]<=0:
        return None
    def delta(i,key):
        curr=rows[i][key]
        before=0. if quarter(rows[i]["report_date"])%4==0 else rows[i-1][key]
        return curr-before if curr is not None and before is not None else None
    flows=[delta(i,"ocf") for i in range(1,5)]
    if None in flows:
        return None
    returns=[]
    for i in range(1,5):
        profit=delta(i,"parent_profit")
        balances=[r["parent_equity"] for r in rows[i-1:i+1]]
        if profit is not None and all(x and x>0 for x in balances):
            returns.append(profit/statistics.mean(balances))
    avg=(rows[0]["total_assets"]+rows[-1]["total_assets"])/2
    return dict(report_date=rows[-1]["report_date"],ann_date=max(r["ann_date"] for r in rows),
                effective_date=max(r["effective_date"] for r in rows),
                ocf_ttm=sum(flows),average_assets=avg,ocf_ratio=sum(flows)/avg,
                roe_std=statistics.pstdev(returns) if len(returns)==4 else None)


def timeline(rows):
    visible={}
    events=defaultdict(list)
    for r in rows:
        if r["ann_date"] and r["effective_date"]:
            if not r["report_date"]<r["ann_date"]<r["effective_date"]:
                raise ValueError("非法报告期或披露时间")
            available=r.get("available_date",r["effective_date"])
            if not available:
                continue
            if available<r["effective_date"]:
                raise ValueError("版本可用日期越界")
            events[available].append(dict(r,effective_date=available))
    for day in sorted(events):
        for r in events[day]:
            visible[quarter(r["report_date"])]=r
        yield day,metrics(visible)


def rank_group(members):
    """Bottom quintile of comparable peers. Never resolve boundary ties by ticker."""
    n=len(members)
    if n<10:
        return {}
    flows=sorted(x["ocf_ratio"] for x in members.values())
    vols=sorted(-x["roe_std"] for x in members.values() if x["roe_std"] is not None)
    out={}
    for s,x in members.items():
        pos=bisect_right(flows,x["ocf_ratio"])
        stability=None
        if x["roe_std"] is not None and len(vols)>=10:
            stability=bisect_right(vols,-x["roe_std"])/len(vols)
        out[s]=dict(**x,peers=n,ocf_percentile=pos/n,roe_stability_percentile=stability,
                    excluded=pos<=n//5)
    return out


def screening(p,mask,rows,record=None):
    series=defaultdict(list)
    for row in rows:
        if row["symbol"] in p.ids:
            series[row["symbol"]].append(row)
    events=sorted((day,s,value) for s,rs in series.items() for day,value in timeline(rs))
    active={}
    cursor=0
    reject=np.zeros_like(mask,dtype=bool)
    stats=Counter()
    for t,day in enumerate(p.days):
        while cursor<len(events) and events[cursor][0]<=day:
            _,s,value=events[cursor]
            active[s]=value
            cursor+=1
        peers=defaultdict(dict)
        today=date.fromisoformat(day)
        for j in np.flatnonzero(mask[t]):
            s=p.symbols[j]
            sector=p.sector.get((t,s))
            lane=track(sector)
            stats[lane]+=1
            if lane!="nonfinancial":
                continue
            item=active.get(s)
            if not item:
                stats["missing"]+=1
                continue
            if (today-date.fromisoformat(item["report_date"])).days>550:
                stats["stale"]+=1
                continue
            peers[sector][s]=item
        for industry,items in peers.items():
            ranked=rank_group(items)
            if not ranked:
                stats["thin"]+=len(items)
            for s,detail in ranked.items():
                reject[t,p.ids[s]]=detail["excluded"]
                stats["ranked"]+=1
                stats["excluded"]+=int(detail["excluded"])
                stats["roe_ranked"]+=int(detail["roe_stability_percentile"] is not None)
                if record:
                    record(dict(day=day,symbol=s,industry=industry,**detail))
    return reject,dict(stats)


def attach(panel,folder,record):
    p=panel.p
    root=directory(folder)
    if p.quality["dataset"]!="pilot":
        root=safe(root/"reference_universe")
    manifest=safe(root/"financials_manifest.json").read_bytes()
    proof=json.loads(manifest)
    if (proof["schema"]!=1 or proof["dataset"]!=p.quality["dataset"]
            or proof["pit_sha256"]!=p.quality["pit_meta"]["manifest_sha256"]
            or proof["symbols"]!=sorted(p.symbols)):
        raise ValueError("财报与样本或行业版本不一致")
    raw=safe(root/"pit_financials.parquet").read_bytes()
    if sha(raw)!=proof["parquet_sha256"]:
        raise ValueError("财报文件指纹不一致")
    table=pq.ParquetFile(BytesIO(raw))
    rows=(x for batch in table.iter_batches() for x in batch.to_pylist())
    p.cashflow_reject,stats=screening(p,panel.mask,rows,record)
    return dict(manifest_sha256=sha(manifest),counts=stats,
                rule="只剔除 A 防御桶中同业现金流质量最低五分位，同行至少 10 家；金融、未知及资料不足不罚。ROE 仅诊断。")
