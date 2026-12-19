"""Low-frequency, content-addressed public statement snapshots. No price collector."""
from datetime import datetime, timezone
from pathlib import Path
import json
import time
from uuid import uuid4

import requests

from .pit_sources import HOME, REFERENCE, sha

ROOT=HOME/"data/v3_research/pit_financials"
API="https://datacenter-web.eastmoney.com/api/data/v1/get"
FIELDS={"GBALANCE":"TOTAL_ASSETS,TOTAL_EQUITY,TOTAL_PARENT_EQUITY",
        "GCASHFLOW":"NETCASH_OPERATE","GINCOME":"PARENT_NETPROFIT"}
COMMON="SECUCODE,REPORT_DATE,NOTICE_DATE,UPDATE_DATE,CURRENCY"


def directory(value):
    if HOME/Path(value)!=ROOT:
        raise ValueError("只允许 data/v3_research/pit_financials")
    return safe(ROOT)


def safe(path):
    if not path.is_relative_to(ROOT) or ".." in path.parts:
        raise ValueError("越界路径")
    cur=HOME
    for part in path.relative_to(HOME).parts:
        cur/=part
        if cur.is_symlink() or cur.is_junction():
            raise ValueError("禁止目录重定向")
    return path


def encode(data):
    return (json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n").encode()


def save(path,data):
    safe(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(uuid4().hex+".tmp")
    with tmp.open("xb") as f:
        f.write(data if isinstance(data,bytes) else encode(data))
    tmp.replace(path)


def scope(dataset,ref):
    if dataset=="pilot":
        from .data import load
        p=load("pilot")
        if len(p.symbols)!=120:
            raise ValueError("试采名单数量异常")
        return sorted(p.symbols),p.days[0],p.days[-1]
    if dataset=="full":
        # Future expansion uses the independent reference only.
        return sorted(v["symbol"] for v in ref["securities"]),ref["sessions"][0],ref["sessions"][-1]
    raise ValueError(dataset)


def queries(symbols,start,end,lifecycle=None):
    # One batch covers at most 12 issuers x 24 periods. Always filter by pilot codes.
    for year in range(int(start[:4])-4,int(end[:4])+1,6):
        stop=min(end,str(year+5)+"-12-31")
        names=symbols
        if lifecycle is not None:
            names=[s for s in symbols if lifecycle[s]["list_date"]<=stop and
                   (lifecycle[s]["delist_date"] or stop)>=str(year)+"-01-01"]
        for i in range(0,len(names),12):
            group=names[i:i+12]
            ids=",".join('"'+s[:6]+'"' for s in group)
            condition=f"""(SECURITY_CODE in ({ids}))(REPORT_DATE>='{year}-01-01')(REPORT_DATE<='{stop}')"""
            for k,fields in FIELDS.items():
                params=dict(reportName="RPT_F10_FINANCE_"+k,columns=COMMON+","+fields,
                            filter=condition,pageSize=500,source="WEB",client="WEB")
                yield group,k,params


def unpack(raw,group):
    obj=json.loads(raw)
    result=obj.get("result")
    if not result or result["pages"]!=1 or len(result["data"])!=result["count"]:
        raise ValueError("空包或分页不完整 "+str(obj.get("message","")))
    if any(r["SECUCODE"] not in group or r["CURRENCY"]!="CNY" for r in result["data"]):
        raise ValueError("名单或单位不一致")
    return result["data"]


def collect(dataset,offline=False):
    ref=json.loads(REFERENCE.read_bytes())
    symbols,start,end=scope(dataset,ref)
    receipts={}
    tables={}
    last=0.
    lifecycle={r["symbol"]:r for r in ref["securities"]} if dataset=="full" else None
    with requests.Session() as session:
        for n,(group,key,params) in enumerate(queries(symbols,start,end,lifecycle),1):
            tag=sha(encode(params))
            receipt=safe(ROOT/"raw"/(tag+".json"))
            if receipt.exists():
                meta=json.loads(receipt.read_bytes())
                raw=safe(ROOT/"raw"/(meta["sha256"]+".bin")).read_bytes()
                if meta["params"]!=params or meta["url"]!=API or sha(raw)!=meta["sha256"]:
                    raise ValueError("原件哈希不符 "+tag)
                rows=unpack(raw,group)
            else:
                if offline:
                    raise FileNotFoundError(tag)
                for attempt in range(3):
                    time.sleep(max(0,1.6+last-time.monotonic()))
                    last=time.monotonic()
                    try:
                        resp=session.get(API,params=params,timeout=(7,25))
                        resp.raise_for_status()
                        raw=resp.content
                        rows=unpack(raw,group)
                        break
                    except (requests.Timeout,requests.ConnectionError,requests.HTTPError) as e:
                        if attempt==2 or e.response is not None and e.response.status_code<500:
                            raise
                        time.sleep(3**(attempt+1))
                meta=dict(url=API,params=params,sha256=sha(raw),count=len(rows),
                          fetched_at=datetime.now(timezone.utc).isoformat())
                save(ROOT/"raw"/(meta["sha256"]+".bin"),raw)
                save(receipt,meta)
                print(n,key,len(rows),flush=True)
            receipts[tag]=meta
            for row in rows:
                loc=(row["SECUCODE"],row["REPORT_DATE"][:10])
                bucket=tables.setdefault(loc,{})
                if key in bucket:
                    raise ValueError("重复报表 "+str(loc))
                bucket[key]=(row,meta["sha256"])
    return ref,symbols,start,end,receipts,tables
