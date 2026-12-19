"""Exchange suspension evidence, independent of price availability. Endpoints are inclusive."""
from bisect import bisect_left, bisect_right
from collections import defaultdict, Counter
from datetime import date
from hashlib import sha256
import io
import json


def iso(value):
    return date.fromisoformat(value[:10]).isoformat()


def shanghai(row):
    if row["type"]!="LXTP" and (row["type"]!="LSTP" or row["stopTime"]!="WH"):
        return None
    if not row.get("endStopDate"):
        return None
    return row["productCode"]+".SH",iso(row["startStopDate"]),iso(row["endStopDate"])


def shenzhen(rows,days,filing=False):
    pending={}
    for i,r in reversed(list(enumerate(rows,2))):
        code=str(r["证券代码"])+".SZ"
        tag=r["停牌期限"]
        start=r.get("停牌时间") or ""
        end=r.get("复牌时间") or ""
        if tag=="1天" and start.endswith("开市"):
            yield code,iso(start),iso(start),str(i)
        elif tag=="停牌":
            pending.pop(code,None)
            if start.endswith("开市") or start.endswith("13:00:00"):
                a=iso(start)
                if not start.endswith("开市"):
                    idx=bisect_right(days,a)
                    if idx==len(days):
                        continue
                    a=days[idx]
                pending[code]=a,i
        elif tag=="取消停牌":
            # 2018-048 records an intraday start at 13:00 on May 28.
            if filing and code=="300131.SZ" and end=="2018-10-10 开市":
                pending[code]="2018-05-29","cninfo-2018-048"
            if code not in pending:
                continue
            a,k=pending.pop(code)
            if end.endswith("开市") and bisect_left(days,iso(end))>0:
                b=days[bisect_left(days,iso(end))-1]
                if a<=b:
                    yield code,a,b,f"{k}/{i}"


def load(root,ref):
    """Replay raw public records. Never accept a caller-supplied list of gaps as halts."""
    folder=root/"repair_cache"/"tier1"
    sources={}
    hits={}
    if not ref or not folder.is_dir():
        return hits,sources
    days=ref["sessions"]
    master={r["symbol"]:r for r in ref["securities"]}
    def add(sym,a,b,loc):
        x=master.get(sym)
        if not x or a>b:
            return
        lo=max(a,x["list_date"])
        hi=min(b,x["delist_date"] or days[-1])
        for d in days[bisect_left(days,lo):bisect_right(days,hi)]:
            hits.setdefault((sym,d),loc)
    for feed in ("sse","szse","em"):
        for path in sorted((folder/feed).glob("*.json")):
            if path.resolve()!=path.absolute():
                raise ValueError("redirected halt source")
            meta=json.loads(path.read_bytes())
            source=feed+"/"+path.stem
            base={"sse":"https://query.sse.com.cn/commonSoaQuery.do?",
                  "szse":"https://www.szse.cn/api/report/ShowReport?",
                  "em":"https://datacenter-web.eastmoney.com/api/data/v1/get?"}[feed]
            if not meta["url"].startswith(base):
                raise ValueError("停牌来源不符")
            raw=path.parent/(meta["sha256"]+".bin")
            if raw.resolve()!=raw.absolute():
                raise ValueError("redirected halt response")
            body=raw.read_bytes()
            if sha256(body).hexdigest()!=meta["sha256"]:
                raise ValueError("停牌原件哈希异常")
            sources[source]=meta["sha256"]
            if feed=="sse":
                for n,row in enumerate(json.loads(body)["pageHelp"]["data"]):
                    span=shanghai(row)
                    if span:
                        add(*span,f"{source}#{n}")
            elif feed=="szse":
                import openpyxl
                book=openpyxl.load_workbook(io.BytesIO(body),read_only=True)
                sheet=book.active
                sheet.reset_dimensions()
                it=iter(sheet.values)
                header=next(it)
                rows=[dict(zip(header,line)) for line in it]
                book.close()
                pdf=folder/"cninfo"/(NOTICE_SHA+".pdf")
                if pdf.exists():
                    if pdf.resolve()!=pdf.absolute() or sha256(pdf.read_bytes()).hexdigest()!=NOTICE_SHA:
                        raise ValueError("公告哈希异常")
                    sources["cninfo-2018-048"]=NOTICE_SHA
                for s,a,b,lines in shenzhen(rows,days,pdf.exists()):
                    add(s,a,b,source+"#"+lines)
            else:
                for n,row in enumerate(json.loads(body)["result"]["data"]):
                    a,b=row["SUSPEND_START_TIME"],row["SUSPEND_END_TIME"]
                    if a and b and a[11:]<="09:30:00" and b[11:]>="15:00:00" and "盘中" not in row["SUSPEND_EXPIRE"]:
                        add(row["SECUCODE"],iso(a),iso(b),f"{source}#{n}")
    return hits,sources


NOTICE_URL="https://static.cninfo.com.cn/finalpage/2018-05-29/1205010371.PDF"
NOTICE_SHA="ba6831cfc1debc4d04765d396ef82544a0bd1c1a3126d5935a2392979e50124d"


def classify_events(events,ref,hits):
    """Only records with positive evidence can leave the unresolved group."""
    master={x["symbol"]:x for x in ref["securities"]}
    sessions=set(ref["sessions"])
    results=[]
    for s,d in sorted(events):
        r=master.get(s)
        key=(s,d)
        verdict="unresolved"
        if r and not r["list_date"]<=d<=(r["delist_date"] or ref["end"]):
            verdict="outside_lifecycle"
        elif r and d in sessions and key in hits:
            verdict="suspended"
        results.append([s,d,verdict,hits.get(key)])
    return results


def reconcile_events(counts,events,ref,hits):
    if len(events)!=counts.get("off_calendar_events",0):
        raise ValueError("除权计数与逐笔证据不符")
    rows=classify_events(events,ref,hits)
    summary=Counter(x[2] for x in rows)
    counts["raw_unpriced_events"]=len(rows)
    counts["suspended_events"]=summary["suspended"]
    counts["outside_lifecycle_events"]=summary["outside_lifecycle"]
    counts["off_calendar_events"]=summary["unresolved"]
    return rows
