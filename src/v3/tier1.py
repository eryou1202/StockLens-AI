"""Frozen-master gap repair. Retain source responses, only consume requested cells."""
import csv
import hashlib
import io
import json
import time
from collections import Counter, defaultdict

import requests
import pyarrow.parquet as pq

from .harvest import ROOT, atomic, safe, digest, Job, validate
from .providers import bar

FOLDER=ROOT/"full"
HOME=FOLDER/"tier1_repair"
CACHE=FOLDER/"repair_cache"/"tier1"
MASTER=ROOT/"qualification"/"reference.json"


def archive(source, key, url, params=None, headers=None, offline=False):
    path=safe(CACHE/source/(key+".json"))
    if path.exists():
        meta=json.loads(path.read_bytes())
        raw=safe(path.parent/(meta["sha256"]+".bin")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=meta["sha256"]:
            raise ValueError("坏缓存 "+str(path))
        return raw
    if offline:
        return None
    with requests.Session() as session:
        session.trust_env=False
        res=session.get(url,params=params,headers=headers,timeout=(4,12))
        res.raise_for_status()
        raw=res.content
        if not raw.strip() or b'captcha' in raw[:1024].lower():
            raise ValueError("blocked or empty")
        if source=="moneytree" and not raw.decode("utf-8-sig").startswith("symbol,trade_date,open,high,low,close,"):
            raise ValueError("CSV schema")
        if source=="szse" and not raw.startswith(b"PK"):
            raise ValueError("深交所工作簿格式错误")
        if source not in ("moneytree","szse"):
            json.loads(raw)
        sha=hashlib.sha256(raw).hexdigest()
        atomic(path.parent/(sha+".bin"),raw)
        atomic(path,dict(sha256=sha,url=res.url,time=time.time()))
        return raw


def gaps():
    with safe(HOME/"gaps_before.csv").open(encoding="utf8",newline="") as fp:
        yield from csv.DictReader(fp)


def issues():
    return [(s,d) for s,d,_ in json.loads((HOME/"before_harvest_audit.json").read_bytes())["unpriced_events"]]


def daily(day,offline=True):
    key=day.replace("-","")
    return archive("moneytree",key,f"https://money-tree.eyunzhu.com/daily_kline/date/{key}.csv",offline=offline)


def fetch_daily(seconds):
    start=time.monotonic()
    from .halt_evidence import load
    hits,_=load(FOLDER,json.loads(MASTER.read_bytes()))
    sizes=Counter(r["date"] for r in gaps() if r["date"]<"2020" and
                  (r["kind"]=="A" or (r["kind"]=="B" and (r["symbol"],r["date"]) not in hits)))
    queue=[d for d,_ in sizes.most_common()]
    fails=0
    for n,d in enumerate(queue,1):
        if daily(d) is not None:
            continue
        if time.monotonic()-start>seconds-20:
            print("已达限时，保留缓存");break
        t=time.monotonic()
        try:
            raw=daily(d,False)
            fails=0
            if n%10==0 or n==1:
                print(n,len(queue),d,len(raw),round(t-start),flush=True)
        except (requests.RequestException,ValueError) as exc:
            print(d,exc,flush=True)
            fails+=1
            if getattr(getattr(exc,"response",None),"status_code",0) in (403,429) or fails>=3 or isinstance(exc,ValueError):
                print("已熔断，保留断点");break
            time.sleep(2**fails)
        time.sleep(max(0,15-(time.monotonic()-t)))


def suspension_pages(source,offline):
    if source=="sse":
        url="https://query.sse.com.cn/commonSoaQuery.do"
        headers={"Referer":"https://www.sse.com.cn/"}
        for year in range(2016,2027):
            page=1
            while True:
                p={"sqlId":"GW_PL_JYTS_TFPXX","pageHelp.pageSize":500,"pageHelp.pageNo":page,
                   "isPagination":"true","startStopDate":str(year)+"0101","endStopDate":str(year)+"1231",
                   "keyWords":"","productCode":""}
                key=f"{year}_{page}"
                raw=archive(source,key,url,p,headers,offline)
                if not raw:
                    break
                data=json.loads(raw)["pageHelp"]
                yield key,data["data"]
                if page*500>=int(data["total"]):
                    break
                page+=1
                if not offline:
                    time.sleep(1)
            if not offline:
                time.sleep(1)
    elif source=="em":
        for page in range(1,101):
            p=dict(reportName="RPT_CUSTOM_SUSPEND_DATA_INTERFACE",columns="ALL",source="WEB",
                   client="WEB",pageNumber=page,pageSize=500,sortColumns="SUSPEND_START_DATE,SECURITY_CODE",
                   sortTypes="1,1",filter="""(MARKET="全部")(DATETIME='2018-01-02')""")
            raw=archive(source,str(page),"https://datacenter-web.eastmoney.com/api/data/v1/get",p,offline=offline)
            if not raw:
                break
            result=json.loads(raw)["result"]
            yield str(page),result["data"]
            if page>=int(result["pages"]):
                break
            if not offline:
                time.sleep(1)


def szse(offline):
    import openpyxl
    raw=archive("szse","1798","https://www.szse.cn/api/report/ShowReport",
                dict(SHOWTYPE="xlsx",CATALOGID="1798",TABKEY="tab1",txtKsrq="2016-01-01",txtZzrq="2026-12-17"),
                {"Referer":"https://www.szse.cn/disclosure/memo/index.html"},offline)
    book=openpyxl.load_workbook(io.BytesIO(raw),read_only=True)
    sheet=book.active
    sheet.reset_dimensions()
    values=iter(sheet.values)
    header=next(values)
    if header[0]!="证券代码":
        raise ValueError(header)
    for row in values:
        yield dict(zip(header,row))
    book.close()


def scan(store):
    from concurrent.futures import ThreadPoolExecutor
    ref=json.loads(MASTER.read_bytes())
    f=FOLDER
    out=HOME
    m={v['symbol']:v for v in ref['securities']}
    days=defaultdict(set)
    for day in ref['sessions']:days[day[:4]].add(day)
    def read(t):
        i,s,a,b=t
        y=a[:4]; x=m[s]; lo=x['list_date']; hi=x['delist_date'] or '9999'
        due={d for d in days[y] if max(a,lo)<=d<=min(b,hi)}
        path=f/'canonical'/f'{i}.parquet'
        e=f/'events'/f'{i}.parquet'
        if e.exists():
            for r in pq.ParquetFile(e).read(use_threads=False).to_pylist():
                if r['source']=='xdxr' and json.loads(r['payload']).get('peigu'):due.discard(r['date'])
        cols=['date','open','close','high','low','volume','amount','sources','verified']
        table=pq.ParquetFile(path).read(columns=cols,use_threads=False).to_pydict() if path.exists() else {}
        gaps=[]
        for d,o,c,h,l,v,amt,src,ver in zip(*table.values()):
            if d<lo or d>hi:
                gaps.append(['outside' if amt and amt>0 else 'outside_no_amount',s,d,i,lo,hi,o,c,h,l,v,amt,src,ver])
            elif d in due and (not amt or amt<=0):
                gaps.append(['A',s,d,i,lo,hi,o,c,h,l,v,amt,src,ver])
            due.discard(d)
        gaps.extend(['B',s,d,i,lo,hi]+['']*8 for d in sorted(due))
        return gaps
    tasks=[t for t in store.db.execute("select id,symbol,start,end from tasks where kind='stock' order by id") if t[1] in m]
    with (out/'gaps_before.tmp').open('w',encoding='utf8',newline='') as fp,ThreadPoolExecutor(6) as pool:
        w=csv.writer(fp);w.writerow('kind symbol date task list_date delist_date open close high low volume amount sources verified'.split())
        for n,rows in enumerate(pool.map(read,tasks)):
            w.writerows(rows)
            if n%5000==0:print(n,flush=True)
    (out/'gaps_before.tmp').replace(out/'gaps_before.csv')


def snapshot(store):
    HOME.mkdir(exist_ok=True)
    before=HOME/"before_state.sqlite"
    if not before.exists():
        for name,path in [("full.json",ROOT/"pit_meta/qualification/full.json"),
                          ("harvest_audit.json",FOLDER/"harvest_audit.json"),
                          ("state.sqlite",FOLDER/"state.sqlite")]:
            atomic(HOME/("before_"+name),safe(path).read_bytes())
    if not (HOME/"gaps_before.csv").exists():
        if digest(before)!=digest(FOLDER/"state.sqlite"):
            raise ValueError("初始清单变动，禁止以新快照重建旧分母")
        scan(store)


def checked_bar(row, gap):
    """MoneyTree volume is lots, amount is thousand CNY. No amount imputation."""
    s,d=gap["symbol"],gap["date"]
    if row["symbol"]!=s or row["trade_date"]!=d.replace("-",""):
        raise ValueError("日期或代码不一致")
    r=bar(d,row["open"],row["close"],row["high"],row["low"],
          round(float(row["vol"])*100,4),round(float(row["amount"])*1000,4))
    if not r["volume"] or not r["amount"] or min(r["volume"],r["amount"])<=0:
        raise ValueError("无正成交")
    validate(Job(s,d,d),[r])
    if gap["kind"]=="A":
        if any(abs(float(gap[k])-r[k])>.01001 for k in ("open","high","low","close")):
            raise ValueError("原价冲突")
        # The legacy Tencent bars are rounded to whole lots.
        tol=100 if gap["sources"]=="tencent" else 1
        if abs(r["volume"]-float(gap["volume"]))>tol:
            raise ValueError("成交量冲突")
    elif gap["kind"]!="B":
        raise ValueError("在籍区间外")
    return r


def write_csv(name,header,rows):
    stream=io.StringIO(newline="")
    w=csv.writer(stream)
    w.writerow(header)
    w.writerows(rows)
    atomic(HOME/name,stream.getvalue().encode("utf-8-sig"))


def prepare():
    from .halt_evidence import load,classify_events
    ref=json.loads(MASTER.read_bytes())
    hits,hashes=load(FOLDER,ref)
    groups=defaultdict(dict)
    outside=[]
    for gap in gaps():
        s,d=gap["symbol"],gap["date"]
        if gap["kind"] in ("A","B"):
            groups[d][s]=gap
        else:
            outside.append(list(gap.values()))
    write_csv("outside_lifecycle.csv",list(gap),outside)
    event_rows=classify_events(issues(),ref,hits)
    write_csv("event_review.csv",["symbol","date","state","evidence"],event_rows)
    fixes=defaultdict(list)
    details=[]
    breakdown=Counter()
    dist=Counter()
    provenance={}
    for day,entries in sorted(groups.items()):
        raw=daily(day)
        prices={}
        if raw:
            provenance[day]=hashlib.sha256(raw).hexdigest()
            for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
                s=row["symbol"]
                if s not in entries:
                    continue
                if s in prices:
                    raise ValueError("重复成交额记录")
                prices[s]=row
        for sym,g in entries.items():
            kind=g["kind"]
            proof=hits.get((sym,day),"")
            value=None
            if kind=="B" and proof:
                result="confirmed_halt"
            elif sym in prices:
                try:
                    r=checked_bar(prices[sym],g)
                except ValueError as exc:
                    result="rejected_"+str(exc)
                else:
                    r["evidence_sha256"]=provenance[day]
                    fixes[int(g["task"])].append(r)
                    result="fill_amount" if kind=="A" else "fill_bar"
                    value=r["amount"]
            elif kind=="A":
                result="unfilled_dual" if g["verified"]=="True" else "unfilled_single"
            else:
                result="unknown_no_price"
            details.append((sym,day,kind,result,proof,value,provenance.get(day,"")))
            breakdown[day[:4],kind,result]+=1
            dist[day[:4],sym,kind,result]+=1
    write_csv("gap_review.csv",["symbol","date","class","result","halt_ref","amount","daily_sha256"],details)
    write_csv("by_symbol.csv",["year","symbol","class","result","days"],[(*k,v) for k,v in sorted(dist.items())])
    write_csv("by_year.csv",["year","class","result","days"],[(*k,v) for k,v in sorted(breakdown.items())])
    report=dict(reference=digest(MASTER),before_db=digest(HOME/"before_state.sqlite"),
                before_certificate=digest(HOME/"before_full.json"),before_audit=digest(HOME/"before_harvest_audit.json"),
                inputs=digest(HOME/"gaps_before.csv"),suspensions=hashes,daily=provenance,
                events=dict(Counter(row[2] for row in event_rows)),tasks=len(fixes),
                by_year={" ".join(k):v for k,v in sorted(breakdown.items())})
    print(report["events"],report["by_year"],flush=True)
    atomic(HOME/"manifest.json",report)
    return fixes


def commit(store, fixes):
    """Append new content-addressed evidence, never replace a task/source pair."""
    from .harvest import parquet
    db=store.db
    existing=defaultdict(set)
    for i,src,sha in db.execute("SELECT task,source,sha FROM shards WHERE status='ok' AND source GLOB 'moneytree_*'"):
        p=store.file(i,src,sha)
        if digest(p)!=sha:
            raise ValueError("已有补证损坏")
        existing[i].update(pq.ParquetFile(p).read(columns=["date"]).column(0).to_pylist())
    count=0
    source="moneytree_"+digest(HOME/"manifest.json")[:12]
    for n,(i,values) in enumerate(sorted(fixes.items()),1):
        rows=[v for v in values if v["date"] not in existing[i]]
        if not rows:
            continue
        content=parquet(rows)
        sha=hashlib.sha256(content).hexdigest()
        path=store.file(i,source,sha)
        if path.exists() and digest(path)!=sha:
            raise ValueError("补证路径冲突")
        if not path.exists():
            atomic(path,content)
        db.execute("INSERT INTO shards VALUES(?,?,'ok',1,'',?,?)",(i,source,sha,len(rows)))
        db.execute("INSERT INTO attempts VALUES(?,?,?,0,0,?,'ok','')",(i,source,time.time(),len(rows)))
        count+=len(rows)
        if n%500==0:
            db.commit()
            print(f"成交额补证 {n}/{len(fixes)}，已补 {count} 行",flush=True)
    db.commit()
    print("新增证据行",count,flush=True)
