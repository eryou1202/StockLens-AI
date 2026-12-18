"""Independent read-only eligibility. No calls to collectors, no metadata discovery."""
from collections import Counter, defaultdict
from datetime import date
import hashlib
import io
import json
import re
import sqlite3

import numpy as np
import pyarrow.parquet as pq

from .data import BASE, INDICES
from ..audit import merge


def board(symbol):
    if symbol.startswith("68"):
        return "STAR"
    if symbol.startswith("30"):
        return "ChiNext"
    return "SH_main" if symbol.endswith(".SH") else "SZ_main"


def safe(path):
    if path.resolve()!=path or ".." in path.parts:
        raise ValueError("redirected certificate input/output")
    return path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference(dataset):
    if dataset=="pilot":
        return None
    path=safe(BASE/"qualification/reference.json")
    if not path.exists():
        return None
    return validate_reference(json.loads(path.read_bytes()))


def validate_reference(obj):
    """Pure parser shared by the build, pilot preflight and independent certifier."""
    days=obj["sessions"]
    for key in ("calendar_source","master_source"):
        if not isinstance(obj.get(key),str) or not obj[key].strip():
            raise ValueError("缺独立来源 "+key)
    if obj["start"]>obj["end"] or not days or days!=sorted(set(days)) or not obj["securities"]:
        raise ValueError("独立日历或母表为空或重复")
    for d in days:
        if date.fromisoformat(d).isoformat()!=d or date.fromisoformat(d).weekday()>=5:
            raise ValueError("非交易日格式或周末 "+d)
    if days[0]<obj["start"] or days[-1]>obj["end"]:
        raise ValueError("交易日越界")
    seen=set()
    for item in obj["securities"]:
        s=item["symbol"]
        if s in seen or not re.fullmatch(r"(?:60[0-9]{4}|688[0-9]{3})\.SH|(?:00|30)[0-9]{4}\.SZ",s):
            raise ValueError("非 A 股、重复代码或多段在籍 "+s)
        seen.add(s)
        lo,hi=item["list_date"],item["delist_date"]
        if (date.fromisoformat(lo).isoformat()!=lo or lo>days[-1]
                or (hi is not None and (hi not in days or hi<lo))):
            raise ValueError("证券在籍区间非法 "+s)
    return obj


def coverage(p,ref,tasks):
    # Without references this is an explicitly non-certifying estimate.
    spans=defaultdict(list)
    for t in tasks:
        if t["kind"]=="stock":
            spans[t["symbol"]].append((t["start"],t["end"]))
    delisted={t["symbol"] for t in tasks if t.get("grp")=="delisted"}
    days=ref["sessions"] if ref else p.days
    stocks=ref["securities"] if ref else [
        dict(symbol=s,list_date=min(x for x,_ in xs),delist_date=max(y for _,y in xs) if s in delisted else None)
        for s,xs in spans.items()]
    years=defaultdict(Counter)
    boards=defaultdict(Counter)
    cells=defaultdict(Counter)
    total,dead=Counter(),Counter()
    names=set()
    omissions=[]
    outside=0
    ix={d:i for i,d in enumerate(p.days)}
    dates=np.array(days)
    positions=np.array([ix.get(d,-1) for d in days])
    raw=(np.isfinite(p.close)&(p.close>0)&np.isfinite(p.op)&(p.op>0)
         &np.isfinite(p.amount)&(p.amount>0)&(p.high>=np.maximum(p.close,p.op))
         &(p.low<=np.minimum(p.close,p.op))&(p.low>0))
    st_known=p.st>=0
    years_ix={y:np.array([d.startswith(y) for d in days]) for y in sorted({d[:4] for d in days})}
    for item in stocks:
        s=item["symbol"]
        start,end=item["list_date"],item.get("delist_date")
        if (s in names or not re.fullmatch(r"[0-9]{6}\.(SH|SZ)",s)
                or date.fromisoformat(start)>date.fromisoformat(end or "9999-12-31")):
            raise ValueError("母表代码或生命周期错误 "+s)
        names.add(s)
        active=(dates>=start)&(dates<=(end or days[-1]))
        planned=np.zeros(len(days),bool)
        for lo,hi in spans.get(s,()):
            planned|=(dates>=lo)&(dates<=hi)
        gap=active&~planned
        if gap.any():
            omissions.append(dict(symbol=s,days=int(gap.sum()),first=days[np.flatnonzero(gap)[0]]))
        j=p.ids.get(s)
        def project(matrix):
            return (positions>=0)&matrix[positions,j] if j is not None else np.zeros(len(days),bool)
        halted=project(p.halt)
        priced=project(raw)
        if j is not None:
            outside+=int((priced&~active).sum())
        due=active&~halted
        known=project(st_known) if j is not None else halted
        for year,sub in years_ix.items():
            scope=due&sub
            if not (active&sub).any():
                continue
            v=dict(listed=int((active&sub).sum()),due=int(scope.sum()),priced=int((scope&priced).sum()),
                   st_known=int((scope&known).sum()),outside_tasks=int((gap&sub).sum()))
            for tab in (years[year],boards[board(s)],cells[year+"/"+board(s)],total):
                tab.update(v)
            if end and end<=days[-1]:
                dead.update(v)
    for group in [*years.values(),*boards.values(),*cells.values(),total,dead]:
        group["rate"]=group["priced"]/group["due"] if group["due"] else None
    return dict(years=dict(years),boards=dict(boards),year_board=dict(cells),delisted=dead,total=total,
                missing_tasks=omissions,extra_symbols=sorted(set(spans)-names),outside_lifecycle=outside,
                independent=bool(ref),calendar_match=days==p.days)


def verify_sources(root,tasks,shards,excluded=()):
    # Replay normalization on content-addressed raw shards. Do not take the audit flag on trust.
    by_id=defaultdict(list)
    for row in shards:
        by_id[row["task"]].append(row)
    counts=Counter()
    prior={}
    fingerprint=hashlib.sha256()
    for task in tasks:
        s,i=task["symbol"],task["id"]
        tables={}
        for row in by_id[i]:
            src,sha=row["source"],row["sha"]
            if not re.fullmatch("[a-z0-9_]+",src) or not re.fullmatch("[a-f0-9]{64}",sha):
                raise ValueError("invalid shard name")
            raw=safe(root/"raw"/src/f"{i:06d}_{sha}.parquet").read_bytes()
            if digest(raw)!=sha:
                raise ValueError(f"原始分片哈希异常 {i} {src}")
            fingerprint.update(f"{i}/{src}/{sha}\n".encode())
            tables[src]=pq.ParquetFile(io.BytesIO(raw)).read().to_pylist()
        sample_counts=counts if task["kind"]=="stock" and s not in excluded else Counter()
        expected,events=merge(s,tables,sample_counts,prior.get(s))
        prior[s]=expected[-1] if expected else {"event_factor":None}
        for key,rows in (("canonical",expected),("events",events)):
            f=safe(root/key/f"{i}.parquet")
            actual=pq.ParquetFile(f).read().to_pylist() if f.exists() else []
            if key=="events":
                def content(values):
                    return sorted((v["symbol"],v["date"],v["source"],v["payload"]) for v in values)
                ok=content(actual)==content(rows)
            else:
                ok=len(actual)==len(rows) and all(
                    all(y.get(k)==v for k,v in x.items()) for x,y in zip(rows,actual))
            if not ok:
                raise ValueError(f"原始分片与 {key} 不符 {i}")
    return dict(counts),fingerprint.hexdigest()


def classify(dataset,cov,indices,counts,agreement,factor_bad,limit_missing,period_ok):
    total=cov["total"]
    research=[]
    final=[]
    def need(ok,msg,issues=research):
        if not ok:
            issues.append(msg)
    need(dataset=="full","试采只作工程验证")
    need(cov["independent"],"缺独立证券母表或交易日历")
    need(set(indices)==set(INDICES) and all(indices.values()),"五指数不完整")
    if cov["independent"]:
        need(cov["calendar_match"] and period_ok,"独立日历或期间不符")
    need(not (cov["missing_tasks"] or cov["extra_symbols"] or cov["outside_lifecycle"]),"任务外缺口或生命周期异常")
    need(total.get("due") and all((g["rate"] or 0)>=.98 for g in cov["years"].values()),"年度覆盖低于 98%")
    need(agreement is not None and agreement>=.99,"原价跨源重叠缺失或一致率不足 99%")
    need(not counts.get("off_calendar_events"),"存在日历外公司行动")
    need(all((v["rate"] or 0)>=.995 for v in cov["year_board"].values() if v["due"]),"年板覆盖低于 99.5%",final)
    need(not cov["delisted"].get("due") or cov["delisted"]["rate"]>=.98,"退市覆盖不足",final)
    need((total.get("rate") or 0)>=.999,"未解释缺口超过 0.1%",final)
    need(total.get("st_known",0)>=.99*total.get("due",1),"ST 已知率不足 99%",final)
    need(not factor_bad and not any(counts.get(k) for k in ("ex_review","ex_unchecked","event_gap")),"除权未结案",final)
    need(not limit_missing,"缺独立限价依据",final)
    status="engineering_smoke" if research else "research_tier1" if final else "final_certified"
    return dict(status=status,research_blockers=research,final_blockers=research+final)

def separate_non_equity(p,ref,tasks):
    """The SSE STAR list also contains one depositary receipt. Exclude it in memory only."""
    code="689009.SH"
    if not ref or "cdr.html " not in ref["master_source"] or code not in p.ids:
        return tasks,[]
    j=p.ids[code]
    keep=np.arange(len(p.symbols))!=j
    for key,matrix in tuple(vars(p).items()):
        if isinstance(matrix,np.ndarray) and matrix.shape==(len(p.days),len(keep)):
            setattr(p,key,matrix[:,keep])
    p.symbols=[s for s in p.symbols if s!=code]
    p.ids={s:i for i,s in enumerate(p.symbols)}
    for events in p.actions.values():
        events.pop(code,None)
    p.sector={k:v for k,v in p.sector.items() if k[1]!=code}
    p.quality["stocks"]=len(p.symbols)
    return [r for r in tasks if r["symbol"]!=code],[code]


def inspect(p,pit_meta_dir=None):
    dataset=p.quality["dataset"]
    root=safe(BASE/dataset)
    audit=safe(root/"harvest_audit.json").read_bytes()
    db=safe(root/"state.sqlite")
    if any(safe(root/("state.sqlite"+suffix)).exists() for suffix in ("-wal","-journal")):
        raise ValueError("快照尚未封存")
    conn=sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        conn.row_factory=sqlite3.Row
        tasks=[dict(r) for r in conn.execute("SELECT * FROM tasks ORDER BY id")]
        shards=[dict(r) for r in conn.execute("SELECT * FROM shards WHERE status='ok' ORDER BY task,source")]
    finally:
        conn.close()
    ref=reference(dataset)
    scoped,excluded=separate_non_equity(p,ref,tasks)
    if pit_meta_dir:
        from .pit import attach
        attach(p,pit_meta_dir)
    cov=coverage(p,ref,scoped)
    if excluded:
        cov["out_of_scope_cdr"]=excluded
    indices={s:bool(all(np.all(np.isfinite(v)&(v>0)) for v in (p.index[s],p.index_open[s])))
             for s in INDICES}
    counts,raw_hash=verify_sources(root,tasks,shards,excluded)
    agreement=counts.get("agree",0)/counts["overlap"] if counts.get("overlap") else None
    observed=np.isfinite(p.close)
    bad=int((observed&~(np.isfinite(p.factor)&(p.factor>0))).sum())
    limit_missing=int((observed&~(p.unlimited|(np.isfinite(p.lower)&np.isfinite(p.upper)
                                              &(p.lower>0)&(p.upper>p.lower)))).sum())
    period=bool(ref and [ref["start"],ref["end"]]==json.loads(audit)["shard_range"]
                and ref["start"]<=p.days[0]<=p.days[-1]<=ref["end"])
    def fingerprint(v):
        return digest(json.dumps(v,sort_keys=True,allow_nan=False).encode())
    inputs=dict(prices_events=p.quality["hash"],audit=digest(audit),raw=raw_hash,
                manifest=fingerprint([tasks,shards]),reference=fingerprint(ref))
    if pit_meta_dir:
        inputs["pit_meta"]=p.quality["pit_meta"]
    return dict(schema=1,dataset=dataset,snapshot_sha256=fingerprint(inputs),inputs=inputs,
                coverage=cov,indices=indices,source_counts=counts,raw_agreement=agreement,
                quarantined_factor_rows=bad,missing_limit_rows=limit_missing,
                holdings="开赛前核价域，成交与持仓逐日复核后才允许研究比较",
                **classify(dataset,cov,indices,counts,agreement,bad,limit_missing,period))


def consume(p,issue=False,pit_meta_dir=None):
    if pit_meta_dir:
        from .pit import directory
        folder=safe(directory(pit_meta_dir)/"qualification")
        cert=inspect(p,pit_meta_dir)
    else:
        cert=inspect(p)
        folder=safe(BASE/"qualification")
    path=safe(folder/(p.quality["dataset"]+".json"))
    if issue:
        folder.mkdir(exist_ok=True)
        temp=safe(folder/(cert["snapshot_sha256"]+".tmp"))
        with temp.open("x",encoding="utf8") as f:
            json.dump(cert,f,ensure_ascii=False,indent=2,allow_nan=False)
        temp.replace(path)
    elif not path.exists() or json.loads(path.read_bytes())!=cert:
        raise ValueError("资格凭证不存在、内容变更或快照已变更，请重新 certify")
    p.quality.update(tier1=cert["status"]!="engineering_smoke",certification=cert["status"],
                     snapshot_sha256=cert["snapshot_sha256"])
    return cert


def holding_errors(p,book,detail=None):
    """Check actual positions, exits and pending illiquid lots against the same calendar."""
    problems=Counter()
    start=book.last+1-len(book.daily)
    fills=defaultdict(set)
    for order in book.trades:
        if order["status"]=="filled":
            fills[order["day"]].add(order["symbol"])
    for t,row in enumerate(book.daily,start):
        for s in set(row["holdings"])|fills[row["date"]]:
            j=p.ids[s]
            if not p.halt[t,j] and not (np.isfinite(p.close[t,j]) and p.close[t,j]>0):
                problems["unpriced"]+=1
                if detail is not None:
                    detail.add((row["date"],s,"缺价且无停牌证据"))
            elif not p.halt[t,j] and not (np.isfinite(p.factor[t,j]) and p.factor[t,j]>0):
                problems["unverified_event_chain"]+=1
                if detail is not None:
                    detail.add((row["date"],s,"权益链未核"))
            if s in fills[row["date"]] and (p.halt[t,j] or not p.op[t,j]>0 or not p.ref[t,j]>0):
                problems["invalid_fill"]+=1
                if detail is not None:
                    detail.add((row["date"],s,"无有效开盘证据"))
    return problems
