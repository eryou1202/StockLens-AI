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
from ..audit import merge,carry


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


def _verify_batch(args):
    root,tasks,by_id,excluded,*options=args
    raw_root,legacy=options or (root,False)
    counts=Counter()
    prior={}
    inputs=[]
    absent=[]
    for task in tasks:
        s,i=task["symbol"],task["id"]
        tables={}
        for row in by_id[i]:
            src,sha=row["source"],row["sha"]
            if not re.fullmatch("[a-z0-9_]+",src) or not re.fullmatch("[a-f0-9]{64}",sha):
                raise ValueError("invalid shard name")
            raw=safe(raw_root/"raw"/src/f"{i:06d}_{sha}.parquet").read_bytes()
            if digest(raw)!=sha:
                raise ValueError(f"原始分片哈希异常 {i} {src}")
            inputs.append(f"{i}/{src}/{sha}\n".encode())
            tables[src]=pq.ParquetFile(io.BytesIO(raw)).read(use_threads=False).to_pylist()
        sample_counts=counts if task["kind"]=="stock" and s not in excluded else Counter()
        expected,events=merge(s,tables,sample_counts,prior.get(s),legacy=legacy)
        if sample_counts is counts:
            priced_days={r["date"] for src,rows in tables.items() if src not in ("xdxr","sina_factor") for r in rows}
            absent.extend(sorted({(s,r["date"]) for r in tables.get("xdxr",[])
                             if r["date"] not in priced_days and json.loads(r["event"]).get("category")==1}))
        prior[s]=(expected[-1] if expected else {"event_factor":None}) if legacy else carry(expected,events)
        for key,rows in (("canonical",expected),("events",events)):
            f=safe(root/key/f"{i}.parquet")
            actual=pq.ParquetFile(f).read(use_threads=False).to_pylist() if f.exists() else []
            if key=="events":
                def content(values):
                    return sorted((v["symbol"],v["date"],v["source"],v["payload"]) for v in values)
                ok=content(actual)==content(rows)
            else:
                ok=len(actual)==len(rows) and all(
                    all(y.get(k)==v for k,v in x.items()) for x,y in zip(rows,actual))
            if not ok:
                raise ValueError(f"原始分片与 {key} 不符 {i}")
    return counts,inputs,absent


def verify_sources(root,tasks,shards,excluded=(),unpriced=None,*,raw_root=None,legacy=False):
    # Replay normalization on content-addressed raw shards. Do not take the audit flag on trust.
    by_id=defaultdict(list)
    for row in shards:
        by_id[row["task"]].append(row)
    counts=Counter()
    streams=defaultdict(list)
    for task in tasks:
        streams[task["symbol"]].append(task)
    def batches():
        for seq in streams.values():
            yield root,seq,{r["id"]:by_id[r["id"]] for r in seq},excluded,raw_root or root,legacy
    from contextlib import nullcontext
    from concurrent.futures import ProcessPoolExecutor
    from os import cpu_count
    files={}
    manager=ProcessPoolExecutor(max_workers=min(6,cpu_count() or 1)) if len(tasks)>1000 else nullcontext()
    with manager as pool:
        results=pool.map(_verify_batch,batches(),chunksize=4) if pool else map(_verify_batch,batches())
        for n,(partial,inputs,events) in enumerate(results,1):
            counts.update(partial)
            if unpriced is not None:
                unpriced.extend(events)
            for raw in inputs:
                files.setdefault(int(raw.split(b"/",1)[0]),[]).append(raw)
            if n%500==0:
                print(f"原件与派生数据重放 {n}/{len(streams)} 只",flush=True)
    fingerprint=hashlib.sha256()
    for task in tasks:
        for raw in files.get(task["id"],()):
            fingerprint.update(raw)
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


def apply_scope(p,ref,hits):
    """In-memory universe only. Exclude before listing and after the final eligible day."""
    from bisect import bisect_left,bisect_right
    report=dict(excluded_rows=0,excluded_priced=0,intervals=[],halted_without_bar=0,
                conflicting_halt_quotes=0)
    for rec in ref["securities"]:
        s=rec["symbol"]
        j=p.ids.get(s)
        if j is None:
            continue
        lo=bisect_left(p.days,rec["list_date"])
        hi=bisect_right(p.days,rec.get("delist_date") or p.days[-1])
        contaminated=lo>0 and np.isfinite(p.close[:lo,j]).any()
        for start,end in ((0,lo),(hi,len(p.days))):
            if start>=end:
                continue
            ix=np.arange(start,end)
            quotes=ix[np.isfinite(p.close[ix,j])]
            if len(quotes):
                priced=int((np.isfinite(p.amount[quotes,j]) & (p.amount[quotes,j]>0)).sum())
                report["excluded_rows"]+=len(quotes)
                report["excluded_priced"]+=priced
                report["intervals"].append(dict(symbol=s,first=p.days[quotes[0]],last=p.days[quotes[-1]],
                    rows=len(quotes),priced=priced,list_date=rec["list_date"],delist_date=rec.get("delist_date")))
            for attr in ("op","high","low","close","amount","turn","factor","ref","upper","lower"):
                if hasattr(p,attr):
                    getattr(p,attr)[ix,j]=np.nan
            p.st[ix,j]=-1
            for flag in ("halt","exit_only","unlimited"):
                if hasattr(p,flag):
                    getattr(p,flag)[ix,j]=False
            for t in ix:
                action=p.actions.get(t,{}).get(s)
                if action is not None and not getattr(action,"delist",False):
                    p.actions[t].pop(s)
        # Loader may have carried a pre-listing close into the first active session.
        if contaminated and lo<hi:
            present=np.flatnonzero(np.isfinite(p.close[lo:hi,j]))
            stop=lo+present[0]+1 if len(present) else hi
            p.ref[lo:stop,j]=np.nan
    days={d:t for t,d in enumerate(p.days)}
    for s,d in hits:
        t,j=days.get(d),p.ids.get(s)
        if t is None or j is None:
            continue
        if np.isfinite(p.close[t,j]):
            report["conflicting_halt_quotes"]+=1
            continue
        report["halted_without_bar"]+=int(not p.halt[t,j])
        p.halt[t,j]=True
    return report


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
    scope=None
    if ref and dataset=="full":
        from ..halt_evidence import load as load_halts,reconcile_events
        hits,halt_hashes=load_halts(root,ref)
        scope=apply_scope(p,ref,hits)
    absent=[]
    from ..holding_evidence import PRICES
    if p.quality.get("hash")==PRICES:
        counts,raw_hash=verify_sources(root,tasks,shards,excluded,absent,legacy=True)
    else:
        counts,raw_hash=verify_sources(root,tasks,shards,excluded,absent)
    evidence=None
    if scope is not None:
        from ..holding_evidence import install
        evidence=install(root,p,ref,raw_hash)
        if evidence:
            for s,d in evidence["halts"]:
                hits.setdefault((s,d),"holding_evidence/"+s[:6]+"_stop+resume")
            scope["halted_without_bar"]+=evidence["additional_halts"]
    cov=coverage(p,ref,scoped)
    if scope is not None:
        cov["lifecycle_review"]=scope
    if excluded:
        cov["out_of_scope_cdr"]=excluded
    indices={s:bool(all(np.all(np.isfinite(v)&(v>0)) for v in (p.index[s],p.index_open[s])))
             for s in INDICES}
    if scope is not None:
        classified=reconcile_events(counts,absent,ref,hits)
        cov["event_review"]=classified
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
    if scope is not None:
        inputs["suspension_sources"]=halt_hashes
        if evidence:
            inputs["holding_evidence"]=evidence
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
    frozen=set()
    if getattr(p,"terminal_evidence",None):
        from ..holding_evidence import frozen_proof
        frozen,invalid=frozen_proof(p,book,fills,start)
        for day,s in invalid:
            problems["terminal_custody"]+=1
            if detail is not None:
                detail.add((day,s,"摘牌冻结权益链不一致"))
    for t,row in enumerate(book.daily,start):
        for s in set(row["holdings"])|fills[row["date"]]:
            j=p.ids[s]
            if (row["date"],s) in frozen:
                continue  # quantity, mark, no fills, delisting and custody verified above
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
