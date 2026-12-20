"""Rebuild the coverage and performance report without remote requests."""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
from time import monotonic
from concurrent.futures import ProcessPoolExecutor
import os
import json
import pyarrow as pa
import pyarrow.parquet as pq
from .harvest import DATA, TZ, SOURCES, atomic, digest, parquet, safe, cutoff, plan
from .audit import merge,carry

FIELDS = ("amount","turn","volume","adj_factor","qfq_close","event","is_st")


def publish(path, rows, stock=False):
    """Skip unchanged derived files. Keep previous bytes before any enrichment."""
    path=safe(path)
    content=parquet(rows)
    if path.exists():
        old=path.read_bytes()
        if content==old:
            return
        if stock:
            cols=("date","symbol","open","high","low","close","volume","amount","turn")
            before=pq.ParquetFile(pa.BufferReader(old)).read(columns=list(cols),use_threads=False).to_pylist()
            current={r["date"]:r for r in rows}
            if any(any(r[k] is not None and current.get(r["date"],{}).get(k)!=r[k] for k in cols) for r in before):
                raise ValueError(f"阻止改写既有原价或成交数据 {path}")
        backup=path.parents[1]/"repair_originals"/path.parent.name/(path.stem+"_"+sha256(old).hexdigest()+".parquet")
        if not safe(backup).exists():
            atomic(backup,old)
        elif digest(backup)!=sha256(old).hexdigest():
            raise ValueError("修复备份不一致")
    atomic(path,content)


def progress(n,total,start):
    elapsed=monotonic()-start
    print(f"审计 {n}/{total} | 已用 {elapsed:.1f}s | ETA {elapsed*(total-n)/max(1,n):.1f}s",flush=True)


def _scan_symbol(job):
    """One chronological stream per security. Workers never open SQLite."""
    folder,batch,*source=job
    raw_root=source[0] if source else folder
    prior={}
    last_date=None
    result=[]
    for t,records in batch:
        sources=defaultdict(Counter)
        conflicts=[]

        tables = {}
        for r in records:
            src = r["source"]
            f = safe(raw_root/"raw"/src/f"{t['id']:06}_{r['sha']}.parquet")
            buf=f.read_bytes()
            if sha256(buf).hexdigest()!=r["sha"]:
                raise ValueError("bad raw hash, use --resume: "+str(f))
            table=pq.ParquetFile(pa.BufferReader(buf)).read(use_threads=False)
            rows = table.to_pylist()
            tables[src] = rows
            c = sources[src]
            c["rows"]+=len(rows)
            c["nonempty"]+=int(bool(rows))
            for k in FIELDS:
                c[k]+=len(rows)-table[k].null_count if k in table.column_names else 0
        sym = t["symbol"]
        counts = Counter()
        data,events = merge(sym,tables,counts,prior.get(sym))
        if counts["conflict"]:
            used = {v["date"] for v in data}
            bad = {v["date"] for src,rows in tables.items() if src not in ("xdxr","sina_factor")
                   for v in rows if v["date"] not in used}
            conflicts.append([sym,sorted(bad)])
        prev=prior.get(sym)
        if data and (data[0]["date"]<t["start"] or data[-1]["date"]>t["end"] or
                     (prev and prev.get("date","")>=data[0]["date"])):
            raise ValueError(f"duplicate day or out of range {sym} {t['id']}")
        if data and last_date and data[0]['date']<=last_date:
            raise ValueError(f'duplicate day {sym}')
        if data:
            last_date=data[-1]['date']
            prior[sym] = carry(data,events)
        elif t["kind"]=="stock":
            prior[sym] = {"event_factor":None}

        if data:
            publish(folder/"canonical"/(str(t["id"])+".parquet"),data,t["kind"]=="stock")
        if events:
            publish(folder/"events"/(str(t["id"])+".parquet"),events)
        dates=[v["date"] for v in data]
        suspect=[[sym,x["date"],x["ex_check"],x["event_agreement"]] for x in data
                 if x["ex_check"] is False or x["event_agreement"] is False
                 or (x["event_agreement"] is True and x["ex_check"] is None)]
        fields={k:sum(v.get(k) is not None for v in data)
                for k in (*FIELDS,"event_factor") if k!="event"}
        unpriced={e["date"] for e in events if e["source"]=="xdxr" and
                 json.loads(e["payload"]).get("category")==1}-set(dates)
        result.append((t,dates,len(events),dict(sources),counts,fields,suspect,conflicts,unpriced))
    return result


def _scan(folder,tasks,shards,mode,raw_root=None):
    streams=defaultdict(list)
    for t in tasks:
        streams[t["symbol"]].append((dict(t),[dict(r) for r in shards[t["id"]]]))
    jobs=((folder,batch,raw_root or folder) for batch in streams.values())
    if mode=="full" and len(tasks)>1000:
        workers=min(6,os.cpu_count() or 1)
        print(f"按证券分为 {workers} 个审计进程，年间因子按时间顺序传递",flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in pool.map(_scan_symbol,jobs,chunksize=4):
                yield from batch
    else:
        for batch in map(_scan_symbol,jobs):
            yield from batch


def build(store,mode):
    start=last=monotonic()
    print("审计启动，加载状态清单与独立日历",flush=True)
    db,folder = store.db,store.folder
    tasks = db.execute("SELECT * FROM tasks ORDER BY id").fetchall()
    if not tasks:
        raise ValueError("no manifest")
    sources = {p.name:Counter() for p in SOURCES}
    sources.update({s:Counter() for s in ("sina_history","sina_factor","csi","eastmoney_check")})
    reasons = defaultdict(Counter)
    for a in db.execute("SELECT * FROM attempts"):
        c = sources.setdefault(a["source"],Counter())
        c.update(attempts=1,calls=a["calls"],seconds=a["seconds"],success=int(a["outcome"]=="ok"),
                 trips=int(a["outcome"]=="trip"))
        if a["reason"]:
            reasons[a["source"]][a["reason"]]+=1
    groups = defaultdict(Counter)
    totals,fields,idx = Counter(),Counter(),Counter()
    failed = []
    calendar = defaultdict(set)
    index_days=defaultdict(set)
    independent=mode=="full" and (folder.parent/"qualification"/"reference.json").is_file()
    ref=None
    if independent:
        from .repair import reference
        ref=reference(folder)
        if (min(t["start"] for t in tasks)<ref["start"] or max(t["end"] for t in tasks)>ref["end"]):
            raise ValueError("独立日历范围不足")
        for d in ref["sessions"]:
            calendar[d[:4]].add(d)
    empty=[]
    outside=[]
    suspect, missing, conflicts = [], {}, []
    source_tasks = defaultdict(set)
    for r in db.execute("SELECT DISTINCT task,source FROM attempts"):
        source_tasks[r["source"]].add(r["task"])
    shards=defaultdict(list)
    for r in db.execute("SELECT task,source,sha FROM shards WHERE status='ok' ORDER BY task,source"):
        shards[r["task"]].append(r)
    unpriced_events=[]
    raw_root=getattr(store,"raw_root",folder)
    for n,result in enumerate(_scan(folder,tasks,shards,mode,raw_root),1):
        t,dates,event_count,stats,counts,nonnull,suspects,problems,unpriced=result
        sym=t["symbol"]
        for name,c in stats.items():
            sources[name].update(c)
        conflicts.extend(problems)
        if n%1000==0 or n==1 or n==len(tasks) or monotonic()-last>=10:
            progress(n,len(tasks),start)
            last=monotonic()
        if not dates and t["kind"]=="stock":
            empty.append([t["id"],sym,t["start"],t["end"],t["grp"]])
        if not dates or t["status"]!="done" or any(counts[k] for k in
                ("conflict","ex_review","event_gap","ex_unchecked","off_calendar_events")):
            failed.append([sym,t["start"],t["status"],counts["conflict"]])
        if t["kind"]=="index":
            idx[sym]+=len(dates)
            index_days[sym].update(dates)
            if sym=="000300.SH" and not independent:
                calendar[t["start"][:4]].update(dates)
            continue
        if independent:
            year=calendar[t["start"][:4]]
            outside.extend([sym,d] for d in dates if d not in year)
            unpriced_events.extend([sym,d,d in year] for d in sorted(unpriced))
        suspect.extend(suspects)
        totals.update(counts)
        totals.update(stocks=int(bool(dates)),rows=len(dates),events=event_count)
        fields.update(nonnull)
        groups[t["grp"]].update(planned=1,nonempty=int(bool(dates)),rows=len(dates))
    for t in tasks:
        if t["kind"]=="stock":
            expected_dates={d for d in calendar[t["start"][:4]] if t["start"]<=d<=t["end"]}
            expected=len(expected_dates)
            totals["calendar_slots"]+=expected
            groups[t["grp"]]["slots"]+=expected
            if mode=="pilot":
                path=safe(folder/"canonical"/(str(t["id"])+".parquet"))
                have=set(pq.ParquetFile(path).read(columns=["date"])["date"].to_pylist()) if path.exists() else set()
                if expected_dates-have:
                    missing[t["symbol"]]=sorted(expected_dates-have)
    elapsed,finished = db.execute("SELECT sum(seconds),sum(finished) FROM runs").fetchone()
    speed = (finished or 0)/(elapsed or 1)
    summary=dict(dataset=mode,generated=datetime.now(TZ).isoformat(),status=store.summary(),
                 seconds=elapsed,shards_per_second=speed,stock_shards=totals,fields=fields,
                 groups=groups,index_rows=idx,review=failed,sources=sources,
                 tier1=False,limitations=["未验证全市场历史证券母表、停牌、历史 ST 及退市完整性",
                 "未独立核验历史限价、原始交易日历和全部公司行动，禁止据试采直接开考"])
    summary["check_events"] = suspect
    if independent and (raw_root/"repair_cache"/"tier1").exists():
        from .halt_evidence import load, reconcile_events
        evidence,hashes=load(raw_root,ref)
        summary["factor_policy"]="causal-v1"
        summary["suspension_sources"]=hashes
        summary["classified_events"]=reconcile_events(
            totals,[(s,d) for s,d,_ in unpriced_events],ref,evidence)
    summary["conflicting_ohlc"] = conflicts
    if mode=="pilot":
        summary["unclassified_calendar_gaps"] = missing
    summary["shard_range"] = [min(t["start"] for t in tasks),max(t["end"] for t in tasks)]
    summary["kind_counts"] = dict(Counter(t["kind"] for t in tasks))
    summary["unique_stocks"] = len({t["symbol"] for t in tasks if t["kind"]=="stock"})
    summary["universe"] = "沪深，来自 symbol_registry，按上市/退市日期与年度区间取交集"
    summary["tier1_status"] = "试采不足以判定全库" if mode=="pilot" else "待独立日历和生命周期验收"
    summary["coverage"] = {k:round(v/max(totals["rows"],1),6) for k,v in fields.items() if k!="event"}
    summary["calendar_coverage"] = totals["rows"]/totals["calendar_slots"] if totals["calendar_slots"] else None
    summary["raw_agreement"] = totals["agree"]/totals["overlap"] if totals["overlap"] else None
    if mode=="pilot" and speed:
        size = len(plan("full",cutoff()))
        summary["estimated_full"] = dict(planned_shards=size,linear_hours=size/speed/3600,
            planning_range_hours=[round(size/speed/3600*x,2) for x in (1.3,2.0)],
            assumption="试采分片均速线性外推，另按 1.3–2.0 倍规划重试、写盘与核账。非实测全量时长。")
    for name,c in sources.items():
        c["requested_shards"]=len(source_tasks[name])
        c["ok_shards"]=db.execute("SELECT count(*) FROM shards WHERE source=? AND status='ok'",(name,)).fetchone()[0]
        c["success_rate"] = c["ok_shards"]/c["requested_shards"] if c["requested_shards"] else None
        c["field_coverage"] = {k:c[k]/c["rows"] for k in FIELDS} if c["rows"] else {}
        c["ok_per_second"]=round(c["success"]/c["seconds"],3) if c["seconds"] else None
        c["reasons"]=dict(reasons[name].most_common(6))
    if (DATA/"v2/meta/baostock_blocked.json").exists():
        sources["baostock"]["skip"]="local blacklist"
    expected=set().union(*calendar.values())
    summary.update(audit_seconds=round(monotonic()-start,3),duplicate_stock_days=0,
        unpriced_events=unpriced_events,empty_stock_shards=empty,off_session_rows=outside,
        calendar_source="qualification/reference.json" if independent else "000300.SH",
        index_session_diff={s:sorted(v^expected) for s,v in index_days.items()},
        field_policy=dict(is_st="采集原表未填时为未知。certify 挂载 --pit-meta-dir 后按独立 PIT 风险警示核验",
            adj_factor="新浪因子取公布除数的倒数。仅用于复权核对，不作历史预测特征",
            event_factor="仅逐次核对事件。新浪跳变验证理论参考价，不代表独立公告条款核验",
            off_calendar_events="通达信除权日无该股原价记录，未必为交易所休市"))
    atomic(folder/"harvest_audit.json",summary)
    print(f"股票日期覆盖 {totals['rows']}/{totals['calendar_slots']}，除权检查 {totals['ex_ok']} 通过，"
          f"{len(suspect)} 待核，历史 ST 有值 {fields['is_st']} 行")
    print(f"体检 {store.summary()} | 股票 {totals['stocks']} 片 {totals['rows']} 行 | "
          f"指数 {dict(idx)} | 核账 {totals['agree']}/{totals['overlap']} | 需复查 {len(failed)}")
    print(folder/"harvest_audit.json",f"审计用时 {summary['audit_seconds']}s",flush=True)
    if mode=="pilot" and speed:
        print(f"按当前注册表估算 {size} 个分片，线性耗时 {size/speed/3600:.2f} 小时，未计长期限速")
    return summary
