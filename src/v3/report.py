"""Rebuild the coverage and performance report without remote requests."""
from collections import Counter, defaultdict
from datetime import datetime
import pyarrow.parquet as pq
from .harvest import DATA, TZ, SOURCES, atomic, digest, parquet, safe, cutoff, plan
from .audit import merge

FIELDS = ("amount","turn","volume","adj_factor","qfq_close","event","is_st")


def build(store,mode):
    db,folder = store.db,store.folder
    tasks = db.execute("SELECT * FROM tasks ORDER BY id").fetchall()
    if not tasks:
        raise ValueError("no manifest")
    sources = {p.name:Counter() for p in SOURCES}
    reasons = defaultdict(Counter)
    for a in db.execute("SELECT * FROM attempts"):
        c = sources[a["source"]]
        c.update(attempts=1,calls=a["calls"],seconds=a["seconds"],success=int(a["outcome"]=="ok"),
                 trips=int(a["outcome"]=="trip"))
        if a["reason"]:
            reasons[a["source"]][a["reason"]]+=1
    groups = defaultdict(Counter)
    totals,fields,idx = Counter(),Counter(),Counter()
    failed = []
    calendar = defaultdict(set)
    prior, suspect, missing, conflicts = {}, [], {}, []
    source_tasks = defaultdict(set)
    for r in db.execute("SELECT DISTINCT task,source FROM attempts"):
        source_tasks[r["source"]].add(r["task"])
    for t in tasks:
        tables = {}
        for r in db.execute("SELECT * FROM shards WHERE task=? AND status='ok'",(t["id"],)):
            src = r["source"]
            f = store.file(t["id"],src,r["sha"])
            if not f.exists() or digest(f)!=r["sha"]:
                raise ValueError("bad raw hash, use --resume: "+str(f))
            rows = pq.ParquetFile(f).read().to_pylist()
            tables[src] = rows
            c = sources[src]
            c["rows"]+=len(rows)
            c["nonempty"]+=int(bool(rows))
            for k in FIELDS:
                c[k]+=sum(v.get(k) is not None for v in rows)
        sym = t["symbol"]
        counts = Counter()
        data,events = merge(sym,tables,counts,prior.get(sym))
        if counts["conflict"]:
            used = {v["date"] for v in data}
            bad = {v["date"] for src,rows in tables.items() if src!="xdxr"
                   for v in rows if v["date"] not in used}
            conflicts.append([sym,sorted(bad)])
        if data:
            prior[sym] = data[-1]
        elif t["kind"]=="stock":
            prior[sym] = {"event_factor":None}
        if data:
            atomic(folder/"canonical"/(str(t["id"])+".parquet"),parquet(data))
        if events:
            atomic(folder/"events"/(str(t["id"])+".parquet"),parquet(events))
        if not data or t["status"]!="done" or any(counts[k] for k in
                ("conflict","ex_review","event_gap","ex_unchecked","off_calendar_events")):
            failed.append([sym,t["start"],t["status"],counts["conflict"]])
        if t["kind"]=="index":
            idx[sym]+=len(data)
            if sym=="000300.SH":
                calendar[t["start"][:4]].update(x["date"] for x in data)
            continue
        suspect.extend([sym,x["date"],x["ex_check"],x["event_agreement"]] for x in data
                       if x["ex_check"] is False or x["event_agreement"] is False
                       or (x["event_agreement"] is True and x["ex_check"] is None))
        totals.update(counts)
        totals.update(stocks=int(bool(data)),rows=len(data),events=len(events))
        for k in (*FIELDS,"event_factor"):
            if k=="event":
                continue
            fields[k]+=sum(v.get(k) is not None for v in data)
        groups[t["grp"]].update(planned=1,nonempty=int(bool(data)),rows=len(data))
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
    atomic(folder/"harvest_audit.json",summary)
    print(f"股票日期覆盖 {totals['rows']}/{totals['calendar_slots']}，除权检查 {totals['ex_ok']} 通过，"
          f"{len(suspect)} 待核，历史 ST 有值 {fields['is_st']} 行")
    print(f"体检 {store.summary()} | 股票 {totals['stocks']} 片 {totals['rows']} 行 | "
          f"指数 {dict(idx)} | 核账 {totals['agree']}/{totals['overlap']} | 需复查 {len(failed)}")
    print(folder/"harvest_audit.json")
    if mode=="pilot" and speed:
        print(f"按当前注册表估算 {size} 个分片，线性耗时 {size/speed/3600:.2f} 小时，未计长期限速")
    return summary
