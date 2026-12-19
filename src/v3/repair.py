"""Gap-only repair. Each price and factor feed is fetched at most once per symbol per snapshot."""
import hashlib
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pyarrow.parquet as pq

from .harvest import INDEX, ROOT, Channel, atomic, cutoff, digest, safe, sufficient, validate
from .providers import BaseMarketProvider, CircuitError, Eastmoney, Empty, Job, bar


def reference(folder):
    p = safe(folder.parent/"qualification"/"reference.json")
    ref = json.loads(p.read_bytes())
    days = ref["sessions"]
    if not days or sorted(set(days)) != days or not ref["start"] <= days[0] <= days[-1] <= ref["end"]:
        raise ValueError("独立交易日历异常")
    return ref


def factors(body, symbol, kind, end):
    text = body.decode("ascii", errors="replace").strip()
    key = "var "+symbol+kind+"="
    if not text.startswith(key):
        raise ValueError("factor identity mismatch")
    obj, _ = json.JSONDecoder().raw_decode(text[len(key):].strip())
    rows = obj["data"]
    if len(rows) != int(obj["total"]) or not rows:
        raise Empty("no complete factor response")
    out = {}
    for r in rows:
        d, v = date.fromisoformat(r["d"]).isoformat(), float(r["f"])
        if d in out or not math.isfinite(v) or v <= 0:
            raise ValueError("bad factor point")
        out[d] = v
    anchor = out[max(out)]
    return [dict(date=d, divisor=v if kind=="qfq" else anchor/v, basis=kind)
            for d,v in sorted(out.items()) if d <= end]


class Archive(BaseMarketProvider):
    """Separate host budgets. Store response before slicing, resume via verified content."""
    rate = 1

    def __init__(self, folder, name, ref):
        super().__init__()
        self.name, self.ref = name, ref
        self.folder = folder/"repair_cache"/ref["end"]/name

    def fetch(self, j):
        path = safe(self.folder/(j.tx+".json"))
        if path.exists():
            meta = json.loads(path.read_bytes())
            raw = safe(self.folder/(meta["sha256"]+".bin"))
            if digest(raw) != meta["sha256"]:
                raise ValueError("repair cache hash mismatch")
            data = raw.read_bytes()
            kind = meta["kind"]
        else:
            kind = self.name
            if kind=="csi":
                a,b = (self.ref[k].replace("-","") for k in ("start","end"))
                url = ("https://www.csindex.com.cn/csindex-home/perf/index-perf?"
                       f"indexCode={j.code}&startDate={a}&endDate={b}")
            elif kind=="sina_history":
                url = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
                       f"CN_MarketData.getKLineData?symbol={j.tx}&scale=240&ma=no&datalen=3000")
            else:
                kind = "qfq"
                url = f"https://finance.sina.com.cn/realstock/company/{j.tx}/qfq.js"
            data = self.get(url,as_bytes=True)
        if kind in ("qfq","hfq"):
            try:
                rows = factors(data,j.tx,kind,j.end)
            except (Empty,ValueError):
                if path.exists() or kind!="qfq":
                    raise
                kind = "hfq"
                url = url.replace("qfq.js","hfq.js")
                data = self.get(url,as_bytes=True)
                rows = factors(data,j.tx,kind,j.end)
        else:
            items = json.loads(data)
            if kind=="csi":
                items = items["data"]
                if not items or any(r["indexCode"]!=j.code for r in items):
                    raise Empty("CSI identity")
            if not items:
                raise Empty("empty history")
            rows = []
            for r in items:
                d = date.fromisoformat(r["tradeDate"]).isoformat() if kind=="csi" else r["day"]
                if j.start<=d<=j.end:
                    rows.append(bar(d,r["open"],r["close"],r["high"],r["low"],
                                    r.get("tradingVol") if kind=="csi" else r["volume"]))
        if not path.exists():
            sha = hashlib.sha256(data).hexdigest()
            atomic(self.folder/(sha+".bin"),data)
            atomic(path,dict(sha256=sha,url=url,kind=kind,at=time.time()))
        return rows


def read(store, t):
    tables = {}
    for r in store.db.execute("SELECT source,sha FROM shards WHERE task=? AND status='ok'",(t["id"],)):
        p = store.file(t["id"],r["source"],r["sha"])
        if digest(p)!=r["sha"]:
            raise ValueError(f"hash mismatch {p}")
        tables[r["source"]] = pq.ParquetFile(p).read(use_threads=False).to_pylist()
    return tables


def prices(tables):
    return {r["date"]:r for src,rows in tables.items() if src not in ("xdxr","sina_factor") for r in rows}


def supplement(j, tables, rows, days):
    old = prices(tables)
    seen, extra = set(), []
    for r in rows:
        d = r["date"]
        if d not in days:
            continue
        if d in seen:
            raise ValueError("duplicate day "+d)
        seen.add(d)
        if j.kind=="index" and d in old:
            continue
        if j.kind=="stock":
            if not r["volume"]:
                continue
            if d in old and any(abs(old[d][k]-r[k])>.01001 for k in ("open","high","low","close")):
                raise ValueError("原价冲突，保留原件 "+d)
        extra.append(r)
    return validate(j,extra)


def save(store, i, name, rows, log):
    # Never replace a good source or mark an existing task running.
    if name in store.sources(i):
        raise ValueError("existing source")
    with store.db:
        store.db.execute("""INSERT INTO shards VALUES(?,?,'running',1,'','',0)
            ON CONFLICT(task,source) DO UPDATE SET tries=tries+1""",(i,name))
    store.save(i,name,(rows,log,0))


def fetch(channel, j):
    history = []
    for attempt in range(2):
        if not channel.ready():
            break
        t, n = time.time(), channel.p.calls
        try:
            rows = channel.p.fetch(j)
        except Exception as exc:
            if not isinstance(exc,Empty):
                channel.failures += 1
                if isinstance(exc,CircuitError) or channel.failures>=3:
                    cool = min(900,60*2**min(channel.failures,4))
                    channel.until = time.time()+max(cool,getattr(exc,"retry_after",0))
            history.append((t,time.time()-t,channel.p.calls-n,0,"trip" if not channel.ready() else "fail",str(exc)[:160]))
            if isinstance(exc,Empty) or not channel.ready() or attempt:
                break
            time.sleep(2**channel.failures)
        else:
            channel.failures = channel.until = 0
            history.append((t,time.time()-t,channel.p.calls-n,len(rows),"ok",""))
            return rows, history
    return None, history


def collect(store, channel, j, t, result, tables, days):
    rows, log = result
    name, i = channel.p.name, t["id"]
    if name=="eastmoney" and j.kind=="stock":
        name="eastmoney_check"  # lower priority than every original feed
    if not log:
        return "冷却至 "+str(round(channel.until))
    if rows is not None:
        try:
            if name!="sina_factor":
                rows = supplement(j,tables,rows,days)
            elif not rows or rows[0]["date"]>min(prices(tables),default=j.start):
                raise Empty("no factor anchor")
        except (ValueError,Empty) as exc:
            log[-1]=(*log[-1][:3],0,"fail",str(exc))
        else:
            log[-1]=(*log[-1][:3],len(rows),"ok","")
            save(store,i,name,rows,log)
            tables[name]=rows
            return
    with store.db:
        store.db.executemany("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?)",[(i,name,*a) for a in log])
        if channel.until:
            store.db.execute("INSERT OR REPLACE INTO circuits VALUES(?,?,?)",(name,channel.until,log[-1][-1]))
    return log[-1][-1]


def mark(store,i,done):
    with store.db:
        store.db.execute("UPDATE tasks SET status=? WHERE id=?",("done" if done else "partial",i))


def repair_indices(store, ref, channels):
    for s in INDEX:
        tasks = list(store.db.execute("SELECT * FROM tasks WHERE kind='index' AND symbol=? ORDER BY start",(s,)))
        covered = set()
        for t in tasks:
            j = Job(*tuple(t)[1:6])
            tables = read(store,t)
            days = {d for d in ref["sessions"] if j.start<=d<=j.end}
            for name in (("csi","sina_history","eastmoney") if s=="000985.SH" else
                         ("sina_history","csi","eastmoney")):
                if days==prices(tables).keys():
                    break
                if name in tables:
                    continue
                c = channels[name]
                why = collect(store,c,j,t,fetch(c,j),tables,days)
                if why:
                    print(s,j.start,name,why,flush=True)
            have=set(prices(tables))
            if covered & have:
                raise ValueError("duplicate index session")
            covered.update(have)
            mark(store,t["id"],days==have)
        print(f"指数 {s} {len(covered)}/{len(ref['sessions'])}",flush=True)
        if covered!=set(ref["sessions"]):
            raise ValueError(f"{s} 交易日不符 {sorted(covered^set(ref['sessions']))[:15]}")


def repair_stocks(store, ref, channels, limit):
    tasks=list(store.db.execute("SELECT * FROM tasks WHERE kind='stock' AND status!='done' ORDER BY id"))
    master={r["symbol"]:r for r in ref["securities"]}
    work=tasks[:limit]
    start=time.monotonic()
    results=[]
    days_by_year=defaultdict(set)
    for d in ref["sessions"]:
        days_by_year[d[:4]].add(d)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n,t in enumerate(work,1):
            i,s=t["id"],t["symbol"]
            j=Job(*tuple(t)[1:6])
            r=master.get(s)
            tables=read(store,t)
            days={d for d in days_by_year[j.start[:4]] if j.start<=d<=j.end}
            reasons={}
            if not r or j.end<r["list_date"] or (r["delist_date"] and j.start>r["delist_date"]):
                reasons["lifecycle"]="母表外或区间外，核查历史代码"
            else:
                feeds=[]
                if "sina_factor" not in tables:
                    feeds.append("sina_factor")
                if not tables.keys() & {"sina","sina_history"}:
                    feeds.append("sina_history")
                for name in feeds:
                    c=channels[name]
                    if not c.ready():
                        delay=max(0,c.until-time.time())
                        print(f"{name} 熔断，等待 {delay:.1f}s 后半开探测",flush=True)
                        time.sleep(delay)
                futures={name:pool.submit(fetch,channels[name],j) for name in feeds}
                for name,future in futures.items():
                    why=collect(store,channels[name],j,t,future.result(),tables,days)
                    if why:
                        reasons[name]=why
                if (not tables.keys() & {"eastmoney","eastmoney_check"} and prices(tables)
                        and len(set(tables)-{"sina_factor","xdxr"})<2):
                    c=channels["eastmoney"]
                    why=collect(store,c,j,t,fetch(c,j),tables,days)
                    if why:
                        reasons["eastmoney"]=why
            observations=defaultdict(set)
            for source,rows in tables.items():
                if source not in ("xdxr","sina_factor"):
                    for row in rows:
                        observations[row["date"]].add(source.removesuffix("_history").removesuffix("_check"))
            done=bool(not reasons.get("lifecycle") and sufficient(j,set(tables))
                      and any(len(v)>=2 for v in observations.values()))
            if not done and not reasons:
                reasons["evidence"]="缺第二原价源、复权通道或事件"
            mark(store,i,done)
            results.append(dict(id=i,symbol=s,done=done,rows=len(prices(tables)),issues=reasons))
            elapsed=time.monotonic()-start
            if n%10==0 or reasons or not done or n==len(work):
                print(f"修补 {n}/{len(work)} {s} 成功 {sum(x['done'] for x in results)} "
                      f"{n/elapsed:.2f}片/s ETA {elapsed*(len(work)-n)/n:.0f}s {reasons}",flush=True)
    elapsed=time.monotonic()-start
    atomic(store.folder/f"repair_{time.time_ns()}.json",dict(seconds=elapsed,attempted=len(work),
           converted=sum(x["done"] for x in results),before=len(tasks),results=results))


def repair(store,indices,partial,limit):
    ref=reference(store.folder)
    span=tuple(store.db.execute("SELECT min(start),max(end) FROM tasks").fetchone())
    if span!=(ref["start"],ref["end"]) or ref["end"]>cutoff():
        raise ValueError("先对齐独立日历与已收盘采集区间")
    channels={k:Channel(Archive(store.folder,k,ref)) for k in ("csi","sina_history","sina_factor")}
    channels["eastmoney"]=Channel(Eastmoney())
    for row in store.db.execute("SELECT * FROM circuits"):
        if row["source"] in channels:
            channels[row["source"]].until=row["until"]
    try:
        if indices:
            repair_indices(store,ref,channels)
        if partial:
            repair_stocks(store,ref,channels,limit)
    finally:
        for c in channels.values():
            c.p.close()
