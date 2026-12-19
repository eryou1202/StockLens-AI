"""Resumable local store. Single writer per dataset, one serial queue per source."""
import hashlib
import json
import math
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .providers import CircuitError, Empty, Job, SOURCES

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data"
ROOT = DATA / "v3_research"
INDEX = ("000300.SH", "000905.SH", "000852.SH", "000985.SH", "000001.SH")
TZ = timezone(timedelta(hours=8))


def cutoff():
    # No intraday bar can enter, even if the exchange publishes a partial daily bar.
    return (datetime.now(TZ).date() - timedelta(days=1)).isoformat()


def safe(path):
    p = Path(path).absolute()
    if not p.is_relative_to(ROOT) or p.resolve() != p or ROOT.resolve() != ROOT:
        raise ValueError(f"outside isolated root or redirected: {p}")
    if p.exists() and p.is_file() and p.stat().st_nlink != 1:
        raise ValueError("linked file")
    return p


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(p, value):
    p = safe(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe(p.with_suffix(p.suffix+".tmp"))
    if isinstance(value, bytes):
        tmp.write_bytes(value)
    else:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf8")
    tmp.replace(p)


def parquet(rows):
    out = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), out, compression="zstd")
    return out.getvalue().to_pybytes()


def plan(mode, end):
    reg = pd.read_parquet(DATA/"v2/meta/symbol_registry.parquet").sort_values("symbol")
    reg = reg[reg.delist_date.fillna("9999") >= "2018-01-01"]
    if mode == "pilot":
        stocks = []
        for board in ("60","00","30","68"):
            subset = reg[reg.symbol.str.startswith(board) & (reg.list_date < "2024-01-01")
                         & (reg.delist_date.fillna("9999") > "2024-12-31")]
            for state, n in (("active",25), ("st",3), ("delisted",2)):
                pool = subset[subset.status == state]
                seed = pool[pool.symbol == "600519.SH"]
                pick = pd.concat([seed, pool.drop(seed.index).sample(n-len(seed), random_state=73)])
                stocks += [Job(s, "2024-01-01", "2024-12-31", group=board+"_"+state) for s in pick.symbol]
        return stocks + [Job(s,"2024-01-01","2024-12-31","index","index") for s in INDEX]
    if mode != "full":
        raise ValueError(mode)
    jobs = []
    for year in range(2018, int(end[:4])+1):
        begin, last = f"{year}-01-01", min(end, f"{year}-12-31")
        jobs.extend(Job(s, begin, last, "index","index") for s in INDEX)
        for row in reg.itertuples():
            start = max(begin, row.list_date if pd.notna(row.list_date) else begin)
            stop = min(last, row.delist_date if pd.notna(row.delist_date) else last)
            if start <= stop:
                jobs.append(Job(row.symbol, start, stop, group=row.status))
    return jobs


def validate(j, rows, events=False):
    seen = set()
    if j.end > cutoff():
        raise ValueError("unclosed date")
    if not rows and not events:
        raise Empty("empty history")
    for r in rows:
        d = r["date"]
        if date.fromisoformat(d).isoformat() != d or not j.start <= d <= j.end:
            raise ValueError("date outside shard")
        if events:
            json.loads(r["event"])
            continue
        if d in seen:
            raise ValueError("duplicate day")
        seen.add(d)
        o,h,l,c = (r[k] for k in ("open","high","low","close"))
        if not (0 < l <= min(o,c) <= max(o,c) <= h and all(map(math.isfinite,(o,h,l,c)))):
            raise ValueError("invalid OHLC")
        for k in ("amount","volume","turn","adj_factor"):
            x = r.get(k)
            if x is not None and (not math.isfinite(x) or x < 0):
                raise ValueError("invalid "+k)
        if j.kind == "stock" and r.get("volume") and r.get("amount"):
            avg = r["amount"]/r["volume"]
            if not l*.95 <= avg <= h*1.05:
                raise ValueError("volume/amount scale mismatch")
    return sorted(rows, key=lambda r:r["date"])


@contextmanager
def exclusive(folder):
    folder = safe(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lock = safe(folder/"writer.lock")
    print(f"检查写锁 {lock}（锁文件可常驻，按系统锁判断）",flush=True)
    with lock.open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise RuntimeError(f"无法取得写锁 {lock}，请检查采集/审计进程与权限，勿删除锁文件") from err
        print("写锁已取得",flush=True)
        yield


class Store:
    def __init__(self, folder):
        self.folder = safe(folder)
        self.folder.mkdir(parents=True,exist_ok=True)
        f = safe(folder/"state.sqlite")
        for suffix in ("-journal","-wal","-shm"):
            safe(Path(str(f)+suffix))
        self.db = sqlite3.connect(f, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS tasks(
          id INTEGER PRIMARY KEY,symbol TEXT,start TEXT,end TEXT,kind TEXT,grp TEXT,
          status TEXT DEFAULT 'pending', UNIQUE(symbol,start,end));
        CREATE TABLE IF NOT EXISTS shards(
          task INTEGER,source TEXT,status TEXT,tries INTEGER,reason TEXT,sha TEXT,
          rows INTEGER,PRIMARY KEY(task,source));
        CREATE TABLE IF NOT EXISTS attempts(
          task INTEGER,source TEXT,at REAL,seconds REAL,calls INTEGER,rows INTEGER,
          outcome TEXT,reason TEXT);
        CREATE TABLE IF NOT EXISTS runs(start REAL,seconds REAL,finished INTEGER);
        CREATE TABLE IF NOT EXISTS circuits(source TEXT PRIMARY KEY,until REAL,why TEXT);
        """)

    def setup(self, jobs):
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO tasks(symbol,start,end,kind,grp) VALUES(?,?,?,?,?)",
                                (tuple(asdict(j).values()) for j in jobs))

    def file(self, task, src, sha):
        return safe(self.folder/"raw"/src/f"{task:06}_{sha}.parquet")

    def recover(self):
        with self.db:
            self.db.execute("UPDATE tasks SET status='pending' WHERE status!='done'")
            self.db.execute("UPDATE shards SET status='interrupted' WHERE status='running'")
            for r in self.db.execute("SELECT * FROM shards WHERE status='ok'").fetchall():
                p = self.file(r['task'],r['source'],r['sha'])
                if not p.exists() or digest(p)!=r['sha']:
                    self.db.execute("UPDATE tasks SET status='pending' WHERE id=?", (r['task'],))
                    self.db.execute("UPDATE shards SET status='corrupt' WHERE task=? AND source=?",
                                    (r['task'],r['source']))

    def begin(self, task, src):
        with self.db:
            self.db.execute("UPDATE tasks SET status='running' WHERE id=?",(task,))
            self.db.execute("""INSERT INTO shards VALUES(?,?,'running',1,'','',0)
                ON CONFLICT(task,source) DO UPDATE SET status='running',tries=tries+1""",(task,src))

    def save(self, task, src, result):
        rows, history, until = result
        good = rows is not None
        sha = ""
        if good:
            content = parquet(rows)
            sha = hashlib.sha256(content).hexdigest()
            atomic(self.file(task,src,sha),content)
        reason = history[-1][-1]
        with self.db:
            self.db.executemany("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?)",
                                [(task,src,*a) for a in history])
            self.db.execute("""UPDATE shards SET status=?,tries=tries+?,reason=?,sha=?,rows=?
                WHERE task=? AND source=?""",("ok" if good else "failed",len(history)-1,reason,
                                               sha,len(rows or []),task,src))
            if until:
                self.db.execute("INSERT OR REPLACE INTO circuits VALUES(?,?,?)",(src,until,reason))
            elif good:
                self.db.execute("DELETE FROM circuits WHERE source=?",(src,))

    def sources(self, task):
        return {r["source"] for r in self.db.execute(
            "SELECT source FROM shards WHERE task=? AND status='ok'", (task,))}

    def summary(self):
        return dict(self.db.execute("SELECT status,count(*) FROM tasks GROUP BY status").fetchall())


class Channel:
    def __init__(self, provider, until=0):
        self.p = provider
        self.until = until
        self.failures = 0

    def ready(self):
        return time.time() >= self.until

    def run(self, job):
        if not self.ready():
            return None
        history = []
        for attempt in range(2):
            t, n = time.time(), self.p.calls
            try:
                rows = validate(job, self.p.fetch(job), self.p.name=="xdxr")
            except Exception as exc:
                blocked = isinstance(exc,CircuitError) or self.p.name in ("eastmoney","baostock")
                msg = (type(exc).__name__+": "+str(exc))[:155]
                # An Empty result is a per-symbol business fact (no such stock /
                # no rows in range), not a channel health signal. Do not let it
                # trip the source-level circuit breaker.
                if not isinstance(exc, Empty):
                    self.failures += 1
                    if blocked or self.failures >= 3:
                        cool = min(900,120*2**min(3,max(0,self.failures-3)))
                        self.until = time.time()+max(cool,getattr(exc,"retry_after",0))
                history.append((t,time.time()-t,self.p.calls-n,0,"trip" if not self.ready() else "fail",msg))
                if not self.ready() or isinstance(exc,Empty) or attempt:
                    break
                time.sleep(0.7*2**(self.failures-1))
            else:
                self.failures = self.until = 0
                history.append((t,time.time()-t,self.p.calls-n,len(rows),"ok",""))
                return rows, history, 0
        return None,history,self.until


def sufficient(j, names):
    if j.kind == "index":
        return bool(names & {"tencent","sina","eastmoney","sina_history","csi"})
    if "sina_factor" in names and "xdxr" in names:
        return len({s.removesuffix("_history").removesuffix("_check") for s in names} &
                   {"sina","eastmoney","tencent","sohu","tdx","tushare"}) >= 2
    # Require the primary event ledger in addition to independent price feeds.
    return ("xdxr" in names and bool(names & {"sohu","eastmoney","tushare","baostock"})
            and bool(names & {"tencent","tushare"}) and len(names-{"xdxr"}) >= 2)


def run(store, mode, resume):
    db = store.db
    if not store.summary():
        store.setup(plan(mode,cutoff()))
    elif not resume:
        raise ValueError("数据集已建，请加 --resume 续传，避免重复请求")
    store.recover()
    channels = {p.name:Channel(p()) for p in SOURCES if p.name != "baostock"}
    for row in db.execute("SELECT * FROM circuits"):
        if row["source"] in channels:
            channels[row["source"]].until = row["until"]
    if not os.getenv("TUSHARE_TOKEN"):
        del channels["tushare"]
    # K-lines and events use one shared TDX request budget and serial worker.
    channels["tdx"].p.bucket = channels["xdxr"].p.bucket
    def lane(name):
        return "tdx" if name=="xdxr" else name
    pools = {s:ThreadPoolExecutor(max_workers=1) for s in set(map(lane,channels))}
    todo = db.execute("SELECT * FROM tasks WHERE status!='done' ORDER BY id").fetchall()
    start = time.time()
    completed = 0
    print(f"任务 {len(todo)} | 可用通道 {','.join(channels)}", flush=True)
    try:
        for pos in range(0,len(todo),12):
            block = todo[pos:pos+12]
            jobs = {r["id"]:Job(*tuple(r)[1:6]) for r in block}
            for stage in range(2):
                futures = {}
                for i,j in jobs.items():
                    good = store.sources(i)
                    if stage and sufficient(j,good):
                        continue
                    group = ["tencent"]
                    if j.kind=="stock":
                        group += ["sohu","xdxr"]
                    if mode=="pilot":
                        if i in (1,5,26,29,31,56,61,86,91,116,121,125):
                            group += ["eastmoney","sina"]
                            if j.kind=="stock":
                                group += ["tdx","tushare"]
                    selected = group if not stage else fallback(j,good,group)
                    for src in selected:
                        if src not in channels or src in good or not channels[src].ready():
                            continue
                        store.begin(i,src)
                        f = pools[lane(src)].submit(channels[src].run,j)
                        futures[f] = (i,src)
                for f in as_completed(futures):
                    i,src = futures[f]
                    res = f.result()
                    if res is not None:
                        store.save(i,src,res)
                        if res[2]:
                            print(f"熔断 {src} {res[1][-1][-1]}",flush=True)
                    else:
                        with db:
                            db.execute("UPDATE shards SET status='deferred',tries=tries-1 WHERE task=? AND source=?",(i,src))
                    if i%6==0:
                        print(f"  {src} {jobs[i].symbol} | 源请求累计 {channels[src].p.calls}",flush=True)
            with db:
                for i,j in jobs.items():
                    ok = sufficient(j,store.sources(i))
                    db.execute("UPDATE tasks SET status=? WHERE id=?",("done" if ok else "partial",i))
            completed += len(block)
            rate = completed/max(.001,time.time()-start)
            fill = int(20*completed/len(todo))
            print(f"[{'#'*fill}{'.'*(20-fill)}] {completed}/{len(todo)} {rate:.2f} 片/s "
                  f"ETA {(len(todo)-completed)/rate:.0f}s {store.summary()}",flush=True)
            if completed < len(todo) and all(not channels[s].ready() for s in ("sohu","tencent","eastmoney")):
                seconds = min(channels[s].until-time.time() for s in ("sohu","tencent","eastmoney"))
                print(f"主源均冷却，等待 {seconds:.0f}s 后自动恢复。",flush=True)
                time.sleep(max(0, seconds))
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True,cancel_futures=True)
        for c in channels.values():
            c.p.close()
        with db:
            db.execute("INSERT INTO runs VALUES(?,?,?)",(start,time.time()-start,completed))
        if "tushare" in channels:
            atomic(store.folder/"tushare_permissions.json",channels["tushare"].p.permissions)


def fallback(j, good, attempted):
    if j.kind=="index":
        options = ["eastmoney","sina"]
    else:
        options = []
        if not (good & {"sohu","eastmoney","tushare","baostock"}):
            options += ["eastmoney"]
        if not (good & {"tencent","tushare"}):
            options += ["tushare"]
        if len(good-{"xdxr"}) < 2:
            options += ["tdx"]
            # Sina has a trailing window only.
            if j.end >= (date.fromisoformat(cutoff())-timedelta(days=1400)).isoformat():
                options += ["sina"]
    return [s for s in options if s not in attempted and s not in good]
