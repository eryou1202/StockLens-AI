"""Read a single sealed stage-one dataset. Never search parent directories."""
import hashlib
import json
import sqlite3
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..backtest.ledger import Action, Quote, cents

HOME=Path(__file__).resolve().parents[3]
BASE=HOME/"data"/"v3_research"
INDICES=("000300.SH","000905.SH","000852.SH","000985.SH","000001.SH")


class Market:
    def __init__(self,days,symbols):
        self.days=days
        self.symbols=symbols
        self.ids={s:i for i,s in enumerate(symbols)}
        self.actions=defaultdict(dict)
        self.index={}
        self.index_open={}
        self.quality={}
        for k in ("op","close","high","low","amount","turn","ref","factor","upper","lower"):
            setattr(self,k,np.full((len(days),len(symbols)),np.nan,dtype="f4"))
        self.st=np.full(self.op.shape,-1,dtype="i1")
        self.halt=np.zeros(self.op.shape,bool)
        self.unlimited=np.zeros(self.op.shape,bool)
        self.sector={}

    def quote(self,t,s):
        i=self.ids[s]
        if not np.isfinite(self.op[t,i]) or not np.isfinite(self.ref[t,i]):
            return None
        def money(x):
            return cents(x) if np.isfinite(x) else None
        return Quote(cents(self.op[t,i]),money(self.close[t,i]) or 0,cents(self.ref[t,i]),
                     None if self.st[t,i]<0 else bool(self.st[t,i]),bool(self.halt[t,i]),
                     money(self.lower[t,i]),money(self.upper[t,i]),bool(self.unlimited[t,i]),
                     int(self.adv[t-1,i]*.5) if t and np.isfinite(self.adv[t-1,i]) else 0,
                     exit_only=hasattr(self,"exit_only") and bool(self.exit_only[t,i] or self.st[t,i]<0))

    def truncate(self,n):
        import copy
        p=copy.copy(self)
        p.days=self.days[:n]
        for k,v in vars(self).items():
            if isinstance(v,np.ndarray):
                setattr(p,k,v[:n])
        p.index={k:v[:n] for k,v in self.index.items()}
        p.index_open={k:v[:n] for k,v in self.index_open.items()}
        p.actions={t:a for t,a in self.actions.items() if t<n}
        p.sector=(self.sector.truncate(n) if hasattr(self.sector,"truncate") else
                  {(t,s):g for (t,s),g in self.sector.items() if t<n})
        return p


def load(dataset):
    if dataset not in ("pilot","full"):
        raise ValueError(dataset)
    root=BASE/dataset
    def path(name):
        f=root/name
        if f.resolve()!=f or not f.is_relative_to(root):
            raise ValueError("redirected input")
        return f
    audit=json.loads(path("harvest_audit.json").read_text("utf8"))
    if audit["dataset"]!=dataset or any(audit["status"].get(k) for k in ("pending","running")):
        raise ValueError("必须先完成采集并生成最终 audit")
    db=path("state.sqlite")
    with sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True) as c:
        c.row_factory=sqlite3.Row
        tasks=c.execute("SELECT * FROM tasks ORDER BY start,id").fetchall()
    c.close()
    if not tasks or any(t["status"] in ("pending","running") for t in tasks):
        raise ValueError("未完成采集")
    if len(tasks)!=sum(audit["status"].values()):
        raise ValueError("清单与审计不同步")
    hasher=hashlib.sha256()
    def read(p):
        content=p.read_bytes()
        hasher.update(content)
        return pq.ParquetFile(__import__("io").BytesIO(content)).read().to_pydict()

    indices={s:{} for s in INDICES}
    opened={s:{} for s in INDICES}
    for r in tasks:
        if r["kind"]=="index" and r["symbol"] in indices:
            z=read(path(f"canonical/{r['id']}.parquet"))
            opened[r["symbol"]].update(zip(z["date"],z["open"]))
            for d,v in zip(z["date"],z["close"]):
                if d in indices[r["symbol"]] or not v:
                    raise ValueError("duplicate or bad index")
                indices[r["symbol"]][d]=v
    days=sorted(indices[INDICES[0]])
    if not days or not all(sorted(d)==days for d in indices.values()):
        raise ValueError("五条指数的交易日不一致")
    stocks=[r for r in tasks if r["kind"]=="stock"]
    final_end={r["symbol"]:r["end"] for r in stocks}
    p=Market(days,sorted({r["symbol"] for r in stocks}))
    ix={d:i for i,d in enumerate(days)}
    p.index={s:np.array([data[d] for d in days],float) for s,data in indices.items()}
    p.index_open={s:np.array([data[d] for d in days],float) for s,data in opened.items()}
    annual=defaultdict(lambda:[0,0,0])
    gap=0
    byyear=defaultdict(list)
    for d in days:
        byyear[d[:4]].append(d)
    for row in stocks:
        s=row["symbol"]
        j=p.ids[s]
        y=row["start"][:4]
        annual[y][0]+=sum(row["start"]<=d<=row["end"] for d in byyear[y])
        f=path(f"canonical/{row['id']}.parquet")
        if row["grp"]=="delisted" and final_end[s]==row["end"] and row["end"]<days[-1]:
            t=int(np.searchsorted(days,row["end"],side="right"))
            if t<len(days):
                p.actions[t][s]=Action(delist=True)
        if not f.exists():
            gap+=1
            continue
        z=read(f)
        ts=[ix[d] for d in z["date"]]
        if set(z["symbol"])!={s} or len(ts)!=len(set(ts)) or np.isfinite(p.close[ts,j]).any():
            raise ValueError(f"duplicate/mislabelled {s}")
        for key,dest in [("open","op"),("close","close"),("high","high"),("low","low"),
                         ("turn","turn"),("amount","amount"),("event_factor","factor"),
                         ("ex_reference","ref"),("limit_up","upper"),("limit_down","lower")]:
            if key in z:
                getattr(p,dest)[ts,j]=np.asarray(z[key],dtype="f4")
        if "is_st" in z:
            p.st[ts,j]=[-1 if a is None else int(a) for a in z["is_st"]]
        for key,v in [("is_suspended",p.halt),("unlimited",p.unlimited)]:
            if key in z:
                v[ts,j]=[bool(a) for a in z[key]]
        if "industry" in z:
            for t,sector in zip(ts,z["industry"]):
                if sector:
                    p.sector[t,s]=sector
        annual[y][1]+=int((np.isfinite(p.amount[ts,j]) & np.isfinite(p.close[ts,j])).sum())
        annual[y][2]+=int((p.st[ts,j]>=0).sum())
        events=path(f"events/{row['id']}.parquet")
        if events.exists():
            e=read(events)
            for d,source,raw in zip(e["date"],e["source"],e["payload"]):
                if source!="xdxr" or d not in ix:
                    continue
                v=json.loads(raw)
                if v.get("category")==1:
                    t=ix[d]
                    if v.get("peigu"):
                        p.halt[t,j]=True
                    p.actions[t][s]=Action(round(v.get("fenhong") or 0,5)/10,
                                            round(v.get("songzhuangu") or 0,5)/10,
                                            pay_day=v.get("pay_day",""))
    p.factor[~np.isfinite(p.factor)|(p.factor<=0)]=np.nan
    # Prior reliable raw close only, never a forward fill into the tradable mask.
    ref=pd.DataFrame(p.close).ffill().shift().to_numpy()
    p.ref=np.where(np.isfinite(p.ref),p.ref,ref)
    p.quality=dict(dataset=dataset,days=len(days),first=days[0],last=days[-1],
                   stocks=len(p.symbols),missing_shards=gap,annual=dict(annual),
                   unknown_st=int(((p.st<0)&np.isfinite(p.close)).sum()),
                   unverified_factor=int((~np.isfinite(p.factor)&np.isfinite(p.close)).sum()),
                   hash=hasher.hexdigest(),tier1=False)
    return p
