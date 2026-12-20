"""Read-only prefix replay and prior placebo evidence. Never repairs or excludes a name."""
from collections import Counter,defaultdict
import io
import hashlib
import sqlite3
import numpy as np
import pyarrow.parquet as pq
from ..audit import merge
from .protocol import BASE,PRIOR,CERT,read


def prefix_replay(a):
    root=BASE/"full"
    p=a.p
    db=sqlite3.connect((root/"state.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)
    audit={}
    for s,d,category,_ in read(CERT)["coverage"]["event_review"]:
        key=s+"/"+d[:4]
        if key in audit and audit[key]["event"]<=d:
            continue
        q=db.execute("SELECT id,start FROM tasks WHERE symbol=? AND start<=? AND end>=?",(s,d,d)).fetchone()
        if not q:
            continue
        task,start=q
        tables={}
        for src,h in db.execute("SELECT source,sha FROM shards WHERE task=? AND status='ok' ORDER BY source",(task,)):
            buf=(root/"raw"/src/f"{task:06d}_{h}.parquet").read_bytes()
            if hashlib.sha256(buf).hexdigest()!=h:
                raise ValueError(task)
            tables[src]=pq.ParquetFile(io.BytesIO(buf)).read().to_pylist()
        before=db.execute("SELECT id FROM tasks WHERE symbol=? AND start<? ORDER BY start DESC LIMIT 1",
                          (s,start)).fetchone()
        prior=None
        if before:
            path=root/"canonical"/f"{before[0]}.parquet"
            rows=pq.ParquetFile(path).read().to_pylist() if path.exists() else []
            prior=rows[-1] if rows else dict(event_factor=None)
        part={src:[r for r in rows if r["date"]<d] for src,rows in tables.items()}
        left=merge(s,part,Counter(),prior)[0]
        right={r["date"]:r for r in merge(s,tables,Counter(),prior)[0]}
        changes=[r["date"] for r in left if r["event_factor"] and right[r["date"]]["event_factor"] is None]
        eligible=[]
        # Conditional count, holding previous shard and other symbols fixed. No repaired signal.
        if s in p.ids:
            j=p.ids[s]
            for day in changes:
                if day not in p.days:
                    continue
                t=p.days.index(day)
                if (t>=60 and p.close[t,j]>0 and p.amount[t,j]>0 and not p.halt[t,j]
                    and p.st[t,j]==0 and not p.exit_only[t,j] and p.adv[t,j]>=5e7
                    and (np.isfinite(p.close[t-60,j]*p.factor[t-60,j]) or p.days[t-60] in changes)):
                    eligible.append(day)
        audit[key]=dict(task=task,event=d,category=category,changed=len(changes),first=changes[:1],
                        last=changes[-1:],conditional_mask_gain=len(eligible),first_mask_gain=eligible[:1])
    db.close()
    return dict(shards=audit,changed_shards=sum(bool(r["changed"]) for r in audit.values()),
                changed_rows=sum(r["changed"] for r in audit.values()),
                conditional_mask_gain=sum(r["conditional_mask_gain"] for r in audit.values()))


def previous_controls(a):
    p=a.p
    events=defaultdict(set)
    review=read(PRIOR/"placebo_audit.json")
    for key in review:
        for day,s,error in read(PRIOR/(key+".json"))["holding_details"]:
            events[s].add((day,error))
    master={r["symbol"]:r for r in read(BASE/"qualification/reference.json")["securities"]}
    result={}
    for s,items in events.items():
        days=sorted(items)
        t=p.days.index(days[0][0])
        j=p.ids[s]
        prior=np.flatnonzero(a.mask[:t,j])
        event=p.actions.get(t,{}).get(s)
        end=master[s]["delist_date"]
        result[s]=dict(start=days[0][0],last=days[-1][0],unique_days=len(days),reasons=Counter(r for _,r in days),
                       last_prior_eligible=p.days[prior[-1]] if len(prior) else None,
                       delist_last=end,after_delist=sum(bool(end and day>end) for day,_ in days),
                       first_action=vars(event) if event else None,
                       first_halted=bool(p.halt[t,j]),first_eligible=bool(a.mask[t,j]),
                       explanation="当日公司行动未核" if event else "跨年因子缺失" if np.isfinite(p.close[t,j]) else "缺价且无已核停牌")
    return dict(symbols=result,prior_cases=len(review),path_errors=sum(v["path_errors"] for v in review.values()),
                admission="原替代池 strata 取 a.mask[T]，主策略同一掩码。持有期间可能发生除权、停牌或摘牌，不能用后续核价结果倒删入池股票。")
